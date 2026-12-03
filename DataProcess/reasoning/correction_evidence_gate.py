"""Causal evidence gate for short VLN prefixes. Never feeds a reference route to student memory.

The bindings below cover reviewed first clauses from one four-episode pilot, not
arbitrary R2R/RxR instructions. Missing bindings, ambiguous region identities,
and ungrounded claims are reasons to abstain. Thresholds are conservative pilot
parameters for Habitat's 25 cm action, not universal sensor tolerances.
"""
import json
import math
from pathlib import Path
from hashlib import sha256
from dataclasses import dataclass


@dataclass(frozen=True)
class Binding:
    clause: str
    mode: str
    source_category: str = ""
    entered_category: str = ""
    active_plan: str = "Check the landmark relation required by the current instruction."
    possible_progress: str = "I have not established whether my current position satisfies this part of the instruction."
    physical_progress: str = "I have entered another area. I still need to check the requested landmark."
    stationary_progress: str = "I have not established a change of location."
    changed_direction: int = 0  # +1 when task calls for ascending, -1 for descending


BINDINGS = {b.clause:b for b in (
    Binding("Make a left at the end of the bar and go into the sitting area",
            "region", "familyroom/lounge", "kitchen",
            "Identify the end of the bar and the entrance to the sitting area.",
            "I still need to verify the position of the sitting area relative to the bar.",
            "I moved into the kitchen area. I have not established how this area connects to the requested sitting area."),
    Binding("Turn right and go into the garage", "region", "hallway", "stairs",
            "Look for the garage entrance from the current position before choosing a branch.",
            "I still need to identify the garage entrance.",
            "I moved into the stair area. The route from here to the garage is not established.",
            "I have turned in place. I have not verified entry into the garage."),
    Binding("Continue down the stairs","elevation",
            active_plan="Identify the downward direction of the staircase.",
            possible_progress="I have not established sustained movement opposite to the requested descent.",
            stationary_progress="I have turned in place on the stair segment. I have not established any upward or downward travel.",
            changed_direction=-1),
    Binding("Go into the nearest doorway and go straight through", "reference", "meetingroom/conferenceroom", "bathroom",
            "Check whether the current opening provides a straight-through passage.",
            "I have not established which opening satisfies the instruction to go straight through.",
            "I entered a washroom. I have not established whether this doorway satisfies the instruction."),
)}

MIN_TRAVEL_XZ = 0.12  # meters; conservative minimum translation for a nominal 0.25 m forward primitive
MIN_VERTICAL = 0.06  # meters; minimum resolved vertical change in a qualifying forward move
MIN_VERTICAL_TOTAL = 0.20
MIN_ENTRY_ADVANCE = 0.10  # meters further into the same region along the direction of entry
DEFAULT_PREP=Path("/workspace/VLN/runs/outputs/reasoning/dagger_qwen35_27b/preparation/dagger_r2r")
DEFAULT_REF=Path("/workspace/VLN/runs/outputs/reasoning/full_qwen35_27b/preparation/r2r/events.json")

def norm(s):
    return " ".join(s.strip().split())

def mono_region(row):
    # Two IDs sharing one region category still do not locate *one* particular opening or region.
    cand=row["region_candidates"]
    if len(cand)!=1 or not cand[0].get("category") or cand[0].get("id") is None:
        return None
    return str(cand[0]["id"]),cand[0]["category"]

def on_stairs(row):
    return any(c.get("category")=="stairs" for c in row["region_candidates"])

def moved(a,p,q):
    return a==1 and math.hypot(q[0]-p[0],q[2]-p[2])>=MIN_TRAVEL_XZ

def region_run(binding,rows,acts):
    # First require a known source region. An unmatched box is not itself evidence of movement.
    origin_seen=False;reg_id=None;first=confirmed=None;enter_dir=None;ever_moved=False
    for i,row in enumerate(rows):
        rr=mono_region(row)
        if i:
            a=rows[i-1]["position"];b=row["position"];translated=moved(acts[i-1],a,b)
            ever_moved |= translated
        else: translated=False
        if rr and rr[1]==binding.source_category:
            origin_seen=True
        if not rr or rr[1]!=binding.entered_category or not origin_seen:
            reg_id=first=confirmed=enter_dir=None
            continue
        if rr!=reg_id:
            reg_id=rr; first=confirmed=enter_dir=None
            if translated:
                first=i;dx,dz=b[0]-a[0],b[2]-a[2];length=math.hypot(dx,dz)
                enter_dir=(dx/length,dz/length)
            continue
        # If membership appeared under a stationary or ambiguous frame, there is no
        # reliable current entry vector from the source. Do not invent one.
        if first is not None and confirmed is None and translated:
            p=rows[first]["position"]
            advance=(b[0]-p[0])*enter_dir[0]+(b[2]-p[2])*enter_dir[1]
            if advance>=MIN_ENTRY_ADVANCE:
                confirmed=i
    return first,confirmed,reg_id,ever_moved

def elevation_run(binding,rows,acts):
    # Only a translated movement along the current stair segment can establish a vertical trend.
    first=confirmed=None;count=0;total=0.;ever_moved=False
    for i in range(1,len(rows)):
        p,q=rows[i-1],rows[i];old=p["position"];new=q["position"]
        if not moved(acts[i-1],old,new):
            if not (on_stairs(p) and on_stairs(q)): first=confirmed=None;count=0;total=0.
            continue
        ever_moved=True
        oppose=-(new[1]-old[1])*binding.changed_direction
        if on_stairs(p) and on_stairs(q) and oppose>=MIN_VERTICAL:
            if first is None:first=i
            count+=1;total+=oppose
            if confirmed is None and count>=2 and total>=MIN_VERTICAL_TOTAL:confirmed=i
        else:
            # A plateau, return, or unknown alignment ends the series; this is not
            # proof that the goal was reached or that the navigator has recovered.
            first=confirmed=None;count=0;total=0.
    return first,confirmed,None,ever_moved

def witnessed(binding,rr,cert,step):
    # Optional *upstream* verified grounding, never a language-model guess.
    if not rr or not isinstance(cert,dict) or not cert.get("clause") or norm(cert["clause"])!=norm(binding.clause):return False
    if not (type(cert.get("verified_at")) is int and 0<=cert["verified_at"]<=step):return False
    if cert.get("region_id")!=rr[0] or cert.get("category")!=rr[1]:return False
    return (cert.get("kind"),cert.get("source")) in {
        ("explicitly_forbidden_area","verified_instruction_grounding"),
        ("exclusive_alternative_branch","reviewed_topology"),
    }

def ref_conflict(binding,reference,t):
    if not isinstance(reference,dict):return False
    return (type(reference.get("step")) is int and 0<=reference["step"]<=t
            and reference.get("room_from")==binding.source_category
            and bool(reference.get("room_to")) and reference["room_to"]!=binding.entered_category)

def verified_return(cert,t,binding):
    # Every component must be independently grounded at/before the annotation frame.
    # A known erroneous location, or how the expert later recovered, is not a return plan.
    return (isinstance(cert,dict) and cert.get("anchor_unique") is True
            and cert.get("reverse_path_verified") is True and cert.get("visible_or_tracked_now") is True
            and cert.get("source")=="verified_causal_topology" and cert.get("clause")==binding.clause
            and type(cert.get("verified_at")) is int and 0<=cert["verified_at"]<=t)

def evaluate(binding,rows,acts,*,reference=None,semantic_witness=None,return_witness=None):
    if not rows or len(rows)!=len(acts)+1:raise ValueError("pre-action prefix must have t+1 observations and t executed actions")
    for i,r in enumerate(rows):
        if r["step"]!=i or len(r["position"])!=3 or not all(math.isfinite(x) for x in r["position"]):raise ValueError("invalid replay prefix")
    t=rows[-1]["step"]
    g=dict(phase="unresolved",judgment="insufficient",physical_event_state="absent",
           first_evidence_step=None,confirmed_step=None,instruction_error_confirmed_step=None,
           allow_instruction_error=False,allow_return=False,reason="No applicable grounded instruction binding.",
           safe_progress="I still need to check the current instruction landmark.",
           permitted_plans={"verify_landmark":"Check which visible landmark matches the current instruction."})
    if not binding:return g
    if binding.mode=="elevation":
        if binding.changed_direction not in (-1,1):raise ValueError("elevation requires a bound direction")
        first,confirm,rr,move=elevation_run(binding,rows,acts)
    elif binding.mode in ("region","reference"):
        first,confirm,rr,move=region_run(binding,rows,acts)
    else:raise ValueError("unknown evidence kind")
    phase="unresolved" if move else "no_committed_movement"
    plans={"verify_active_objective":binding.active_plan}
    only_rotated=bool(acts) and any(a in (2,3) for a in acts) and all(a in (2,3) for a in acts) and all(math.dist(rows[0]["position"],p["position"])<.01 for p in rows)
    prog=binding.stationary_progress if only_rotated else binding.possible_progress
    why="The current prefix does not establish a mismatch of the relevant kind."
    state="absent"
    if first is not None:
        state="provisional";phase="possible_mismatch";why="Only a provisional signal is supported. Do not assert entry, error, or recovery."
    if confirm is not None:
        state="confirmed"
        if binding.mode=="elevation":
            phase="confirmed_instruction_error";requested="descent" if binding.changed_direction==-1 else "ascent"
            contrary="uphill" if binding.changed_direction==-1 else "downhill"
            prog=f"I moved {contrary}, which is opposite to the requested {requested}."
            direction="downward" if binding.changed_direction==-1 else "upward"
            plans={"reorient_for_instructed_direction":f"Reorient to identify the {direction} route along the staircase."}
            why="Two resolved forward translations on this stair segment changed elevation opposite to the bound instruction direction."
        else:
            prog=binding.physical_progress
            if binding.clause.startswith("Turn right") and first is not None and (3 in acts[:first] and acts[:first].count(3)>acts[:first].count(2)):
                prog="I turned right. "+prog
            if binding.mode=="reference" and ref_conflict(binding,reference,t):
                phase="confirmed_reference_difference";why="A physical transition differs from the reference. This does not establish a violation of the instruction wording."
            elif binding.mode=="region" and witnessed(binding,rr,semantic_witness,t):
                phase="confirmed_instruction_error";why="Physical entry plus an independent grounded instruction/topology witness excludes this specific region or branch."
                prog=f"I entered the {binding.entered_category} area, which conflicts with the route specified by the instruction."
            else:
                phase="possible_mismatch";why="Physical entry has been confirmed; the current evidence does not rule out an allowed intermediate area or establish a unique intended entrance."
    judgment={"confirmed_instruction_error":"instruction_error","confirmed_reference_difference":"reference_difference_only"}.get(phase,"insufficient")
    can_return=(phase=="confirmed_instruction_error" and verified_return(return_witness,t,binding))
    if can_return:plans["return_to_verified_anchor"]="Retrace the path to the last identified route landmark."
    return dict(g,phase=phase,judgment=judgment,physical_event_state=state,
                first_evidence_step=first,confirmed_step=confirm,
                instruction_error_confirmed_step=confirm if phase=="confirmed_instruction_error" else None,
                allow_instruction_error=phase=="confirmed_instruction_error",allow_return=can_return,
                safe_progress=prog,permitted_plans=plans,reason=why)

def make_grant(row,replay_steps,executed_actions,ref_event=None,*,semantic_witness=None,return_witness=None):
    if len(replay_steps)!=row["step"]+1 or len(executed_actions)!=row["step"]:
        raise ValueError("Caller must pass pre-action prefix only")
    active=row.get("active_clause") or ""
    binding=BINDINGS.get(norm(active)) if active and norm(active) in norm(row["instruction"]) else None
    return evaluate(binding,replay_steps,executed_actions,reference=ref_event,
                    semantic_witness=semantic_witness,return_witness=return_witness)

def grants_for_rows(rows,prep=DEFAULT_PREP,ref=DEFAULT_REF):
    # No oracle four-file answers, node category, scene expectations or teacher judgments are used.
    ids={str(x["episode_id"]) for x in rows}
    data={str(x["episode_id"]):x for x in json.loads((prep/"annotations.ready.json").read_bytes()) if str(x["episode_id"]) in ids}
    refs=json.loads(ref.read_bytes());cache={};output={}
    for row in rows:
        e=str(row["episode_id"]); t=row["step"]
        if e not in cache:
            h=sha256(json.dumps(e,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
            cache[e]=json.loads((prep/"replays"/(h+".json")).read_bytes())
        rp=cache[e]
        if rp["alignment_status"]!="numeric_pass":raise ValueError("numeric replay alignment required")
        ann=data[e]
        if row["instruction"] not in ann["instructions"]:raise ValueError("instruction identity mismatch")
        active=BINDINGS.get(norm(row.get("active_clause",""))); reference=None
        if active and active.mode=="reference":
            # This adapter only binds the first passage of a reviewed instruction.
            history=refs.get(e) or []
            if history and history[0].get("step",t+1)<=t:reference=history[0]
        output[e,t]=make_grant(row,rp["steps"][:t+1],ann["executed_actions"][:t],reference)
    return output
