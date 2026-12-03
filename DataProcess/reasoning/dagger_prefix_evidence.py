"""Causal, teacher-only diagnostics for DAgger pre-action nodes. No model calls.

Motion certificates cover explicit initial stair directives and unconditioned
turn-then-advance directives. A matching demonstration prefix can support an
on-route observation; a different demonstration path NEVER proves an error.
Unbound later clauses, ambiguous topology, door ranks and invented return
directions are intentionally not inferred. No paths under pilot runs are used.
"""
import hashlib
import json
import math
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

VERSION='dagger-prefix-evidence-v1'
DATASETS={'dagger_r2r','dagger_rxr'}
HDR=r"^\s*(?:(?:now|please)\s+)?(?:(?:start|begin)\s+by\s+)?"
P=r"(?:the\s+|these\s+)?(?:(?:two|three|four|five|a few|[0-9]+)\s+)?(?:(?:wooden|carpeted|spiral|metal|stone|white|black|curved|red|brown|short|long|front|main)\s+){0,2}"
S=r"(?:stair(?:case|way|well|s)|steps?)\b"
STAIR=re.compile(HDR+r"(?:(?:continue|go|get|head|walk|move|proceed|climb|follow)\s+(?P<ad>up|down)(?:\s*stairs\b|\s+"+P+S+r")|(?P<vr>ascend|descend)\s+"+P+S+r")",re.I)
TURN=re.compile(HDR+r"(?:(?:(?:(?:slightly\s+)?turn|bear)\s+(?:(?:slightly|a little)\s+)?|(?:make|take)\s+(?:a\s+)?)(?:to\s+(?:the\s+)?)?(?P<sd>left|right))\s*(?:[,.]\s*|\s+)(?:and\s+)?(?:(?:then|now)\s+)?(?:walk|go|proceed|move|head|enter|exit|advance)\b",re.I)
def bind(s):
    if not isinstance(s,str):return None
    # RxR often starts with a static orientation description. Only remove it
    # when followed by the FIRST movement verb after a sentence/clause boundary.
    # Never skip a preceding imperative, conditional or landmark-triggered action.
    start=re.match(r"^\s*(?:(?:right\s+)?now\s+)?(?:you(?:\s+are|['’]re)\s+(?:standing|facing|in|at|on)\b|(?:you\s+(?:start|begin)|begin)\s+(?:at|in|on)\b)",s,re.I)
    if start:
        m=re.search(r"\b(?:(?:slightly\s+)?turn|make|take|bear|walk|go|move|head|exit|enter|pass|cross|continue|get|climb|ascend|descend|proceed|follow|stop|wait|look|rotate|face|reach|step|come|leave|stay|back|advance)\b",s[start.end():],re.I)
        if m:
            at=start.end()+m.start();lead=s[:at]
            if at<200 and re.search(r"[,.;:]\s*(?:now\s+)?$",lead,re.I) and not re.search(r"\b(?:if|when|once|after|before|until|while|next|then|first)\b",lead,re.I):s=s[at:]
    v=STAIR.match(s)
    if v:
        direction=v.group('ad') or v.group('vr')
        return 'stairs',1 if direction.lower() in ('up','ascend') else -1,s[v.start():v.end()].strip()
    v=TURN.match(s)
    if v:
        # Keep only the exact turn directive; the following motion licenses testing commitment.
        return 'turn',1 if v['sd'].lower()=='right' else -1,s[:v.end('sd')].strip()
    return None

def unknown(reason='no_verified_instruction_conflict_or_matching_reference_prefix'):
    return dict(version=VERSION,truth='unknown',reason=reason,evidence_kind='unresolved',
                instruction_span=None,observed_motion=None,first_evidence_step=None,confirmed_step=None,
                witness_steps=[],recovery_state=None,facts=[],allow_specific_return=False)
def clip(n):return round(float(n),3)
def sign(v):return 1 if v>0 else -1
def xyz(s):
    v=s.get('position');return tuple(float(x) for x in v) if isinstance(v,(list,tuple)) and len(v)==3 and all(isinstance(x,(int,float)) and math.isfinite(x) for x in v) else None
def changes(a,b):return math.hypot(b[0]-a[0],b[2]-a[2]),b[1]-a[1]
def candidates(s):return [str(x['category']) for x in s.get('region_candidates',[]) if isinstance(x,dict) and 'category' in x]
def on_stairs(s):return any(re.search(r'\b(?:stairs?|staircase|stairway|stairwell|steps)\b',c,re.I) for c in candidates(s))
def certified(truth,reason,kind,clause,motion,first,confirm,witness,facts,recovery=None):
    return dict(unknown(),truth=truth,reason=reason,evidence_kind=kind,instruction_span=clause,observed_motion=motion,
                first_evidence_step=first,confirmed_step=confirm,witness_steps=sorted(set(witness)),facts=facts,recovery_state=recovery)
def timeline(steps,actions,instruction,ref=None):
    """Element t is a function only of observed learner/reference prefixes <=t.
    ref may include aligned steps/actions of a *verified identical instruction*.
    No terminal distance, replay progress_ratio, action/source[t], future events,
    future images, or future recoveries are used in element t.
    """
    if not steps:return [],[]
    binding=bind(instruction);mode,direction,span=binding or (None,None,None)
    out=[unknown('initial_observation_no_committed_motion')];extras=[]
    rp,ra=(ref or (None,None));matched=rp is not None and len(rp)>0
    start=xyz(steps[0]); geometric_ok=start is not None and steps[0].get('step')==0
    matched=bool(matched and geometric_ok and xyz(rp[0]) and math.dist(start,xyz(rp[0]))<=.065)
    usable=geometric_ok and (mode!='stairs' or on_stairs(steps[0]))
    turn_net=0;turn_forward=0;turn_side=None;turn_first=None;turn_usable=True
    # Height thresholds match Habitat 0.25m translation; reject jitter/turns, steps
    # with no horizontal movement, extended landings or a changed stair assignment.
    streak=0;streak_sgn=0;streak_start=None;dy_total=0.;flat_m=0.;hold=None;anchor=None
    stair_ids={c.get('id') for c in steps[0].get('region_candidates',[]) if isinstance(c,dict) and on_stairs({'region_candidates':[c]}) and c.get('id') is not None}
    moved=False
    for t in range(1,len(steps)):
        q=steps[t];prev=steps[t-1];a=actions[t-1] if t-1<len(actions) else None
        pos=xyz(q);last=xyz(prev)
        if not geometric_ok or pos is None or last is None or q.get('step')!=t or a not in (0,1,2,3):
            geometric_ok=False;matched=False;usable=False;out.append(unknown('invalid_alignment_or_observed_transition'));continue
        dx,dy=changes(last,pos);rot=a in (2,3) and dx<.015 and abs(dy)<.015
        moved=moved or (a==1 and dx>=.12)
        if matched:
            matched=bool(t<len(rp) and t-1<len(ra) and rp[t].get('step')==t and a==ra[t-1] and xyz(rp[t]) and math.dist(pos,xyz(rp[t]))<=.065)
        g=unknown()
        if matched and moved:
            g=certified('confirmed_consistent','same_instruction_and_scene_matched_demonstration_actions_and_positions_through_t','matching_reference_prefix',None,None,None,t,[0,t],['Same starting pose, aligned actions and corresponding positions through this frame. No future frames or completion claim.'])
        if mode=='stairs' and usable:
            cur_ids={c.get('id') for c in q.get('region_candidates',[]) if isinstance(c,dict) and on_stairs({'region_candidates':[c]}) and c.get('id') is not None}
            if not stair_ids or not (stair_ids&cur_ids):
                usable=False;hold=None
            elif rot or (a==1 and dx<.015 and abs(dy)<.015):
                pass
            elif a==1 and .12<=dx<=.35 and .06<=abs(dy)<=.30:
                s=sign(dy);flat_m=0.
                if s!=streak_sgn:
                    streak=0;streak_start=t;dy_total=0.;streak_sgn=s;hold=None
                streak+=1;dy_total+=dy
                if streak>=2 and abs(dy_total)>=.20 and hold is None:
                    first=streak_start;motion='ascended' if s>0 else 'descended';w=list(range(first-1,t+1))
                    if s!=direction:
                        hold=certified('confirmed_error','two_translations_opposite_explicit_stair_direction','initial_stair_direction',span,motion,first,t,w,
                                       [f'Actions {first-1} through {t-1} include two or more observed translations on the starting stairs with signed cumulative height change {clip(dy_total)} m.'])
                        if anchor is None:anchor=xyz(steps[first-1])
                        extras.append(t)
                    elif anchor is None:
                        hold=certified('confirmed_consistent','two_translations_along_explicit_stair_direction','initial_stair_direction',span,motion,first,t,w,
                                       [f'Starting stair segment: measured height change {clip(dy_total)} m in the explicitly requested direction. Limited to this movement.'])
                if s==direction and anchor is not None and streak>=2 and abs(dy_total)>=.20:
                    # Direction can be right before a prior error is undone. Require returning
                    # to and vertically reaching the original anchor on the same stair region.
                    if (pos[1]-anchor[1])*direction>=-.045 and changes(anchor,pos)[0]<=.40:
                        hold=certified('confirmed_consistent','returned_to_stair_error_onset_and_moving_in_requested_direction','recovered_stair_direction',span,'ascended' if s>0 else 'descended',streak_start,t,list(range(streak_start-1,t+1)),
                                       ['Measured return to the vicinity and elevation of the wrong-direction onset on the same stairs; subsequent motion already points in the requested direction. Entire route remains unverified.'],'recovered_stair_displacement')
                        extras.append(t);anchor=None
            else:
                hold=None;streak=0;streak_sgn=0;flat_m+=dx
                if a!=1 or flat_m>.40 or abs(dy)>.30:usable=False
            if usable and hold is not None:g=hold
        elif mode=='turn' and turn_usable:
            if rot and turn_forward==0: turn_net+= 15 if a==3 else -15
            elif a==1 and .16<=dx<=.34 and abs(dy)<.05:
                angle=((turn_net+180)%360)-180
                if turn_forward==0:
                    if abs(turn_net)>125 or abs(angle)<55 or abs(angle)>120:
                        turn_usable=False
                    else:turn_side=sign(angle);turn_first=t
                if turn_usable:
                    turn_forward+=1
                    if turn_forward==2 and turn_side!=direction and changes(start,pos)[0]>=.38:
                        motion='turned_right_and_advanced' if turn_side>0 else 'turned_left_and_advanced'
                        hold=certified('confirmed_error','first_committed_advance_to_opposite_side_of_unconditional_initial_turn','initial_turn_and_advance',span,motion,turn_first,t,[0,turn_first-1,turn_first,t],
                                       [f'Action prefix before translating had net turn {turn_net} degrees from the initial orientation (right positive); the first two uninterrupted advances moved {clip(changes(start,pos)[0])} m.'])
                        extras.append(t)
                    if turn_forward>4:turn_usable=False;hold=None
            elif rot and turn_forward>=2:
                if hold is not None:g=hold
                # Once orientation changes, subsequent movement is unbound. Hold this
                # pre-action state, but do not claim a lasting error after that movement.
                turn_usable=False
            else:turn_usable=False;hold=None
            if turn_usable and hold is not None:g=hold
        if matched and moved and g['truth']=='confirmed_error':
            g=dict(unknown('demonstration_and_local_constraint_conflict'),instruction_span=span)
        # Report physical observations as teacher-only facts; label alone never implies these
        # room categories or metric facts are perceptible in the student RGB.
        facts=[f'Last completed action index {t-1}, primitive {a}; horizontal displacement {clip(dx)} m, height change {clip(dy)} m.',
               'Current mapped candidates: '+(', '.join(candidates(q)) or 'none')+'. Region membership alone does not establish an instruction violation.']
        out.append(dict(g,facts=g['facts']+facts))
    return out,sorted(k for k in set(extras) if out[k]['truth']=='confirmed_error' or out[k]['recovery_state'] is not None)

def _rname(id_):
    return hashlib.sha256(json.dumps(str(id_),sort_keys=True,ensure_ascii=False).encode()).hexdigest()+'.json'
def _replay(prep,ep,group):
    fn=prep/'replays'/_rname(ep)
    if not fn.is_file():return None
    v=json.loads(fn.read_bytes())
    if v.get('dataset')!=group or str(v.get('episode_id'))!=str(ep) or v.get('alignment_status')!='numeric_pass':return None
    return v
@lru_cache(maxsize=2)
def _refidx(path):
    f=Path(path)/'annotations.ready.json'
    if not f.is_file():return {}
    res={}
    for r in json.loads(f.read_bytes()):
        act=r.get('actions') or []
        if act and act[0]==-1:
            res[str(r['id'])]=(r['video'],tuple(r['instructions']),bytes(a if type(a) is int and a in (0,1,2,3) else 255 for a in act[1:]))
    return res
@lru_cache(maxsize=96)
def _trace(p,ep,video,act,ins):
    prep=Path(p);group=prep.name
    if group not in DATASETS:raise ValueError('DAgger-only prefix adjudication')
    v=_replay(prep,ep,group)
    if not v:return [],[]
    # Only attempt a positive match from the *same* ordinary instruction, scene/video,
    # initial SE(2) pose, actions and coordinates. Reference differences never imply error.
    refdir=prep.parent.parent.parent/'full_qwen35_27b'/'preparation'/group.removeprefix('dagger_')
    entry=_refidx(str(refdir)).get(str(ep));ref=None
    if entry and entry[0]==video and ins in entry[1]:
        rv=_replay(refdir,ep,refdir.name)
        if rv and isinstance(v.get('yaw'),(int,float)) and isinstance(rv.get('yaw'),(int,float)) and abs((rv['yaw']-v['yaw']+180)%360-180)<=.5:ref=(rv['steps'],entry[2])
    return timeline(v['steps'],act,ins,ref)
def _data(prep_dir,ep,ins):
    p=Path(prep_dir)
    if p.name not in DATASETS:raise ValueError('DAgger-only prefix adjudication')
    if ins not in ep.get('instructions',[]):return [],[]
    act=ep.get('executed_actions')
    if not isinstance(act,(bytes,tuple,list)):return [],[]
    observed=bytes(a if type(a) is int and a in (0,1,2,3) else 255 for a in act)
    return _trace(str(p),str(ep['episode_id']),ep.get('video'),observed,ins)
def prefix_evidence(prep_dir,episode,step,instruction):
    states,_=_data(prep_dir,episode,instruction)
    if type(step) is not int or not 0<=step<len(states):return unknown('prefix_missing_or_unaligned')
    return dict(states[step],facts=list(states[step]['facts']),witness_steps=list(states[step]['witness_steps']))
def extra_witness_steps(prep_dir,episode,instruction):
    return list(_data(prep_dir,episode,instruction)[1])
