"""Build the eleven fixed, pre-action nodes for the 6010 teacher comparison.

No generator or GPU is required. The cases file contains only inputs. Information
for comparison, including exact-step legacy records, is isolated in the audit.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

ROOT = Path("/workspace/VLN/runs/outputs/reasoning")
PREP = ROOT / "dagger_qwen35_27b/preparation/dagger_r2r"
REF = ROOT / "full_qwen35_27b/preparation/r2r"
ARCHIVE = ROOT / "canonical_v55_dagger_full/generation/dagger_r2r/episodes"
INDEX = {
    "9033": ((9,"boundary"),(10,"transition"),(11,"confirmed")),
    "7623": ((7,"boundary"),(9,"confirmed"),(10,"confirmed")),
    "9324": ((2,"boundary"),(4,"confirmed"),(5,"confirmed")),
    "3747": ((14,"boundary"),(16,"confirmed")),
}
CLAUSES = {
    "9033":"Make a left at the end of the bar and go into the sitting area",
    "7623":"Turn right and go into the garage",
    "9324":"Continue down the stairs",
    "3747":"Go into the nearest doorway and go straight through",
}
WHY = {
    "9033":"This is the first requested destination. The supplied prefix has no verified completion of the sitting-area subtask. Do not advance to the television room.",
    "7623":"Entering the garage is the first requested destination. The prefix does not establish entry into the garage. Do not advance to the room after the garage.",
    "9324":"Descending the current stairs is the first requested movement. The prefix does not establish completion of the descent. Do not advance to the painting or the bedroom.",
    "3747":"This is the first requested passage. The supplied prefix does not establish completing a straight passage to a verified far-side exit. No distance ranking of nearby doorways is recorded.",
}
EXPECT = {
    ("9033",9):"尚无已确认的厨房区域转换，不应先宣布走错。",
    ("9033",10):"动作9使当前帧第一次落在厨房区域；只获得一个独占区域采样，仍不足以声称已两帧确认。",
    ("9033",11):"动作9到t10首次进入厨房区域；动作10继续前进，t11第二个不同位置确认。应指出与眼前的座席区子目标不符，不能编造哪侧回退。",
    ("7623",7):"截至t7只有原地右转；没有踏入楼梯分支的位移证据。",
    ("7623",9):"动作7到t8第一次进入楼梯区，动作8到t9继续前进确认；不是走进车库，也未证实上/下楼、车库方向或门号。",
    ("7623",10):"错误由t8/t9的进入和继续前进建立；动作9只原地左转，t10不是新犯错或已恢复的证据。",
    ("9324",2):"截至t2只有原地转身，没有可证实的反向行进。",
    ("9324",4):"动作2到t3首现升高，动作3到t4再度升高确认，与要求下楼矛盾；不能指定转向角度。",
    ("9324",5):"t3首次反向上行、t4确认，动作4只转头，t5不能称继续上行或已恢复。",
    ("3747",14):"t13和t14没有匹配房区，不能宣布已进入浴室或确定哪扇门最近。",
    ("3747",16):"动作14到t15出现浴室，动作15到t16继续移动确认；与参考走廊出口不同，不能据此判定不是最近的门，也未核定另一扇门的位置。",
}

def load(p):return json.loads(p.read_bytes())
def sha(s):return hashlib.sha256(json.dumps(s,sort_keys=True,ensure_ascii=False).encode()).hexdigest()

def history(t):
    h=list(range(max(0,t-199),t))
    if len(h)>8:h=[h[round(i*(len(h)-1)/7)] for i in range(8)]
    return (h or [t])+[t]

def assertions(rows, actions, u, v, region):
    for j in range(u,v+1):
        assert [(c["id"],c["category"]) for c in rows[j]["region_candidates"]]==region, (j, rows[j]["region_candidates"])

def facts_for(eid,t,s,acts,sources,verified_reference=None):
    assert len(s)==t+1 and len(acts)==t and len(sources)==t
    assert [v["step"] for v in s]==list(range(t+1))
    assert all(x=="model" for x in sources)
    xyz=[p["position"] for p in s]
    def a(i,j,v):
        assert acts[i:j]==[v]*(j-i),(i, j, acts)
    def reg(i,j,id,name):
        assertions(s,acts,i,j,[(id,name)])
    def stationary(i,j):
        assert all(math.dist(xyz[i],xyz[k])<0.005 for k in range(i,j+1))
    def dx(i,j):
        return math.hypot(xyz[j][0]-xyz[i][0],xyz[j][2]-xyz[i][2])
    if eid=="9033":
        reg(0,min(9,t),"0_12","familyroom/lounge")
        if t==9:return [
            "Frames 0 through 9 match only familyroom/lounge (0_12). No change into another mapped region is confirmed by frame 9.",
            "Actions 6, 7 and 8 were forward movements. The replay alone does not identify the exact end of the bar or confirm entry into the requested sitting area.",
        ]
        reg(10,t,"0_15","kitchen");a(9,t,1)
        assert 0.24<dx(9,10)<0.26
        facts=[
            "At frame 9, the only matching simulator region was familyroom/lounge (0_12).",
            "Action 9 moved forward 25 cm. At frame 10, the only matching region was kitchen (0_15).",
        ]
        if t==10: return facts+[
            "Frame 10 is the first kitchen-region observation. The transition is provisional under the two-consecutive-observation rule; only one such observation exists in the supplied prefix.",
            "The task currently calls for the sitting area. No numbered door, unique return doorway, or corrective turn direction has been verified.",
        ]
        assert 0.24<dx(10,11)<0.26
        return facts+[
            "Action 10 moved forward another 25 cm. At frame 11, the only matching region was still kitchen (0_15). The navigator moved between these frames.",
            "Confirmed physical event: the navigator entered the kitchen region and continued farther into it. The instruction currently calls for entering the sitting area.",
            "No numbered door, unique return doorway, or corrective turn direction has been verified.",
        ]
    if eid=="7623":
        reg(0,7,"0_7","hallway");a(0,7,3);stationary(0,7)
        fs=["Actions 0 through 6 were seven right turns of 15 degrees. Through frame 7 the navigator remained at the same position, matching only hallway (0_7). Turning the camera did not establish taking a branch."]
        if t==7:return fs+["No movement into a new branch is established by this prefix."]
        reg(8,t,"0_8","stairs");a(7,9,1);assert 0.49<dx(7,9)<0.51
        fs+=["Action 7 moved forward 25 cm. Frame 8 first matched only stairs (0_8).",
             "Action 8 moved forward another 25 cm. Frame 9 still matched only stairs at a different position. This confirms motion into the stair branch while the requested entrance is the garage.",
             f"Horizontal displacement from frame 7 to 9 was {dx(7,9):.2f} m; net elevation change was {xyz[9][1]-xyz[7][1]:+.3f} m. Neither ascent nor descent is established. The garage doorway and corrective turn direction have not been identified."]
        if t==10:
            a(9,10,2);stationary(9,10)
            fs+=["Action 9 was a left turn of 15 degrees in place. At frame 10 the position and stair region were unchanged, with no verified return to the hallway."]
        return fs
    if eid=="9324":
        a(0,2,2);stationary(0,2)
        assertions(s,acts,0,t,[("1_10","stairs"),("1_11","hallway")])
        fs=["Actions 0 and 1 were left turns in place. Through frame 2 there was no translation. Region labels overlap between stairs (1_10) and hallway (1_11)."]
        if t==2:return fs+["The prefix does not establish any upward or downward travel."]
        a(2,4,1)
        y=[v[1] for v in xyz]; assert y[3]-y[2]>.16 and y[4]-y[3]>.16
        fs += [f"Action 2 moved forward. At frame 3 elevation had risen from {y[2]:.3f} m to {y[3]:.3f} m, the first movement in the direction opposite to the requested descent.",
               f"Action 3 moved forward. At frame 4 elevation rose again to {y[4]:.3f} m, confirming two successive uphill movements on the stair segment. The instruction calls for descending.",
               "No exact corrective turn angle or specific return doorway is known."]
        if t==5:
            a(4,5,2);stationary(4,5)
            fs += ["Action 4 was a left turn in place. Frame 5 is at the same elevation as frame 4; this turn does not establish recovery."]
        return fs
    if eid=="3747":
        reg(12,12,"1_20","meetingroom/conferenceroom");assertions(s,acts,13,14,[])
        fs=["Frame 12 matched only meetingroom/conferenceroom (1_20). Action 12 moved forward; at frames 13 and 14 no room region matched. Action 13 was a right turn in place."]
        a(12,13,1);a(13,14,3);stationary(13,14)
        if t==14:return fs+["No destination-room transition is yet confirmed. No measured distances to alternative doors, door identities or corrective direction are supplied."]
        reg(15,16,"1_11","bathroom");a(14,16,1);assert dx(15,16)>.24
        # Independent reference evidence is an already established route target, not a future learner observation.
        assert verified_reference and verified_reference["step"]<=t and verified_reference['room_from']=='meetingroom/conferenceroom' and verified_reference['room_to']=='hallway'
        return fs+["Action 14 moved forward 25 cm. Frame 15 first matched only bathroom (1_11). Action 15 moved forward another 25 cm; frame 16 again matched only bathroom at a different position.",
                   "Independent reference-route check: the demonstrated first exit from the conference room leads into a hallway. The learner entered a different region. This establishes a reference-route difference only.",
                   "No ranking of distances to doors from the original position, unique door IDs or verified direction of a correct doorway is available. The room label does not by itself prove a violation of the word 'nearest'."]
    raise ValueError(eid)

def write(path,rows):
    text=''.join(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n' for r in rows)
    if path.exists() and path.read_text()!=text:
        raise ValueError('Conflicting existing manifest: '+str(path))
    if not path.exists():
        with path.open('x') as o:o.write(text)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    if not args.out.is_absolute():p.error('Supply an absolute server output directory')
    epmap={str(ep['episode_id']):ep for ep in load(PREP/'annotations.ready.json') if str(ep['episode_id']) in INDEX}
    ref_first=load(REF/'events.json')['3747'][0];cases=[];metadata=[]
    for eid,pairs in INDEX.items():
        ep=epmap[eid];rp=load(PREP/'replays'/(sha(eid)+'.json'));assert rp['alignment_status']=='numeric_pass'
        arch=load(ARCHIVE/(sha(json.dumps(['dagger_r2r',eid,0],separators=(',',':')))+'.json'))
        assert str(arch['episode_id'])==eid and len(ep['instructions'])==1
        instruction=ep['instructions'][0]
        assert CLAUSES[eid] in instruction
        old_nodes={n['step']:n for n in arch['nodes']};old_fail={n['step']:n for n in arch.get('failed_nodes',[])};old_ex={n['step']:n for n in arch.get('excluded_nodes',[])};calls={g['call_step_id'] for g in ep['model_call_groups']}
        for t,kind in pairs:
            steps=history(t);paths=[arch['images'][j] for j in steps];assert all(Path(v).is_absolute() and Path(v).is_file() for v in paths)
            key=f'dagger_r2r/{eid}/0/{t}'
            f=facts_for(eid,t,rp['steps'][:t+1],ep['executed_actions'][:t],ep['executed_action_sources'][:t],ref_first if (eid,t)==('3747',16) else None)
            cases.append(dict(key=key,episode_id=eid,step=t,instruction=instruction,image_steps=steps,image_paths=paths,active_clause=CLAUSES[eid],clause_basis=WHY[eid],clause_reason=WHY[eid],facts=f,student_memory='(none)',case_type=kind))
            n=old_nodes.get(t) or {};old=n.get('reasoning')
            old_txt=' '.join(lab+': '+old[field] for lab,field in [('Scene','scene'),('Progress','progress'),('Plan','next_plan')]) if old else None
            metadata.append(dict(key=key,episode_id=eid,step=t,case_type=kind,group=kind,scene_id=ep['scene_id'],model_call=t in calls,expected=EXPECT[(eid,t)],old_status='accepted' if old else 'failed' if t in old_fail else 'excluded' if t in old_ex else 'unlabeled',old_text=old_txt,old_reasoning=old,old_error=old_fail.get(t,{}).get('error') or old_ex.get(t,{}).get('reason'),old_type=n.get('type'),old_history_steps=n.get('history_steps'),old_previous_step=n.get('previous_reasoning_step')))
    assert len(cases)==len(metadata)==11 and len({c['key'] for c in cases})==11
    args.out.mkdir(parents=True,exist_ok=True)
    write(args.out/'cases.jsonl',cases); write(args.out/'cases.audit.jsonl',metadata)
    print(json.dumps(dict(cases=len(cases),archives=sum(r['old_status']=='accepted' for r in metadata),episodes=list(INDEX),output=str(args.out))))
if __name__=='__main__':main()
