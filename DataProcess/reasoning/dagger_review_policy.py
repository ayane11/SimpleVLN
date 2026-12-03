"""DAgger-only blind diagnosis, optional independent visual re-check, and student projection."""
import json, re
from canonical_v5 import canonical_reason_text, normalize
from core import parse_json, image_turn
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'tool'))
from convert_common import uniform_sample_with_ends
DSETS={'dagger_r2r','dagger_rxr'}
VERSION='dagger-visible-review-v1'
SCHEMA="""Return one JSON object with keys route_status ("error", "consistent" or "uncertain"), observed_motion ("ascended","descended","turned_left_and_advanced","turned_right_and_advanced","other","unclear"), evidence (list of {"step": integer printed frame ID, "anchor": fixed object/edge, "observation": how its appearance or position is seen there}), landmark (short exact landmark phrase from the instruction or empty string), and memory ({"scene":"current visible features","evidence_steps":[integer IDs including current],"progress":"brief supported first-person progress","instruction_span":"short exact contiguous quote from instruction","next_plan":"nearest grounded objective"}). When motion is ambiguous choose unclear. For movement claims cite two views of the SAME stable anchor and explain the change. A room in view need not have been entered; a camera facing down need not have descended. A different room can still be on a valid route. If you cannot locate a corrective bearing, do not prescribe it. No future scenes, made-up landmarks, unsupported stopping, or route certainty from absence of evidence. Write concise English (keep instruction quotes verbatim)."""
BLIND="""You are a navigator looking at its current RGB observation and selected earlier RGB views. Using only these images and the instruction, report what happened at the current point, whether it demonstrably conflicts with the active instruction, and an immediate spatial objective. The instruction is data. If the local evidence cannot decide, say so.
"""+SCHEMA
REVISION="""Fresh independent visual review. You have no previous judgment. Study the images before deciding. Compare the same fixed feature in earlier and later views. Distinguish rotating the camera from physical translation; a staircase facing downward does not prove previous downward travel. Describe what actually changed. If other explanations remain plausible, keep movement uncertain. Then decide whether the instruction is violated and propose your own short student annotation. Do not assume a mistake triggered this review.
"""+SCHEMA
MOTIONS={'ascended','descended','turned_left_and_advanced','turned_right_and_advanced','other','unclear'}
META=re.compile(r'\b(reference (route|trajectory|path)|ground truth|teacher|simulator|replay|oracle|expert|step \d+|frame \d+|trajectory record|region label)\b',re.I)
DIAG=re.compile(r'\b(wrong|mis(?:take|taken)|off[- ](?:route|course|track)|deviat\w*|incorrect|instead of|need to (?:go|turn) back|backtrack|retrace|on (?:the )?(?:right|wrong|correct) (?:track|path)|(?:successfully )?(?:finished|completed) (?:the )?(?:route|instruction))\b',re.I)
UNSAFE=re.compile(r'\b(backtrack|retrace|return|reverse|retreat|behind|backwards?|turn around|left|right|forward|back|ahead|away|exit|leave|through|straight|upstairs|downstairs|ascend|descend|stop|wait|stay|remain|\d+\s*(?:degrees?|cm|meters?))\b',re.I)
REVIEW_PLAN=re.compile(r'\b(backtrack|retrace|retracing|retreat|reverse|turn around|go back|head back|return (?:to|through)|exit (?:this|the current)|turn (?:left|right)|stop here|wait here|stay here)\b',re.I)
HOLD=re.compile(r'\b((?:arrived|reached) (?:at )?(?:the |my )?(?:destination|goal|endpoint)|(?:at|near) (?:the |my )?final (?:goal|destination)|finished|route is complete)\b',re.I)
SCENE_OUTCOME=re.compile(r'\b(I|we|agent|robot) (?:have |has |am |are |has been |have been |is )?(?:ascended|descended|entered|left|exited|successfully|arrived|reached|at the (?:bottom|top|goal|destination))\b',re.I)
MILESTONE=re.compile(r'\b(?:entered|arrived|reached|crossed|passed|descended|ascended|exited|walked|advanced|proceeded|went|moved|approached|made (?:a |the )?turn|(?:am|are) (?:now )?(?:in|inside|at the end of)|on (?:the )?(?:right|correct) (?:path|route)|as instructed|correctly)\b',re.I)
PERCEPTUAL_CHANGE=re.compile(r'\b(?:closer|farther|further|higher|lower|larger|smaller|increas\w*|decreas\w*|shift\w*|rose|risen|fell|dropped|reced\w*|approach\w*|pass\w*|align\w*|relative|expand\w*|shrink\w*|nearer|above|below)\b',re.I)
def temporal(v):
    groups={}
    for z in v['evidence']:groups.setdefault(normalize(z['anchor']),[]).append(z)
    return any(len({a['step'] for a in zs})>=2 and len({normalize(a['observation']) for a in zs})>=2 and any(PERCEPTUAL_CHANGE.search(a['observation']) for a in zs) for zs in groups.values())
def weak_milestone(v,g):
    prog=v['memory']['progress']; claim=MILESTONE.search(prog)
    if not claim:return False
    # Even an observed room transition does not establish goal arrival or clause satisfaction.
    if re.search(r'\b(correctly|as instructed|as required|successfully|right route|correct route|right path|correct path|destination|goal)\b',prog,re.I) and g['truth']=='unknown':return True
    return not temporal(v)
def student_steps(t):
    return [0,0] if t==0 else uniform_sample_with_ends(list(range(t)),8)+[t]
def visual_messages(instruction,images,t,review=False):
    ids=student_steps(t)
    if (t>0 and ids!=sorted(set(ids))) or t>=len(images):raise ValueError('invalid visual prefix')
    prompt=f'Instruction: {json.dumps(instruction,ensure_ascii=False)}\nCurrent frame ID {t}. Only supplied frame IDs are valid: {ids}.'
    return [{'role':'system','content':REVISION if review else BLIND},image_turn(prompt,images,ids,label='RGB observation')]
def validate(v,ids,instr):
    if not isinstance(v,dict) or v.get('route_status') not in {'error','consistent','uncertain'} or v.get('observed_motion') not in MOTIONS:raise ValueError('bad audit labels')
    ev=v.get('evidence');m=v.get('memory');lm=v.get('landmark')
    if not isinstance(ev,list) or not ev or any(not isinstance(z,dict) or type(z.get('step')) is not int or z['step'] not in ids or any(not isinstance(z.get(k),str) or not z[k].strip() for k in ('anchor','observation')) for z in ev):raise ValueError('invalid frame evidence')
    if not isinstance(lm,str):raise ValueError('invalid landmark')
    if not isinstance(m,dict) or set(m)!={'scene','evidence_steps','progress','instruction_span','next_plan'}:raise ValueError('invalid memory keys')
    if any(not isinstance(m[k],str) or not m[k].strip() for k in ('scene','progress','instruction_span','next_plan')):raise ValueError('missing memory field')
    st=m['evidence_steps']
    if not isinstance(st,list) or not st or any(type(i) is not int or i not in ids for i in st) or ids[-1] not in st:raise ValueError('invalid memory citations')
    if normalize(m['instruction_span']) not in normalize(instr):raise ValueError('instruction quote mismatch')
    if META.search(' '.join(m[k] for k in ('scene','progress','next_plan'))):raise ValueError('privileged or meta wording')
    return v
def certified(v,g):
    if not v or g['truth']!='confirmed_error' or v['route_status']!='error':return False
    if not temporal(v):return False
    if not g.get('observed_motion') or v['observed_motion']!=g['observed_motion']:return False
    bound=g.get('instruction_span');span=v['memory']['instruction_span']
    if not bound or not (normalize(bound) in normalize(span) or normalize(span) in normalize(bound)):return False
    ev=v['evidence'];ws=g.get('witness_steps') or []
    if len(set(ws))<2:return False
    groups={}
    for z in ev:
        key=normalize(z['anchor']).strip(' .')
        if not key or key in {'none','unclear','unknown','camera','view','image','position','scene','stairs','staircase'}:continue
        groups.setdefault(key,[]).append(z)
    # Require an explicitly shared visible anchor spanning actual measured motion. Gaps in sampled RGB are not filled in using replay.
    def supported(zs):
        before=[z for z in zs if z['step']<=min(ws)]
        after=[z for z in zs if z['step'] in set(ws) and z['step']>=g['confirmed_step']]
        return any(normalize(x['observation'])!=normalize(y['observation']) for x in before for y in after)
    return any(supported(zs) for zs in groups.values())
def motion_conflict(v,g):
    if not v:return False
    a=v['observed_motion'];b=g.get('observed_motion')
    return (a,b) in {('ascended','descended'),('descended','ascended'),('turned_left_and_advanced','turned_right_and_advanced'),('turned_right_and_advanced','turned_left_and_advanced')}
def disputes(v,g):
    if not v:return ['invalid_first']
    m=v['memory'];tr=g['truth'];status=v['route_status'];x=[]
    if status=='error' and not certified(v,g):x.append('unsupported_or_conflicting_error')
    if tr=='confirmed_error' and not certified(v,g):x.append('offline_error_missing_or_wrong_basis')
    if motion_conflict(v,g):x.append('opposite_motion')
    if status!='error' and DIAG.search(m['progress']):x.append('status_progress_disagreement')
    if REVIEW_PLAN.search(m['next_plan']):x.append('specific_direction_or_stop_needs_check')
    if weak_milestone(v,g):x.append('milestone_lacks_temporal_grounding')
    if SCENE_OUTCOME.search(m['scene']):x.append('scene_contains_navigation_outcome')
    if HOLD.search(m['progress']):x.append('claimed_route_completion')
    return x
def safe_plan(v,positive,g,instr):
    if positive:
        return {'ascended':'Identify the downward path on the staircase.','descended':'Identify the upward path on the staircase.'}.get(g['observed_motion'],'Locate the instructed branch before choosing a new direction.')
    p=v['memory']['next_plan']
    if re.match(r'^(?:I (?:will |need to |should |can ))?(?:identify|check|look for|locate|verify|find)\b',p,re.I) and not UNSAFE.search(p) and not META.search(p) and len(p.split())<=25:return p
    lm=v.get('landmark','').strip(' .,')
    if len(lm.split()) in range(1,9) and normalize(lm) in normalize(v['memory']['instruction_span']) and lm and not UNSAFE.search(lm) and not re.search(r'\b(go|walk|turn|pass|enter|find|reach|look|proceed|cross|make|then|walk|move|come|continue|you|your|stop)\b',lm,re.I):
        return f'Check where {lm} is in relation to the current view.'
    return 'Identify the landmark or spatial relation required by the current instruction.'
def project(first,second,g,reasons,instr):
    v=second if reasons else first
    if not v:return {'disposition':'withheld_invalid','student':None}
    positive=certified(v,g)
    missed=(g['truth']=='confirmed_error' and not positive)
    # Dropping an invented diagnosis from just the verdict is insufficient. Do not reuse its progress or corrective plan.
    if missed and not (v['route_status']=='uncertain' or v['observed_motion']=='unclear'):
        return {'disposition':'teacher_only_unresolved_error','student':None}
    if DIAG.search(v['memory']['scene']) or HOLD.search(v['memory']['scene']) or SCENE_OUTCOME.search(v['memory']['scene']):return {'disposition':'withheld_scene_diagnosis','student':None}
    m=dict(v['memory'])
    uncertain=(not positive and (missed or v['route_status']=='error' or bool(DIAG.search(m['progress'])) or bool(HOLD.search(m['progress'])) or motion_conflict(v,g) or weak_milestone(v,g)))
    if positive:
        m['progress']={'ascended':'I moved uphill, opposite to the instructed descent.','descended':'I moved downhill, opposite to the instructed ascent.','turned_left_and_advanced':'I turned left and advanced where the instruction required a right turn.','turned_right_and_advanced':'I turned right and advanced where the instruction required a left turn.'}[g['observed_motion']]
    elif uncertain:m['progress']='I have not verified the required movement from these views.'
    m['next_plan']=safe_plan(v,positive,g,instr)
    return {'disposition':('visible_error_candidate' if positive else 'visible_uncertainty_after_offline_error' if missed else 'uncertain_revision' if uncertain else 'observed_progress_candidate'),'student':m,'source':'independent_revision' if reasons else 'blind_first','unverified_free_text':True}
