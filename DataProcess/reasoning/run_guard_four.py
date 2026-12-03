"""Two-stage teacher pilot on 11 exact archived observations; server-local only."""
import argparse, concurrent.futures, hashlib, json, math, os, re, shutil, sys, time, urllib.request, urllib.error
from pathlib import Path
from run_oracle_four import ALLOWED, dump, parse_json, encoded_image, BASE
from correction_evidence_gate import grants_for_rows, DEFAULT_PREP, DEFAULT_REF
from prepare_oracle_four import sha as episode_hash

CONFIG={'model':'qwen35-27b','temperature':0,'seed':6010,'max_tokens':1100,'chat_template_kwargs':{'enable_thinking':False}}
ROUTE={'instruction_error','possible_mismatch','unresolved','consistent'}
CHOICES={'verify_active_objective','reorient_for_instructed_direction','return_to_verified_anchor','none'}
PRIV=re.compile(r'\b(reference (route|path|trajectory)|simulator|region label|replay|mapped region|offline record)\b',re.I)
def norm(s):return ' '.join(s.lower().split())
def parse_record(row,rp,ann,ref=None):
    t=row['step']; steps=rp['steps'][:t+1]; acts=ann['executed_actions'][:t]
    assert rp['alignment_status']=='numeric_pass' and len(steps)==t+1 and len(acts)==t
    out=[]
    for i,s in enumerate(steps):
        assert s['step']==i
        rr={'frame':i,'region_candidates':[c['category'] for c in s['region_candidates']]}
        if i:
            a=steps[i-1]['position'];b=s['position']
            rr.update(preceding_action_index=i-1,action={0:'stop',1:'move forward',2:'turn left',3:'turn right'}[acts[i-1]],horizontal_m=round(math.hypot(b[0]-a[0],b[2]-a[2]),3),height_change_m=round(b[1]-a[1],3))
        out.append(rr)
    # The reference comparison was present only for the already-confirmed demonstration comparison in the paired input.
    prior= any('Independent reference-route check:' in s for s in row['facts'])
    reference=None
    if prior:
        assert ref and ref['step']<=t
        reference={'demonstrated_from':ref['room_from'],'demonstrated_to':ref['room_to']}
    return {'learner_prefix':out,'independent_demonstration_transition':reference}
def message(row,sys_prompt,extra=None):
    ids=row['image_steps'];t=row['step'];paths=row['image_paths']
    assert ids[-1]==t and ids==sorted(set(ids)) and len(ids)==len(paths) and all(0<=i<=t for i in ids)
    assert all(Path(p).stem.isdigit() and int(Path(p).stem)==i for i,p in zip(ids,paths))
    user=[{'type':'text','text':'Instruction: '+json.dumps(row['instruction'],ensure_ascii=False)+'\nBefore action at frame '+str(t)+'. No previous student memory is supplied.'}]
    if extra is not None:user.append({'type':'text','text':json.dumps(extra,ensure_ascii=False)})
    for i,p in zip(ids,paths):
        user.extend([{'type':'text','text':f'Frame {i} ('+('current' if i==t else 'history')+')'},{'type':'image','image':p}])
    return [{'role':'system','content':sys_prompt},{'role':'user','content':user}]
def validate(p,stage,r):
    if not isinstance(p,dict) or set(p)!={'audit','memory'}:raise ValueError('expected audit and memory')
    a,m=p['audit'],p['memory'];t=r['step']
    def ids(xs,cur):return isinstance(xs,list) and bool(xs) and all(type(i) is int and i in r['image_steps'] for i in xs) and (not cur or t in xs)
    if stage=='blind':
        if a['route_status'] not in ROUTE or not ids(a['evidence_steps'],False):raise ValueError('invalid blind status or evidence IDs')
        ks=['visual_basis']
    else:
        if a['judgment'] not in {'instruction_error','reference_difference_only','insufficient','consistent'} or a['selected_plan_id'] not in CHOICES:raise ValueError('invalid audit judgment/plan')
        if any(type(a[k]) is not bool for k in ('blind_scene_supported','blind_error_visually_supported')):raise ValueError('missing audit boolean')
        ks=['record_basis','visual_basis','unsupported_detail']
    if any(not isinstance(a[k],str) or not a[k].strip() for k in ks):raise ValueError('empty audit')
    if any(not isinstance(m[k],str) or not m[k].strip() for k in ('scene','instruction_span','next_plan','progress')) or not ids(m['evidence_steps'],True):raise ValueError('invalid memory fields/evidence')
    if norm(m['instruction_span']) not in norm(r['instruction']):raise ValueError('invalid instruction span')
def call(row,stage,msg):
    record={'messages':msg,'raw':None,'parsed':None,'valid':False,'error':None,'submitted_model':False,'settings':CONFIG}
    record['input_hash']=hashlib.sha256(json.dumps([msg,CONFIG],sort_keys=True).encode()).hexdigest()
    try:
        content=[]
        for v in msg[1]['content']:
            if v['type']!='image':content.append(v);continue
            p=Path(v['image']);s=p.stat()
            url=encoded_image(str(p),s.st_mtime_ns,s.st_size,262144)
            content.append({'type':'image_url','image_url':{'url':url}})
        req=urllib.request.Request('http://127.0.0.1:22997/v1/chat/completions',data=json.dumps(dict(CONFIG,messages=[msg[0],{'role':'user','content':content}])).encode(),headers={'Content-Type':'application/json'})
        op=urllib.request.build_opener(urllib.request.ProxyHandler({})); record['submitted_model']=True
        with op.open(req,timeout=420) as res:d=json.load(res)
        c=d['choices'][0];record.update(raw=c['message']['content'],finish_reason=c['finish_reason'],usage=d.get('usage'),response_id=d.get('id'))
        if c['finish_reason']!='stop':raise ValueError('unfinished response')
        record['parsed']=parse_json(record['raw']);validate(record['parsed'],stage,row);record['valid']=True
    except urllib.error.HTTPError as e:record['error']=str(e)+' '+e.read(700).decode(errors='replace')
    except Exception as e:record['error']=type(e).__name__+': '+str(e)
    return record
def publish(r,g,b,v):
    pub={'judgment':'withheld','student_memory':None,'selected_plan_id':None,'provenance':{'policy':'guard_four_v1','audit_only':g['judgment']}}
    if not b['valid'] or not v['valid']:pub['reason']='invalid_response';return pub
    a=v['parsed']['audit'];bm=b['parsed']['memory'];ba=b['parsed']['audit']
    if not a['blind_scene_supported'] or PRIV.search(bm['scene']):pub['reason']='blind_scene_unverified';return pub
    if norm(bm['instruction_span']) not in norm(r['active_clause']) and norm(r['active_clause']) not in norm(bm['instruction_span']):
        pub['reason']='draft_clause_not_verified';return pub
    positive=g['allow_instruction_error'] and ba['route_status']=='instruction_error' and a['judgment']=='instruction_error' and a['blind_error_visually_supported'] and len(set(ba['evidence_steps']))>=2
    # Do not carry unrestricted teacher/model progress, corrective directions or reference-only conclusions into a student label.
    progress=g['safe_progress'] if positive else 'I have not yet verified the required progress from these views.'
    planid=a['selected_plan_id']
    if planid not in g['permitted_plans'] or (planid!='verify_active_objective' and not positive):
        planid='verify_active_objective' if 'verify_active_objective' in g['permitted_plans'] else 'check_instruction'
    plan=g['permitted_plans'].get(planid,'Identify the landmark or direction required by this part of the instruction.')
    mem=dict(scene=bm['scene'],progress=progress,instruction_span=bm['instruction_span'],evidence_steps=sorted(set(bm['evidence_steps']+(ba['evidence_steps'] if positive else []))),next_plan=plan)
    pub.update(judgment='instruction_error' if positive else 'insufficient',student_memory=mem,selected_plan_id=planid,reason='jointly_supported_error' if positive else 'no_jointly_supported_error')
    pub['provenance'].update(scene='blind draft screened by verifier',instruction_span='blind draft + verbatim match',progress='program wording after blind + record + verifier agreement' if positive else 'program uncertainty template',next_plan='permitted objective template')
    return pub
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--previous-dir',type=Path,required=True);ap.add_argument('--run-dir',type=Path,required=True);args=ap.parse_args();old=args.previous_dir;new=args.run_dir
    rows=[json.loads(l) for l in (old/'cases.jsonl').read_text().splitlines() if l]
    assert len(rows)==11 and {(r['episode_id'],r['step']) for r in rows}=={(e,t) for e,ts in ALLOWED.items() for t in ts}
    assert new.resolve()!=old.resolve() and not list((new/'results').glob('*.json'))
    bprompt=(BASE/'guard_four_blind.txt').read_text().strip();vprompt=(BASE/'guard_four_verify.txt').read_text().strip()
    grants=grants_for_rows(rows);ann={str(x['episode_id']):x for x in json.loads((DEFAULT_PREP/'annotations.ready.json').read_bytes()) if str(x['episode_id']) in ALLOWED};refs=json.loads(DEFAULT_REF.read_bytes())
    rps={e:json.loads((DEFAULT_PREP/'replays'/(episode_hash(e)+'.json')).read_bytes()) for e in ALLOWED}
    records={(r['episode_id'],r['step']):parse_record(r,rps[r['episode_id']],ann[r['episode_id']],(refs.get(r['episode_id']) or [None])[0]) for r in rows}
    inp=new/'inputs';inp.mkdir(exist_ok=True)
    for n in ('guard_four_blind.txt','guard_four_verify.txt','run_guard_four.py','correction_evidence_gate.py'):shutil.copyfile(BASE/n,inp/n)
    shutil.copyfile(old/'cases.jsonl',new/'cases.jsonl')
    def one(r):
        k=(r['episode_id'],r['step']);e,t=k;g=grants[k]
        b=call(r,'blind',message(r,bprompt)); print(e,t,'blind',b['valid'],b['error'],flush=True)
        dump(new/'blind'/f'{e}_{t}.json',b)
        # Always preserve & inspect first replies. An invalid draft can be audited but will never be exported to the learner.
        x={'draft_from_RGB_only':b['parsed'] or b['raw'],'active_clause_under_review':r['active_clause'],'teacher_only_record':records[k]}
        v=call(r,'verify',message(r,vprompt,x));pub=publish(r,g,b,v)
        out=dict(v,episode_id=e,step=t,blind=b,grant=g,published=pub,response_checks={'blind_valid':b['valid'],'verify_valid':v['valid']})
        dump(new/'results'/f'{e}_{t}.json',out)
        print(e,t,'verify',v['valid'],v['error'],'published',pub['judgment'],flush=True)
        return out
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:out=list(pool.map(one,rows))
    with (new/'student_memories.jsonl').open('x') as f:
        for v in out:
            m=v['published']['student_memory']
            if m is not None:f.write(json.dumps(dict(episode_id=v['episode_id'],step=v['step'],memory=m),ensure_ascii=False)+'\n')
    print('completed',len(out),flush=True)
if __name__=='__main__':main()
