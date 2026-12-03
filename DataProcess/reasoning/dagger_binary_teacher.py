#!/usr/bin/env python3
"""DAgger-only binary teacher. Route diagnostics stay in audit, never in student memory."""
import argparse, collections, concurrent.futures as futures, fcntl, hashlib, json, os, sys, threading, time
from pathlib import Path
from dagger_review_teacher import (atomic, read, schedule, ordinary_messages, ordinary_settings,
    RawVLLMTeacher, export_dataset, ident)
from dagger_binary_policy import (BLIND, REVISION, VERSION, DSETS, student_steps,
    visual_messages, validate, disputes, project, claim_evidence)
from dagger_binary_facts import proven_contradiction
from dagger_prefix_evidence import prefix_evidence, extra_witness_steps
from canonical_v5 import canonical_reason_text, validate_canonical_reason, CANONICAL_VERSION
from generate import request_json
from core import digest, make_segments, parse_json
from teacher import VLLMTeacher
from convert_common import get_episode_id, get_instructions, get_video_id, load_episodes, prep_actions_and_images

HERE=Path(__file__).resolve().parent
FIELDS={'scene','evidence_steps','progress','instruction_span','next_plan'}
FILES=('dagger_binary_teacher.py','dagger_binary_policy.py','dagger_binary_facts.py','dagger_prefix_evidence.py',
       'dagger_review_teacher.py','canonical_v5.py','core.py','teacher.py','generate.py')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def student(m):
    if not isinstance(m,dict) or set(m)!=FIELDS:raise ValueError('student memory must have exactly five canonical fields')
    s=json.dumps(m,ensure_ascii=False)
    if any(x in s for x in ('is_deviated','route_status','offline_evidence','confirmed_consistent','confirmed_error')):
        raise ValueError('audit label in student memory')
    return {k:m[k] for k in ('scene','evidence_steps','progress','instruction_span','next_plan')}

def call(teacher,folder,name,msg,ids,instr):
    """One completion per semantic stage. Transport retries do not repair or overwrite a received answer."""
    f=folder/(name+'.json'); signature=digest(msg)
    if f.exists():
        r=read(f)
        if r['input_hash']!=signature:raise ValueError('cached visual request mismatch')
        return r
    for attempt in range(4):
        try:
            resp=teacher.generate(msg);break
        except (OSError,TimeoutError):
            if attempt==3:raise
            time.sleep(2**attempt)
    r=dict(input_hash=signature,messages=msg,response=resp,parsed=None,valid=False,error=None)
    try:
        if resp.get('finish_reason')!='stop':raise ValueError('incomplete response')
        value=parse_json(resp['text']);validate(value,ids,instr);student(value['memory'])
        r.update(parsed=value,valid=True)
    except (ValueError,TypeError,KeyError,AttributeError) as exc:r['error']=str(exc)
    atomic(f,r);return r

def annotate_binary(teacher,folder,ep,t,instr,images,g,tags,key):
    ids=student_steps(t)
    a=call(teacher,folder,'first',visual_messages(instr,images,t),ids,instr)
    first=a['parsed'];original=g;g=claim_evidence(first,g);why=disputes(first,g);b=None
    expected=bool(first and first['is_deviated'] and g['truth']=='confirmed_consistent')
    if bool(why)!=expected:raise ValueError('revision condition diverged from binary decision table')
    if why:
        b=call(teacher,folder,'revision',visual_messages(instr,images,t,previous=first),ids,instr)
    p=project(first,b['parsed'] if b else None,g,why,instr)
    m=p.get('student');conflict=None
    if m is not None:
        m=student(m);conflict=proven_contradiction(m,g,ep,t)
        if conflict:
            p=dict(p,student=None,disposition='withheld_proven_motion_contradiction',source=None)
            m=None
    node=None
    if m is not None:
        # Observation is an ordinary update window, not a claim of entering a room.
        # Only a corroborated, retained error uses correction-specific sampling.
        kind=('correction_part1' if first['is_deviated'] and g['truth']=='confirmed_error'
              else 'newroom' if 'newroom' in tags else 'observation')
        node=dict(step=t,type=kind,reasoning=m,history_steps=ids,correction_steps=[],review_status='pending')
    decision=('invalid' if first is None else ('deviated' if first['is_deviated'] else 'not_deviated'))+'__'+g['truth']
    atomic(folder/'audit.json',dict(key=key,step=t,history_steps=ids,image_paths=[images[i] for i in ids],
          node_sources=tags,offline_evidence=original,adjudication_reason=g.get("reason"),decision=decision,revision_reasons=why,first_valid=a['valid'],
          revision_valid=b['valid'] if b else None,physical_contradiction=conflict,projection=p,
          emitted_window=node['type'] if node else None))
    return node,decision,p['disposition'],b is not None

def run(args):
    out=args.output_dir.resolve();prep=args.prep_dir.resolve()
    if prep.name!=args.dataset or args.dataset not in DSETS:raise ValueError('DAgger datasets only')
    ann=prep/'annotations.ready.json';evfile=prep/'events.json';events=read(evfile)
    tasks=[];seen=set()
    for ep in load_episodes(ann):
        e=get_episode_id(ep)
        if e not in events or not get_instructions(ep):raise ValueError('missing episode metadata')
        for ix,instr in enumerate(get_instructions(ep)):
            key=json.dumps([args.dataset,e,ix],separators=(',',':'))
            if key in seen:raise ValueError('duplicate pair')
            seen.add(key);tasks.append((ep,e,ix,instr,key))
    # Ordering only. No labels, exclusions or judgments are keyed to episode ID.
    front={e:i for i,e in enumerate(args.first_episodes.split(',')) if e}
    tasks.sort(key=lambda x:front.get(x[1],len(front)))
    meta=dict(version=VERSION,dataset=args.dataset,node_scope=args.node_scope,annotations=ident(ann),events=ident(evfile),
        image_root=str(args.image_root.resolve()),model=args.served_model,seed=args.generation_seed,
        max_pixels=args.max_pixels,max_tokens=args.max_new_tokens,code={f:sha(HERE/f) for f in FILES},
        ordinary='unchanged v5.5 request and previous ordinary-room chain',
        review='one feedback rewrite only on a positive visual diagnosis contradicted by a verified on-course prefix or local movement',
        export='five canonical fields; observation windows are non-room memory updates, not route verdicts')
    if (out/'manifest.json').exists() and read(out/'manifest.json')!=meta:raise ValueError('resume manifest mismatch')
    atomic(out/'manifest.json',meta);atomic(out/'prompts.json',dict(first=BLIND,feedback=REVISION))
    atomic(out/'selection.json',dict(dataset=args.dataset,pairs=len(tasks),keys=[x[-1] for x in tasks],node_scope=args.node_scope))
    imported=set(read(out/'imported_v55_keys.json')) if (out/'imported_v55_keys.json').exists() else set()
    lock=threading.Lock();halt=threading.Event();local=threading.local();last=0
    total=collections.Counter(total_episodes=len(tasks),completed_episodes=0,completed_nodes=0,student_nodes=0,
        ordinary_nodes=0,ordinary_reused=0,blind_calls=0,revision_calls=0,failed_ordinary_nodes=0,withheld_binary=0)
    sums={k:collections.Counter() for k in ('node_sources','dispositions','decision_table','windows')}
    def add(cnt,groups=None,state='running',force=False):
        nonlocal last
        with lock:
            total.update(cnt)
            for k,v in (groups or {}).items():sums[k].update(v)
            now=time.monotonic()
            if force or now-last>=3:
                last=now;atomic(out/'status.json',dict(status=state,updated_epoch=time.time(),counts=dict(total),**sums))
    add({},force=True)
    def episode(task):
        ep,e,ix,instr,key=task;h=digest(key);target=out/'episodes'/(h+'.json');rel=Path('audit')/h[:2]/h
        if halt.is_set():return
        if target.exists():
            q=read(target);stats=read(out/rel/'episode_stats.json')
            if q['key']!=key:raise ValueError('cache identity mismatch')
            add(stats['counts'],{k:stats[k] for k in sums});return
        prepared=prep_actions_and_images(ep,args.image_root)
        if prepared is None:raise ValueError('image/action mismatch '+key)
        actions,all_images=prepared;images=[str(Path(f).resolve()) for f in all_images[:len(actions)]]
        sched=schedule(ep,events[e],len(images),extra_witness_steps(prep,ep,instr),args.node_scope)
        if not hasattr(local,'teacher'):
            local.teacher=RawVLLMTeacher(args);ns,local.cfg=ordinary_settings(args);local.canonical=VLLMTeacher(ns)
        nodes=[];failed=[];prev=None;prev_t=None;by_step={n['step']:n for n in events[e]}
        cnt=collections.Counter();groups={k:collections.Counter() for k in sums}
        for t,tags in sched.items():
            if halt.is_set():return
            folder=out/rel/str(t);node=None;decision=None;delta=collections.Counter(completed_nodes=1)
            if tags==['newroom']:
                meta_node=by_step[t];msg,ids=ordinary_messages(instr,meta_node,actions,images,prev,prev_t)
                remaining=actions.index('stop',t)-t if 'stop' in actions[t:] else None
                def validate_old(value):
                    validate_canonical_reason(value,ids,instr,remaining,prev);student(value)
                rid=None;delta['ordinary_nodes']=1;disp='ordinary_v55'
                try:
                    m,rid=request_json(local.canonical,msg,validate_old,local.cfg,out/'v55',3)
                except (ValueError,TypeError,KeyError) as exc:
                    if 'vLLM HTTP' in str(exc):raise
                    failed.append(dict(step=t,error=str(exc)));disp='ordinary_v55_failed';delta['failed_ordinary_nodes']=1
                else:
                    node=dict(**meta_node,reasoning=student(m),history_steps=ids,correction_steps=[],request_id=rid,
                              previous_reasoning=prev,previous_reasoning_step=prev_t,review_status='pending')
                    prev=canonical_reason_text(m);prev_t=t
                    delta['ordinary_reused']=int(rid in imported)
                atomic(folder/'audit.json',dict(key=key,step=t,history_steps=ids,node_sources=tags,
                    mode=CANONICAL_VERSION,request_id=rid,reused_previous_run=(rid in imported),disposition=disp))
            else:
                g=prefix_evidence(prep,ep,t,instr)
                node,decision,disp,reviewed=annotate_binary(local.teacher,folder,ep,t,instr,images,g,tags,key)
                delta.update(blind_calls=1,revision_calls=int(reviewed),withheld_binary=int(node is None))
                if node is None:failed.append(dict(step=t,error=disp))
            if node is not None:nodes.append(node);delta['student_nodes']=1
            increment=dict(node_sources=tags,dispositions=[disp],decision_table=[decision] if decision else [],windows=[node['type']] if node else [])
            cnt.update(delta)
            for k,v in increment.items():groups[k].update(v)
            add(delta,increment)
        done=dict(completed_episodes=1,zero_node_episodes=int(not sched));cnt.update(done)
        atomic(out/rel/'episode_stats.json',dict(counts=cnt,**groups))
        q=dict(schema_version=VERSION,key=key,dataset=args.dataset,episode_id=e,instruction_index=ix,instruction=instr,
            video=get_video_id(ep),images=images,generation_status='partial' if failed else 'complete',review_status='pending',
            nodes=nodes,segments=make_segments(nodes,len(images),reason_fn=canonical_reason_text),
            teacher_has_future_context=False,failed_nodes=failed,audit_dir=str(rel))
        atomic(target,q);add(done)
        print('OK',key,'nodes',len(sched),'kept',len(nodes),'rewrites',cnt['revision_calls'],flush=True)
    with futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs=[pool.submit(episode,x) for x in tasks]
        try:
            for f in futures.as_completed(jobs):f.result()
        except BaseException:
            halt.set()
            for f in jobs:f.cancel()
            add({},state='interrupted',force=True);raise
    export_dataset(out)
    add({},state='complete_with_exclusions' if total['failed_ordinary_nodes'] or total['withheld_binary'] else 'complete',force=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',required=True,choices=sorted(DSETS))
    for k in ('prep-dir','image-root','output-dir'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--node-scope',choices=('key-events','all-decisions'),default='key-events')
    p.add_argument('--first-episodes',default='')
    p.add_argument('--base-url',default='http://127.0.0.1:22997/v1');p.add_argument('--served-model',default='qwen35-27b')
    for k,v in [('workers',3),('max-pixels',262144),('max-new-tokens',900),('generation-seed',6010),('timeout',420)]:
        p.add_argument('--'+k,type=int,default=v)
    args=p.parse_args()
    if args.workers<1 or args.max_new_tokens<1:p.error('positive worker and token budgets required')
    args.output_dir.mkdir(parents=True,exist_ok=True)
    with (args.output_dir/'.lock').open('a+') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);run(args)
if __name__=='__main__':main()
