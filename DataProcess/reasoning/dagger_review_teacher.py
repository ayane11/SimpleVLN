#!/usr/bin/env python3
"""Resumable full DAgger annotation. Never imports, modifies or starts the ordinary v5.5 generator."""
import copy, urllib.request, urllib.error
import argparse, collections, concurrent.futures as cf, fcntl, hashlib, json, os, re, sys, threading, time
from pathlib import Path
from dagger_review_policy import BLIND,REVISION,VERSION,DSETS,student_steps,visual_messages,validate,disputes,project,canonical_reason_text
from core import digest, make_segments, parse_json, SYSTEM, memory_steps, image_turn
from canonical_v5 import CANONICAL_VERSION,canonical_node_prompt,validate_canonical_reason
from generate import request_json
from teacher import VLLMTeacher, encoded_image
from convert_common import get_episode_id,get_instructions,get_video_id,load_episodes,prep_actions_and_images,write_samples
HERE=Path(__file__).resolve().parent
def atomic(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name('.'+p.name+f'.{os.getpid()}.{threading.get_ident()}.tmp')
    with tmp.open('w',encoding='utf8') as f:json.dump(obj,f,ensure_ascii=False,separators=(',',':'));f.write('\n')
    os.replace(tmp,p)
def read(p):return json.loads(p.read_bytes())
def stop_attempt(group):
    out=group.get('model_output','')
    if not isinstance(out,str):out=''
    ans=out.rsplit('</think>',1)[-1].lower().strip(' \n\t*."')
    return bool(re.match(r'^(?:action\s*:\s*)?(?:stop|wait)\b',ans)) or (group.get('planned_actions') or [None])[0] in (0,'stop','STOP')
def schedule(ep,events,nframes,witness,scope):
    groups=collections.defaultdict(set)
    def add(t,why):
        if type(t) is int and 0<=t<nframes:groups[t].add(why)
    acts=ep['executed_actions'];sources=ep.get('executed_action_sources') or []
    for e in events:add(e['step'],e['type'])
    for g in ep.get('model_call_groups') or []:
        t=g.get('call_step_id')
        if type(t) is not int or not 0<=t<nframes:continue
        if scope=='all-decisions':add(t,'policy_call')
        if stop_attempt(g) and acts[t] not in (0,'stop','STOP'):add(t,'unexecuted_stop_proposal')
    for t,s in enumerate(sources[:nframes]):
        if str(s).lower()=='expert' and t>0 and str(sources[t-1]).lower()=='model':add(t,'recorded_intervention_start')
    for t in witness:add(t,'prefix_motion_certificate')
    return dict(sorted((t,sorted(v)) for t,v in groups.items()))
def ordinary_messages(instruction,node,actions,images,previous=None,previous_step=None):
    ids=memory_steps(node['step'],8,previous_step)
    prompt=canonical_node_prompt(instruction,node,actions,ids,previous,previous_step)
    return [{'role':'system','content':SYSTEM},image_turn(prompt,images,ids,'causal history/current')],ids
def ordinary_settings(args):
    ns=argparse.Namespace(base_url=args.base_url,served_model=args.served_model,max_pixels=262144,max_new_tokens=512,timeout=args.timeout)
    cfg=dict(model=ns.served_model,base_url=ns.base_url,backend='vllm',canonical_v5=True,schema_version=CANONICAL_VERSION,max_pixels=262144,max_new_tokens=512,history_frames=8,thinking=False,decoding='greedy')
    return ns,cfg
def ident(p):
    st=p.stat();return [str(p.resolve()),st.st_size,st.st_mtime_ns]
class RawVLLMTeacher(VLLMTeacher):
    """Keep the exact first completion, including truncated/malformed replies."""
    def generate(self,messages):
        start=time.monotonic();wire=copy.deepcopy(messages)
        for m in wire:
            if not isinstance(m['content'],list):continue
            for item in m['content']:
                if item.get('type')=='image':
                    p=Path(item.pop('image'));st=p.stat()
                    item.update(type='image_url',image_url={'url':encoded_image(str(p),st.st_mtime_ns,st.st_size,self.args.max_pixels)})
        req=urllib.request.Request(self.args.base_url.rstrip('/')+'/chat/completions',data=json.dumps(dict(model=self.args.served_model,messages=wire,temperature=0,seed=self.args.generation_seed,max_tokens=self.args.max_new_tokens,chat_template_kwargs={'enable_thinking':False})).encode(),headers={'Content-Type':'application/json'})
        with self.opener.open(req,timeout=self.args.timeout) as response:ans=json.load(response)
        choice=ans['choices'][0]
        return dict(text=choice['message'].get('content'),finish_reason=choice['finish_reason'],response_id=ans.get('id'),usage=ans.get('usage'),seconds=time.monotonic()-start)
def request(teacher,rdir,phase,msg,ids,instr):
    f=rdir/(phase+'.json')
    if f.exists():return read(f)
    for i in range(4):
        try:
            resp=teacher.generate(msg); break
        except ValueError as e:
            if str(e).startswith('Incomplete generation:'):
                # Preserve invalid/truncated physical response in the audit when this client exposes it.
                resp={'text':None,'error':str(e)};break
            if i==3:raise
            time.sleep(2**i)
        except (OSError,TimeoutError):
            if i==3:raise
            time.sleep(2**i)
    rec={'response':resp,'parsed':None,'valid':False,'error':None}
    try:
        if resp.get('finish_reason','stop')!='stop':raise ValueError('incomplete generation: '+str(resp.get('finish_reason')))
        v=parse_json(resp['text'] or '');validate(v,ids,instr);rec.update(parsed=v,valid=True)
    except (ValueError,TypeError,KeyError) as e:rec['error']=str(e)
    atomic(f,rec);return rec
def export_dataset(out):
    cot={};aware={}
    for f in sorted((out/'episodes').glob('*.json')):
        d=read(f);cot[d['key']]={k:d[k] for k in ('dataset','episode_id','instruction_index','instruction','segments','review_status')}
        if d['episode_id'] in aware:raise ValueError('native cot_new cannot represent duplicate instructions per trajectory')
        aware[d['episode_id']]={'segments':d['segments']}
    atomic(out/'cot_index.json',cot);atomic(out/'cot_new.json',aware)
def run(args):
    from dagger_prefix_evidence import prefix_evidence,extra_witness_steps
    out=args.output_dir.resolve();prep=args.prep_dir.resolve()
    if prep.name!=args.dataset or args.dataset not in DSETS:raise ValueError('DAgger preparation only')
    ann=prep/'annotations.ready.json';evfile=prep/'events.json'
    events=read(evfile);eps=load_episodes(ann)
    tasks=[];seen=set()
    for ep in eps:
        e=get_episode_id(ep)
        if e not in events or not get_instructions(ep):raise ValueError('missing annotation or events')
        for ix,instr in enumerate(get_instructions(ep)):
            key=json.dumps([args.dataset,e,ix],separators=(',',':'))
            if key in seen:raise ValueError('duplicate key')
            seen.add(key);tasks.append((ep,e,ix,instr,key))
    meta=dict(schema_version=VERSION,dataset=args.dataset,node_scope=args.node_scope,source_files={k:ident(p) for k,p in [('annotations',ann),('events',evfile)]},image_root=str(args.image_root.resolve()),model=args.served_model,seed=args.generation_seed,max_pixels=args.max_pixels,max_tokens=args.max_new_tokens,temperature=0,history='student uniform up to eight historical RGB + current. One duplicated initial frame matches converter.',ordinary_v55='separate unmodified entry point',empty_episodes='no fabricated node for trajectories without room changes or correction candidates',ordinary_room='exact canonical v5.5, original memory chain of preceding accepted ordinary rooms only, 512 tokens, temperature 0, no explicit seed or top_p, 3 retries',candidate_export='non-room unconfirmed observations stored separately without a correction or room-change tag',review='independent fresh instruction + same images only',code={f:hashlib.sha256((HERE/f).read_bytes()).hexdigest() for f in ('dagger_review_teacher.py','dagger_review_policy.py','dagger_prefix_evidence.py','teacher.py','core.py','canonical_v5.py','generate.py')})
    manifest=out/'manifest.json'
    if manifest.exists() and read(manifest)!=meta:raise ValueError('resume manifest mismatch; use a separate generation directory')
    atomic(manifest,meta);atomic(out/'prompts.json',{'blind':BLIND,'revision':REVISION});atomic(out/'selection.json',{'dataset':args.dataset,'pairs':len(tasks),'keys':[x[-1] for x in tasks],'node_scope':args.node_scope})
    status=collections.Counter();sources=collections.Counter();dispositions=collections.Counter();last=0
    status.update(total_episodes=len(tasks),completed_episodes=0,completed_nodes=0,blind_calls=0,revision_calls=0,student_nodes=0)
    lock=threading.Lock();local=threading.local();halt=threading.Event()
    def publish(final=None,force=False):
        nonlocal last
        with lock:
            now=time.monotonic()
            if not force and now-last<4:return
            last=now;atomic(out/'status.json',dict(status=final or 'running',counts=dict(status),node_sources=dict(sources),dispositions=dict(dispositions),updated_epoch=time.time(),node_scope=args.node_scope))
    publish(force=True)
    def episode(task):
        ep,e,ix,instr,key=task;h=digest(key);target=out/'episodes'/f'{h}.json';auditrel=Path('audit')/h[:2]/h
        if halt.is_set():return
        if target.exists():
            q=read(target);counts=q['counts']
            with lock:
                status['completed_episodes']+=1;status['completed_nodes']+=counts['nodes'];status['student_nodes']+=counts['student'];status['blind_calls']+=counts['blind'];status['revision_calls']+=counts['revision'];sources.update(q['node_sources']);dispositions.update(q['dispositions']);status['ordinary_nodes']+=counts.get('ordinary',0);status['observation_candidates']+=counts.get('observations',0);status['failed_ordinary_nodes']+=counts.get('ordinary_failed',0);status['zero_node_episodes']+=not counts['nodes']
            publish();return
        prepared=prep_actions_and_images(ep,args.image_root)
        if prepared is None:raise ValueError(f'{key}: image/action mismatch')
        actions,all_images=prepared;images=[str(Path(p).resolve()) for p in all_images[:len(actions)]]
        sched=schedule(ep,events[e],len(images),extra_witness_steps(prep,ep,instr),args.node_scope)
        if not hasattr(local,'teacher'):
            local.teacher=RawVLLMTeacher(args);ns,local.can_cfg=ordinary_settings(args);local.canonical=VLLMTeacher(ns)
        counts=collections.Counter(nodes=len(sched),student=0,blind=0,revision=0,ordinary=0,ordinary_failed=0,observations=0);ec=collections.Counter();dc=collections.Counter();nodes=[];observations=[];failed=[];prev=None;prev_t=None
        by_step={n['step']:n for n in events[e]}
        for t,tags in sched.items():
            if halt.is_set():return
            ec.update(tags);rel=auditrel/str(t);rdir=out/rel;ids=student_steps(t)
            if tags==['newroom']:
                node=by_step[t];msg,ids=ordinary_messages(instr,node,actions,images,prev,prev_t)
                remaining=actions.index('stop',t)-t if 'stop' in actions[t:] else None
                validator=lambda value:validate_canonical_reason(value,ids,instr,remaining,prev)
                try:
                    mem,rid=request_json(local.canonical,msg,validator,local.can_cfg,out/'v55',3)
                except (ValueError,TypeError,KeyError) as exc:
                    if 'vLLM HTTP' in str(exc):raise
                    failed.append(dict(step=t,error=str(exc)));mem=None;rid=None
                disposition='ordinary_v55' if mem else 'ordinary_v55_failed';dc[disposition]+=1
                atomic(rdir/'audit.json',dict(key=key,step=t,history_steps=ids,node_sources=tags,mode=CANONICAL_VERSION,request_id=rid,previous_ordinary_step=prev_t,disposition=disposition))
                if mem is not None:
                    nodes.append(dict(**node,reasoning=mem,history_steps=ids,correction_steps=[],request_id=rid,previous_reasoning=prev,previous_reasoning_step=prev_t,review_status='pending'))
                    prev=canonical_reason_text(mem);prev_t=t
                counts['student']+=mem is not None;counts['ordinary']+=1;counts['ordinary_failed']+=mem is None
                with lock:
                    status['completed_nodes']+=1;status['ordinary_nodes']+=1;status['student_nodes']+=mem is not None;status['failed_ordinary_nodes']+=mem is None;sources.update(tags);dispositions[disposition]+=1
                publish();continue
            g=prefix_evidence(prep,ep,t,instr)
            a=request(local.teacher,rdir,'first',visual_messages(instr,images,t),ids,instr);v=a['parsed'];why=disputes(v,g);b=None
            if why:b=request(local.teacher,rdir,'revision',visual_messages(instr,images,t,True),ids,instr)
            p=project(v,b['parsed'] if b else None,g,why,instr)
            atomic(rdir/'audit.json',dict(key=key,step=t,history_steps=ids,image_paths=[images[i] for i in ids],node_sources=tags,offline_evidence=g,disputes=why,first_valid=a['valid'],revision_valid=b['valid'] if b else None,projection=p))
            dc[p['disposition']]+=1
            typ=('correction_part1' if p['disposition']=='visible_error_candidate' else 'newroom' if 'newroom' in tags else None)
            training=bool(typ and p['student'] is not None);obs=bool(not typ and p['student'] is not None)
            if training:
                nodes.append(dict(step=t,type=typ,reasoning=p['student'],history_steps=ids,correction_steps=[],review_status='pending'))
            elif obs:
                observations.append(dict(step=t,memory=p['student'],history_steps=ids))
            counts['blind']+=1;counts['revision']+=bool(b);counts['student']+=training;counts['observations']+=obs
            with lock:
                status['completed_nodes']+=1;status['blind_calls']+=1;status['revision_calls']+=bool(b);status['student_nodes']+=training;status['observation_candidates']+=obs;sources.update(tags);dispositions[p['disposition']]+=1
            publish()
        if observations:atomic(out/'observation_candidates'/f'{h}.json',dict(key=key,observations=observations))
        q=dict(failed_nodes=failed,schema_version=VERSION,key=key,dataset=args.dataset,episode_id=e,instruction_index=ix,instruction=instr,video=get_video_id(ep),images=images,generation_status='partial' if failed else 'complete',review_status='pending',nodes=nodes,segments=make_segments(nodes,len(images),reason_fn=canonical_reason_text),teacher_has_future_context=False,audit_dir=str(auditrel),counts=dict(counts),node_sources=dict(ec),dispositions=dict(dc))
        atomic(target,q)
        with lock:status['completed_episodes']+=1;status['zero_node_episodes']+=not len(sched)
        publish();print(f'OK {key} nodes={len(sched)} published={len(nodes)} revisions={counts["revision"]}',flush=True)
    with cf.ThreadPoolExecutor(max_workers=args.workers) as pool:
        try:
            jobs=[pool.submit(episode,x) for x in tasks]
            for f in cf.as_completed(jobs):f.result()
        except BaseException as exc:
            halt.set()
            for f in jobs:f.cancel()
            publish('interrupted',True);raise
    export_dataset(out);publish('complete_with_failed_ordinary_nodes' if status['failed_ordinary_nodes'] else 'complete',True)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dataset',required=True,choices=sorted(DSETS));p.add_argument('--prep-dir',required=True,type=Path);p.add_argument('--image-root',required=True,type=Path);p.add_argument('--output-dir',required=True,type=Path);p.add_argument('--node-scope',choices=['key-events','all-decisions'],default='key-events')
    p.add_argument('--base-url',default='http://127.0.0.1:22997/v1');p.add_argument('--served-model',default='qwen35-27b');p.add_argument('--workers',type=int,default=3);p.add_argument('--max-pixels',type=int,default=262144);p.add_argument('--max-new-tokens',type=int,default=900);p.add_argument('--generation-seed',type=int,default=6010);p.add_argument('--timeout',type=int,default=420)
    args=p.parse_args()
    if args.workers<1 or args.max_new_tokens<1:p.error('positive worker and token budgets required')
    args.output_dir.mkdir(parents=True,exist_ok=True)
    with (args.output_dir/'.lock').open('a+') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);run(args)
if __name__=='__main__':main()
