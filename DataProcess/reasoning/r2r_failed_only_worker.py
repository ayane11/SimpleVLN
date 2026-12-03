"""Repair a single already-failed ordinary R2R node. The caller selects/merges episodes.

No process/service management, global response-cache mutation, or training-data writes.
Every model input and raw response is saved under outdir/cases/. A currently
accepted step is returned immediately and never sent to the model.
"""
from __future__ import annotations
import collections,copy,datetime,fcntl,hashlib,json,os,re,threading,time
from pathlib import Path
from types import SimpleNamespace
from urllib.request import Request
import generate as g
from teacher import VLLMTeacher

FIELDS=('scene','progress','next_plan')
KEYS=('scene','evidence_steps','progress','instruction_span','next_plan')
REPEAT='All three fields repeat the previous memory; re-evaluate the current view'
PROTOCOL='failed_only_v1'
read=lambda p:json.loads(Path(p).read_bytes())
now=lambda:datetime.datetime.now(datetime.timezone.utc).isoformat()
def atomic(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 tmp=p.with_name(p.name+f'.tmp-{os.getpid()}-{threading.get_ident()}')
 tmp.write_text(json.dumps(v,ensure_ascii=False,separators=(',',':')));os.replace(tmp,p)
def context(ep,step):
 if ep['dataset']!='r2r' or not ep['teacher'].get('canonical_v5'):raise ValueError('Expected an ordinary canonical R2R episode')
 step=int(step);node=next(n for n in ep['supplied_nodes'] if n['step']==step)
 prev=max((n for n in ep['nodes'] if n['step']<step),key=lambda n:n['step'],default=None)
 ps=prev['step'] if prev else None;memory=g.canonical_reason_text(prev['reasoning']) if prev else None
 hist=g.memory_steps(step,ep['teacher']['history_frames'],ps)
 prompt=g.canonical_node_prompt(ep['instruction'],node,ep['actions'],hist,memory,ps)
 messages=[dict(role='system',content=g.SYSTEM),g.image_turn(prompt,ep['images'],hist,'causal history/current')]
 images=[g.file_identity(x['image']) for m in messages if isinstance(m['content'],list) for x in m['content'] if x['type']=='image']
 return dict(messages=messages,images=images,previous=memory,previous_step=ps,history_steps=hist,
             digest=g.digest(dict(messages=messages,images=images)),remaining=next((i for i,a in enumerate(ep['actions'][step:]) if a=='stop'),None))
def without_memory(ctx):
 m=copy.deepcopy(ctx['messages']);s=m[1]['content'][0]['text'];ls=s.splitlines(keepends=True)
 rm=[x for x in ls if x.startswith('Previous navigation memory (')]
 assert len(rm)==1 and rm[0].rstrip().endswith(': '+json.dumps(ctx['previous']))
 m[1]['content'][0]['text']=''.join(x for x in ls if x not in rm)
 assert m[1]['content'][1:]==ctx['messages'][1]['content'][1:] and m[0]==ctx['messages'][0]
 return m
def validate_memory(value,ep,ctx,blind=False):
 return g.validate_canonical_reason(value,ctx['history_steps'],ep['instruction'],ctx['remaining'],None if blind else ctx['previous'])
def projected(raw,messages):
 """Try to recover a full record even when the most recent length patch was overlong."""
 patch=g.parse_json(raw)
 mode=g._length_mode(messages)
 if not mode:return patch
 anchor=g.parse_json(messages[-2]['content'])
 ks=set(FIELDS if mode=='total' else [mode])
 if set(patch)==ks and all(isinstance(patch[k],str) for k in ks):return {**anchor,**patch}
 return anchor
def archive(row,source,sc):
 cfg=source['teacher']
 key=g.digest(dict(messages=sc['messages'],images=sc['images'],settings=cfg))
 path=Path(row['error_file']) if row.get('error_file') else Path(row['source_dir'])/'errors'/(key+'.json')
 rec=read(path)
 if rec['messages'][:2]!=sc['messages'] or rec['settings']!=cfg or path.stem!=key:raise ValueError('Archived request/context mismatch')
 last=rec['attempts'][-1];err=last['error'].split(': ',1)[-1];raw=(last.get('response') or {}).get('text')
 return dict(source_path=str(path),key=key,err=err,raw=raw,input=rec['messages'])
def is_repeat(err):return str(err)==REPEAT or 'all three fields repeat the previous memory' in str(err).lower()
def _pack(v):return json.dumps(v,separators=(',',':'),ensure_ascii=False)
def fresh_feedback(base,anchor,error,ctx,step,blind):
 raw=anchor if isinstance(anchor,str) else _pack(anchor)
 fb=g.canonical_retry_messages(base,raw,error,previous_step=ctx['previous_step'] if not blind else None,current_step=step)
 if fb:return fb
 return base+[dict(role='assistant',content=raw),dict(role='user',content=f'The previous attempt failed validation: {error}. Correct that problem and return the complete required JSON. Keep the instruction span literal and cite only supplied frames.')]
class _Structured:
 def __init__(self,opener,regex):self.opener=opener;self.regex=regex
 def open(self,req,*a,**kw):
  body=json.loads(req.data);body['structured_outputs']={'regex':self.regex}
  return self.opener.open(Request(req.full_url,data=json.dumps(body).encode(),headers={'Content-Type':'application/json'}),*a,**kw)
def wordregex(k,lo,hi):
 w=r"[A-Za-z0-9]+(?:['’/-][A-Za-z0-9]+)*(?:,)?"
 return r'\{"'+k+r'":"'+w+'(?: '+w+'){'+str(lo-1)+','+str(hi-1)+r'}\."\}'
class TransportFailure(RuntimeError):pass
def repair_case(row,episode,outdir,endpoint='http://127.0.0.1:22993/v1'):
 step=int(row['step']);ek=episode['key'];assert ek==row['key']
 ctx=context(episode,step);kid=str(row.get('id') or f"{episode['episode_id']}_{episode.get('instruction_index',0)}_{step}")
 if not re.fullmatch(r'[\w:@.-]+',kid):raise ValueError('Invalid case id')
 dest=Path(outdir)/'cases'/(kid+'-'+ctx['digest'][:16]+('-visual' if row.get('prior_blind_review_hold') else ''));dest.mkdir(parents=True,exist_ok=True)
 frozen=next((n for n in episode['nodes'] if n['step']==step),None)
 if frozen is not None:
  return dict(id=kid,key=ek,step=step,status='accepted',after=frozen['reasoning'],reasoning=frozen['reasoning'],context_digest=ctx['digest'],request_id=frozen.get('request_id'),new_calls=0,reused=True,method='already_accepted',skipped=True)
 with (dest/'case.lock').open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  result=dest/'result.json'
  if result.exists():
   z=read(result)
   if z['status'] in ('accepted','rejected'):
    if z['status']=='accepted':validate_memory(copy.deepcopy(z['after']),episode,ctx)
    return dict(z,reused=True,new_calls=0,skipped=True)
  return _repair(row,episode,ctx,dest,endpoint,kid)
def _repair(row,ep,ctx,dest,endpoint,kid):
 step=int(row['step']);legacy=row.get('source_episode',ep)
 if isinstance(legacy,(str,Path)):legacy=read(legacy)
 assert legacy['key']==ep['key']
 if any(n['step']==step for n in legacy.get('excluded_nodes',[])):raise ValueError('Cannot repair an excluded node')
 marked=next((n for n in legacy.get('failed_nodes',[]) if n['step']==step),None)
 if not marked and not row.get('verified_failed'):raise ValueError('Refusing model inference without a failed-node record')
 source_error=str(row.get('error') or row.get('source_error') or (marked or {}).get('error',''))
 sc=context(legacy,step);same=sc['digest']==ctx['digest'];original=ctx['messages']
 no_previous=without_memory(ctx)
 held=bool(row.get('prior_blind_review_hold'))
 if held:
  no_previous[1]['content'][0]['text']+='\nUse the current image for scene features and earlier images for comparison. For progress and next_plan, ground doorway crossings, stair level, arrival and direction in the visible landmark relationships. If the exact position is not observable, describe the last supported position relative to a landmark.'
 cfg={**ep['teacher'],'base_url':endpoint};teacher=VLLMTeacher(SimpleNamespace(**{**cfg,'timeout':250}))
 boot=now();ledger=[];notes=[];calls=0;replays=0;answer=None;err=None;last_mode=None
 arc=None;raw=None;seed=None;unusable_source=None
 if 'source_dir' in row or row.get('error_file'):
  arc=archive(row,legacy,sc);raw=arc['raw']
 elif 'seed' in row:
  if row.get('seed_context_digest')!=sc['digest']:raise ValueError('Explicit seed requires its original context digest')
  raw=_pack(row['seed']);arc=dict(source_path=row.get('seed_source'),key=None,raw=raw,input=sc['messages'],err=source_error)
 if same and raw:
  try:seed=projected(raw,arc['input'])
  except (TypeError,KeyError,ValueError):pass
  try:
   p=g.parse_targeted_retry(raw,arc['input'])
   validate_memory(p,ep,ctx);answer=p
  except Exception as e:err=e
 else:
  unusable_source='previous accepted memory or frames differ' if not same else 'archive has no model answer'
 if held:answer=None
 blind=held or is_repeat(err or source_error)
 method='blind_visual_recheck' if held else 'blind_repeat' if blind else 'targeted_length' if (seed and err and g.canonical_retry_messages(original,_pack(seed),err,previous_step=ctx['previous_step'],current_step=step)) else 'generic_repair'
 base=no_previous if blind else original
 atomic(dest/'source.json',dict(protocol=PROTOCOL,key=ep['key'],step=step,source_error=source_error,archive_error=(arc or {}).get('err'),source_path=(arc or {}).get('source_path'),source_request_id=(arc or {}).get('key'),target_context_digest=ctx['digest'],source_context_digest=sc['digest'],source_matches=same,seed_unused_reason=unusable_source,
 previous_step=ctx['previous_step'],history_steps=ctx['history_steps'],images=ctx['images'],target_messages=original,endpoint=endpoint,model=cfg['model']))
 def write_result(status,why=None):
  after=answer if status=='accepted' else None
  key=g.digest(dict(protocol=PROTOCOL,context=ctx['digest'],prior_source=(arc or {}).get('key'),output=after)) if after else None
  z=dict(id=kid,key=ep['key'],episode_id=ep['episode_id'],step=step,status=status,after=after,reasoning=after,request_id=key,context_digest=ctx['digest'],source_context_digest=sc['digest'],context_matched=same,
   protocol=PROTOCOL,method=method,prior_blind_review_hold=held,new_calls=calls,cache_replays=replays,reused=(calls==0),skipped=False,error=str(why) if why else None,source_path=(arc or {}).get('source_path'),history_steps=ctx['history_steps'],previous_step=ctx['previous_step'],
   quality_review='required' if status=='accepted' and method!='archived_reply_revalidated' else 'not_assessed',notes=notes,case_dir=str(dest),started=boot,finished=now())
  if after:
   validate_memory(copy.deepcopy(after),ep,ctx)
   atomic(dest/'requests'/(key+'.json'),dict(request_id=key,context_digest=ctx['digest'],parsed=after,method=method,source_archive=(arc or {}).get('source_path'),calls=ledger,previous_step=ctx['previous_step'],history_steps=ctx['history_steps']))
  atomic(dest/'result.json',z);return z
 if answer is not None:
  method='archived_reply_revalidated';return write_result('accepted')
 def live(m,kind,pattern=None):
  nonlocal calls,replays
  if m[:2]!=base:raise ValueError('Repair prompt did not retain the intended causal input')
  if blind:
   for t in m:
    text=str(t['content'])
    if 'Previous navigation memory (' in text or REPEAT in text:raise ValueError('Blind prompt has old memory feedback')
  sig=g.digest(dict(messages=m,images=ctx['images'],profile=cfg,regex=pattern));target=dest/'responses'/(sig+'.json')
  if target.exists():
   log=read(target);assert log['input']==m and log['regex']==pattern;replays+=1;ledger.append(dict(source='exact_replay',path=str(target),phase=kind))
   return log['response']
  i=len(ledger);log=dict(phase=kind,input=m,identity=sig,regex=pattern,at=now());orig=getattr(teacher,'opener',None)
  try:
   if pattern:teacher.opener=_Structured(orig,pattern)
   for n in range(3):
    try:
     calls+=1;response=teacher.generate(m);break
    except Exception as e:
     log.setdefault('errors',[]).append(str(e));atomic(dest/'transport'/(sig+'.json'),log)
     if n==2:raise TransportFailure(str(e)) from e
     time.sleep(2**n)
  finally:
   if pattern:teacher.opener=orig
  assert not response.get('reused_from');log['response']=response;atomic(target,log);ledger.append(dict(source='live',path=str(target),phase=kind));atomic(dest/'calls.json',ledger)
  return response
 if blind or not same or not raw:m=base
 else:m=fresh_feedback(base,seed if seed is not None else raw,err or ValueError(source_error),ctx,step,blind)
 last_anchor=seed;mode=g._length_mode(m);last_mode=mode
 try:
  # Up to three format corrections per phase; if a repair itself repeats all
  # three fields, switch ONCE to a fresh blind conversation.
  switched=blind;turns=0;seen=set()
  while turns<4:
   turns+=1;id_=g.digest(m)
   if id_ in seen:notes.append('Identical greedy retry already attempted');break
   seen.add(id_)
   mode=g._length_mode(m);last_mode=mode
   rsp=live(m,'blind_first' if m==no_previous else ('length_'+mode) if mode else 'fresh_or_format')
   raw=rsp['text'];candidate=None
   try:candidate=projected(raw,m)
   except Exception:pass
   try:
    v=g.parse_targeted_retry(raw,m);validate_memory(v,ep,ctx,blind=blind)
    if blind:
     try:validate_memory(copy.deepcopy(v),ep,ctx)
     except ValueError as e:
      if is_repeat(e):
       notes.append('Blind generation still repeats; requires visual adjudication');return write_result('rejected',e)
      raise
    answer=v;return write_result('accepted')
   except ValueError as e:
    err=e
    if is_repeat(e) and not switched:
     switched=True;blind=True;method='blind_repeat';base=no_previous;m=base;turns=0;last_anchor=None;last_mode=None;continue
    if candidate is not None:last_anchor=candidate
    # Preserve a full anchor even if a one-field repair failed to parse.
    anchor=candidate if candidate is not None else (g.parse_json(m[-2]['content']) if mode else raw)
    m=fresh_feedback(base,anchor,e,ctx,step,blind)
  # If the last repair was still overlength, compress only the fields that
  # exceed their per-field budget. All untouched slots, evidence and span stay.
  mode=g._length_mode(m) or last_mode
  if mode and isinstance(last_anchor,dict) and all(isinstance(last_anchor.get(k),str) for k in FIELDS):
   try:
    val=copy.deepcopy(last_anchor);limits=g._retry_bounds(mode,val)
    if not limits:mode='total';limits=g._retry_bounds(mode,val)
    must_have=[]
    for k,(lo,hi) in limits.items():
     if lo<=len(val[k].split())<=hi:continue
     prevval=val[k];found=False;feedback=''
     for trial in range(2):
      hint={'scene':'Keep one or two visible route landmarks and their spatial relation.','progress':'State the observed current relation to the route landmark, without inferring arrival.','next_plan':'Preserve the exact instructed destination, spatial qualifiers, and stopping location.'}[k]
      if k=='next_plan':
       qualraw=(ep['instruction'] or '').casefold()
       clauses=('doorway','threshold','landing')
       must_have=[p for p in clauses if p in prevval.casefold() and p in qualraw and re.search(r'\b(?:stop|wait)\b',prevval,re.I)]
      single=base+[dict(role='user',content=f'Compress only the {k} field to one complete English sentence. Return only JSON with key "{k}". Aim for at most {min(hi,10)} words; absolute limit {lo} to {hi}. {hint} Do not add a new turn, landmark, or clause. Preserve supported meaning. Original field: '+prevval+feedback)]
      response=live(single,'single_field_'+k,wordregex(k,lo,hi));s=g.parse_json(response['text'])[k]
      finish=s.rstrip('.!?').split()[-1].lower() if isinstance(s,str) and s.strip() else ''
      if not isinstance(s,str) or not lo<=len(s.split())<=hi or finish in ('a','an','the','to','with','from','and','by','of','at','in','on','central','adjacent','large','wooden','open','small','or','towards') or (k=='next_plan' and any(p not in s.casefold() for p in must_have)):
       feedback=' The preceding compressed attempt failed a completeness or required-landmark check. Use a shorter complete sentence.';continue
      val[k]=s;found=True;break
     if not found:raise ValueError('Could not compress '+k+' to a complete sentence preserving the required route qualifier')
    if mode=='total' and not 15<=sum(len(val[k].split()) for k in FIELDS)<=45:raise ValueError('Combined retry limit exceeded')
    validate_memory(val,ep,ctx);answer=val;notes.append('Individual field compression; inspect the requested spatial and stop relation');return write_result('accepted')
   except (KeyError,ValueError) as e:err=e
  return write_result('rejected',err or 'No acceptable answer')
 except TransportFailure as e:return write_result('infra_error',e)
