"""Four-episode paired teacher pilot. Refuses to process any other episode or step."""
import argparse, json, hashlib, concurrent.futures, os, time, tempfile, re
from pathlib import Path
import urllib.request, urllib.error
from core import parse_json, SYSTEM
from canonical_v5 import RULES
from teacher import encoded_image

BASE=Path(__file__).resolve().parent
ALLOWED={'9033':{9,10,11}, '7623':{7,9,10}, '9324':{2,4,5}, '3747':{14,16}}
MODES=('old','blind','new')
EXPECTED_BLIND='3f3bbe8a94d6225b74d737b2bf1a7e7b74811b1c756516873803a922efedc367'
def sha(data):return hashlib.sha256(data).hexdigest()
def dump(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile('w',dir=path.parent,encoding='utf8',delete=False) as f:
        json.dump(obj,f,indent=2,ensure_ascii=False); f.write('\n'); tmp=f.name
    os.replace(tmp,path)
def messages(row,arm,oracle,blind):
    instr=row['instruction'];t=row['step']; ids=row['image_steps']
    paths=row['image_paths']
    assert ids[-1]==t and ids==sorted(set(ids)) and all(0<=k<=t for k in ids) and len(paths)==len(ids)
    if arm=='new':
        system=oracle
        user=(f'Original instruction:\n{json.dumps(instr,ensure_ascii=False)}\n\nActive clause:\n{json.dumps(row["active_clause"],ensure_ascii=False)}'
              f'\n\nReason for checking this clause:\n{row["clause_basis"]}\n\nCurrent observation: frame {t}, before action {t}.'
              +'\n\nVerified prefix facts:\n'+'\n'.join('- '+v for v in row['facts'])
              +'\n\nRGB images, in order:')
    else:
        head,template=blind.split('\nUSER MESSAGE TEMPLATE\n')
        system=head.partition('SYSTEM MESSAGE\n')[2].strip() if arm=='blind' else SYSTEM
        user=template.strip().format(instruction=json.dumps(instr,ensure_ascii=False),student_visible_memory_and_age_or_none='(none)',interleave_selected_image_ids_and_RGBs='').strip()
        if arm=='old':user+='\n\n'+RULES
    safe=[{'type':'text','text':user}]
    for j,(n,p) in enumerate(zip(ids,paths)):
        safe.extend([{'type':'text','text':f'Image {n} ({"current" if j==len(ids)-1 else "history"})'},{'type':'image','image':p}])
    if arm=='new':safe.append({'type':'text','text':f'Annotate the state now. Do not assume what happens after frame {t}.'})
    return [{'role':'system','content':system},{'role':'user','content':safe}]
def check(p,arm,row):
    if not isinstance(p,dict):raise ValueError('expected JSON object')
    m=p if arm=='old' else p.get('memory');a=p.get('audit',{})
    if arm!='old' and set(p)!={'audit','memory'}:raise ValueError('audit and memory required')
    if arm=='new':
        if not isinstance(a,dict) or set(a)!={'judgment','record_basis','visual_basis','unsupported_detail'}:raise ValueError('invalid audit fields')
        if a['judgment'] not in ('instruction_error','reference_difference_only','insufficient','consistent'):raise ValueError('invalid judgment')
        if any(not isinstance(a[k],str) or not a[k].strip() for k in ('record_basis','visual_basis','unsupported_detail')):raise ValueError('missing audit text')
    if arm=='blind':
        if a.get('route_status') not in ('aligned','deviated','unclear') or a.get('stop_status') not in ('met','not_met','unclear'):raise ValueError('invalid blind verdict')
        for d in ('route','stop'):
            ev=a.get(d+'_evidence')
            if not isinstance(ev,list) or (a[d+'_status']!='unclear' and not ev):raise ValueError('missing blind evidence')
            for v in ev:
                if not isinstance(v,dict) or not v.get('observation') or not v.get('steps') or any(type(i)!=int or i not in row['image_steps'] for i in v['steps']):raise ValueError('invalid blind evidence IDs')
    keys={'scene','evidence_steps','progress','instruction_span','next_plan'}
    if not isinstance(m,dict) or set(m)!=keys:raise ValueError('invalid memory fields')
    if any(not isinstance(m[k],str) or not m[k].strip() for k in keys-{'evidence_steps'}):raise ValueError('missing memory text')
    st=m['evidence_steps']
    if not isinstance(st,list) or row['step'] not in st or any(type(x)!=int or x not in row['image_steps'] for x in st):raise ValueError('invalid memory evidence IDs')
    norm=lambda s:' '.join(s.lower().split())
    if norm(m['instruction_span']) not in norm(row['instruction']):raise ValueError('instruction_span not contiguous in instruction')
def process(row,arm,root,oracle,blind):
    ep,t=str(row['episode_id']),row['step']; dst=root/'results'/f'{ep}_{t}_{arm}.json'
    msg=messages(row,arm,oracle,blind)
    config={'model':'qwen35-27b','temperature':0,'seed':6010,'max_tokens':1100,'chat_template_kwargs':{'enable_thinking':False}}
    ident=sha(json.dumps([msg,config],ensure_ascii=False,sort_keys=True).encode())
    if dst.is_file():
        old=json.loads(dst.read_text())
        if old.get('input_hash')!=ident:raise RuntimeError('changed request; separate experiment required')
        if old.get('raw') or old.get('finish_reason'):return old['valid']
    record={'episode_id':ep,'step':t,'arm':arm,'input_hash':ident,'settings':config,'messages':msg,'raw':None,'parsed':None,'finish_reason':None,'valid':False,'error':None}
    started=time.monotonic()
    try:
        items=[]
        for v in msg[1]['content']:
            if v['type']!='image':items.append(v);continue
            path=Path(v['image']); stat=path.stat(); url=encoded_image(str(path),stat.st_mtime_ns,stat.st_size,262144)
            items.append({'type':'image_url','image_url':{'url':url}})
        body=dict(config,messages=[msg[0],{'role':'user','content':items}])
        req=urllib.request.Request('http://127.0.0.1:22997/v1/chat/completions',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
        opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req,timeout=300) as response:answer=json.load(response)
        c=answer['choices'][0];record.update(raw=c['message']['content'],finish_reason=c['finish_reason'],usage=answer.get('usage'),response_id=answer.get('id'))
        if c['finish_reason']!='stop':raise ValueError('incomplete generation: '+str(c['finish_reason']))
        record['parsed']=parse_json(record['raw']);check(record['parsed'],arm,row);record['valid']=True
    except urllib.error.HTTPError as e:record['error']='HTTP '+str(e.code)+' '+e.read(1000).decode(errors='replace')
    except Exception as e:record['error']=type(e).__name__+': '+str(e)
    record['seconds']=round(time.monotonic()-started,3)
    dump(dst,record)
    print(ep,t,arm,record['valid'],record['error'],flush=True)
    return record['valid']
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run-dir',type=Path,required=True);ap.add_argument('--workers',type=int,default=6);args=ap.parse_args()
    r=args.run_dir;rows=[json.loads(x) for x in (r/'cases.jsonl').read_text().splitlines() if x.strip()]
    expected={(ep,t) for ep,steps in ALLOWED.items() for t in steps}
    if len(rows)!=11 or {(str(x['episode_id']),x['step']) for x in rows}!=expected:raise ValueError('The pilot requires its exact 11 pre-action observations.')
    oracle=(BASE/'oracle_four_system.txt').read_text().strip()
    b=(r/'inputs'/'blind_prompt.txt').read_bytes()
    assert sha(b)==EXPECTED_BLIND
    jobs=[(x,m) for x in rows for m in MODES]
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1,min(6,args.workers))) as pool:
        futures=[pool.submit(process,x,m,r,oracle,b.decode()) for x,m in jobs]
        good=sum(f.result() for f in concurrent.futures.as_completed(futures))
    print('completed',len(jobs),'valid',good,flush=True)
if __name__=='__main__':main()
