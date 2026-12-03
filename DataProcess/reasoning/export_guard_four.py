"""Split immutable guard projections into student-eligible and teacher-only candidates. No inference."""
import argparse, json, os, tempfile
from pathlib import Path
from run_oracle_four import ALLOWED, dump
def jsonl(p,rows):
    with tempfile.NamedTemporaryFile('w',dir=p.parent,encoding='utf8',delete=False) as f:
        for r in rows:f.write(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n')
        tmp=f.name
    os.replace(tmp,p)
def split(run):
    gs=sorted((run/'results').glob('*.json'))
    expect={(e,t) for e,ts in ALLOWED.items() for t in ts}
    if len(gs)!=len(expect):raise ValueError('incomplete pilot')
    out=[];teach=[];withheld=[];nodes={}
    for f in gs:
        r=json.loads(f.read_text());e=str(r['episode_id']);t=r['step'];assert (e,t) in expect;expect.remove((e,t))
        g=r['grant'];p=r['published'];base=dict(episode_id=e,step=t)
        if g['allow_instruction_error'] and p['judgment']!='instruction_error':
            dest='teacher_only';reason='confirmed_offline_error_not_independently_recognized'
            teach.append(dict(base,record_judgment=g['judgment'],first_evidence_step=g['first_evidence_step'],confirmed_step=g['instruction_error_confirmed_step'],blind_valid=r['blind']['valid'],blind_judgment=((r['blind'].get('parsed') or {}).get('audit') or {}).get('route_status')))
        elif p['student_memory'] is None:
            dest='withheld';reason=p['reason'];withheld.append(dict(base,reason=reason))
        else:
            dest='student_sft_candidates';reason='grounded_positive' if p['judgment']=='instruction_error' else 'noncommittal_observation_not_a_route_correctness_label'
            out.append(dict(base,memory=p['student_memory']))
        nodes[f'{e}_{t}']=dict(split=dest,reason=reason)
    assert not expect
    counts=dict(total=len(gs),sft_candidates=len(out),teacher_only=len(teach),withheld=len(withheld),student_error_positives=sum(x['reason']=='grounded_positive' for x in nodes.values()))
    jsonl(run/'student_sft_candidates.jsonl',out);jsonl(run/'teacher_only.jsonl',teach);jsonl(run/'withheld.jsonl',withheld)
    dump(run/'export_manifest.json',dict(counts=counts,nodes=nodes,note='student_memories.jsonl holds diagnostic projections before split; use student_sft_candidates.jsonl for the student split. Uncertain text is not an explicit route-correctness label. No samples have been merged into production.'))
    return counts
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--run-dir',type=Path,required=True)
    print(json.dumps(split(ap.parse_args().run_dir),ensure_ascii=False))
