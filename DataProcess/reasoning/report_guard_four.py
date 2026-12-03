"""Server-side HTML audit for the four-episode correction gate pilot."""
import argparse,base64,html,io,json,os,re,tempfile
from functools import lru_cache
from collections import Counter
from pathlib import Path
from PIL import Image
OLD=Path('/workspace/VLN/runs/outputs/reasoning/oracle_four_r2r_20261203_gpu2')
NEW=Path('/workspace/VLN/runs/outputs/reasoning/oracle_four_guard_20261203_gpu2')
ORDER={'9033':0,'7623':1,'9324':2,'3747':3}
LABELS={'withheld':'不发布','possible_mismatch':'可能不符','unresolved':'暂不能判断','instruction_error':'已确认指令错误','reference_difference_only':'仅参考路线不同','insufficient':'证据不足','consistent':'当前一致','deviated':'偏离','aligned':'一致','unclear':'不确定'}
def e(v):return html.escape(str(v),quote=True)
def pretty(v):return json.dumps(v,ensure_ascii=False,indent=2) if isinstance(v,(dict,list)) else str(v)
def get_json(path,default=None):return json.loads(path.read_text()) if path.is_file() else default
def lines(path):return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.is_file() else []
def key(r):return str(r['episode_id']),int(r['step'])
def asdict(v):return v if isinstance(v,dict) else {}
def p(v):return '<p>'+e(pretty(v))+'</p>'
def disclosure(title,data):
    return '<details><summary>'+e(title)+'</summary><pre>'+e(pretty(data))+'</pre></details>' if data is not None else ''
def data_list(rows):
    return '<dl>'+''.join('<dt>'+e(k)+'</dt><dd>'+e(pretty(v))+'</dd>' for k,v in rows if v is not None and v!='')+'</dl>'
def label(v):return LABELS.get(v,v or '未给出')
def judge(o):
    a=asdict(asdict(o).get('audit'));return a.get('judgment',a.get('route_status',asdict(o).get('judgment')))
def memory(m):
    if not m:return '<p class="sub">没有发布记忆。</p>'
    if isinstance(m,str):return p(m)
    names={'scene':'场景','evidence_steps':'证据帧','progress':'进度','instruction_span':'对应原句','next_plan':'接下来做什么'}
    return data_list([(names[k],m[k]) for k in names if k in m]) if any(k in m for k in names) else disclosure('查看记忆',m)
def turn(rec):
    if not rec:return '<p class="sub">没有此项模型回答。</p>'
    if isinstance(rec,str):return disclosure('首轮原文',rec)
    a=asdict(rec.get('parsed'))
    raw=rec.get('raw',rec.get('text'))
    if not a and raw:
        try:a=asdict(json.loads(raw))
        except (ValueError,TypeError):pass
    v=judge(a);err=rec.get('error');out=''
    if v:out+='<span class="pill">'+e(label(v))+'</span>'
    if rec.get('valid') is False:out+='<span class="pill caution">未通过此轮检查</span>'
    if a:
        if a.get('memory'):out+=memory(a['memory'])
        elif a.get('next_plan'):out+=memory(a)
        else:out+=disclosure('结构化回答',a)
        if a.get('audit'):out+=disclosure('审计字段',a['audit'])
    if err:out+=p(err)
    if raw is not None:out+=disclosure('27B 首轮原文',raw)
    return out or '<p class="sub">缺少原始模型文字。</p>'
def thumb(path,step):
    with Image.open(path) as im:
        im=im.convert('RGB'); im.thumbnail((320,230)); b=io.BytesIO(); im.save(b,format='JPEG',quality=72)
    return '<figure><img loading="lazy" alt="当前 RGB 观察" src="data:image/jpeg;base64,'+base64.b64encode(b.getvalue()).decode()+'"><figcaption>当前观察 t'+e(step)+'</figcaption></figure>'

@lru_cache(maxsize=128)
def image_data(src):
    with Image.open(src) as im:
        im=im.convert('RGB');im.thumbnail((680,510));buf=io.BytesIO();im.save(buf,format='JPEG',quality=84)
    return 'data:image/jpeg;base64,'+base64.b64encode(buf.getvalue()).decode()
def id_images(msgs):
    pairs=[]
    for msg in msgs or []:
        items=msg.get('content')
        if msg.get('role')!='user' or not isinstance(items,list):continue
        last=None
        for item in items:
            if item.get('type')=='text':
                m=re.fullmatch(r'Frame\s+(\d+)\s+\((?:history|current)\)',item.get('text','').strip())
                last=int(m[1]) if m else None
            elif item.get('type')=='image':
                if last is None or not item.get('image'):raise ValueError('unpaired image in model input')
                pairs.append((last,item['image']));last=None
    return pairs
def gallery(case,raw,blind):
    ids0=list(zip(case['image_steps'],case['image_paths']))
    si=id_images(asdict(raw).get('messages'));bi=id_images(asdict(blind).get('messages'))
    if si and si!=ids0 or bi and bi!=ids0:raise ValueError('Actual teacher image sequence differs from the sample at '+str(key(case)))
    imgs=si or bi or ids0
    boxes=[]
    for t,path in imgs:
        is_cur=t==case['step']; cap=('当前观察 ' if is_cur else '历史帧 ')+'t'+str(t)
        boxes.append('<figure><button type="button" class="enlarge" data-caption="'+e('轨迹 '+str(case['episode_id'])+' · '+cap)+'" aria-label="放大 '+e(cap)+'"><img loading="lazy" src="'+image_data(path)+'" alt="'+e(cap)+'"></button><figcaption>'+e(cap)+'</figcaption></figure>')
    desc='已从两份发送消息核对帧号和图像路径。' if si and bi else '图片来自本节点的输入清单。'
    return '<details><summary>展开 '+str(len(imgs))+' 张历史与当前输入图像</summary><p class="sub">'+desc+'按时间排列，点击任意一帧可放大。</p><div class="gallery">'+''.join(boxes)+'</div></details>'
def prompt_panels(v,b):
    ps=[]
    for record,title in [(b,'阶段一独立视觉盲判'),(v,'阶段二中性事实核验')]:
        messages=asdict(record).get('messages') or []
        system=next((x.get('content') for x in messages if x.get('role')=='system'),None)
        text_items=[]
        for m in messages:
            if m.get('role')=='user' and isinstance(m.get('content'),list):
                for it in m['content']:
                    if it.get('type')=='text' and not re.fullmatch(r'Frame\s+\d+\s+\((?:history|current)\)',it.get('text','').strip()):text_items.append(it['text'])
        if system is not None:
            ps.append(disclosure(title+' · 系统指令',system))
        if text_items:ps.append(disclosure(title+' · 用户文字（图像在上方另列）','\n'.join(text_items)))
    return ''.join(ps)
def section(title,content,cls=''):return '<section class="panel '+e(cls)+'"><h4>'+e(title)+'</h4>'+content+'</section>'
def notify_use(v,cn):
    return '' if v is None else '<p class="sub">'+e(cn)+' '+e(pretty(v))+'</p>'
def turn_judgment(rec):
    if not isinstance(rec,dict) or rec.get('valid') is not True:return None
    return judge(rec.get('parsed'))
def fix_record(row):
    # Separate model-authored text, static evidence and the public training candidate.
    q=asdict(row)
    ver=q.get('verification') or q.get('verify') or q.get('fact_turn') or q
    blind=q.get('blind') or q.get('blind_turn') or q.get('observation_turn')
    return asdict(ver),blind,asdict(q.get('grant')),asdict(q.get('published'))
def derive(root,case):
    return get_json(root/'results'/f"{case['episode_id']}_{case['step']}.json",{})
def compare(old,root,args):
    cases=sorted(lines(old/'cases.jsonl'),key=lambda v:(ORDER[str(v['episode_id'])],v['step']))
    if len(cases)!=11 or set(ORDER)!={str(r['episode_id']) for r in cases}:raise ValueError('Expected the established 11-node, four-episode pilot')
    reviews={key(v):v for v in lines(root/'review.jsonl')}; stats=Counter()
    export=get_json(root/'export_manifest.json',{}); exnodes=export.get('nodes',{}); exc=export.get('counts',{});exlabels={'student_sft_candidates':'学生 SFT 候选','teacher_only':'只留教师记录','withheld':'不发布'}
    if export and set(exnodes)!={f"{a['episode_id']}_{a['step']}" for a in cases}:raise ValueError('export_manifest coverage inconsistent')
    rows=[];idx=[];detail_count=0; counts_d=Counter()
    for c in cases:
        ep,t=key(c); id_='ep'+ep+'-t'+str(t)
        prior=get_json(old/'results'/f'{ep}_{t}_new.json',{}); previous_blind=get_json(old/'results'/f'{ep}_{t}_blind.json',{})
        output=derive(root,c)
        if not output and not args.allow_partial:raise ValueError('Missing new result '+id_)
        v,b,g,pub=fix_record(output)
        review=reviews.get((ep,t),{})
        xn=exnodes.get(f'{ep}_{t}',{}); xs=xn.get('split'); xv=exlabels.get(xs,xs) if xs else '尚无导出去向'
        if review:stats['reviewed']+=1
        if output:stats['outputs']+=1
        if output.get('submitted_model') is True:stats['submitted']+=1
        priorj,nowj,pubj=turn_judgment(prior),turn_judgment(v),pub.get('judgment')
        if v.get('valid') is True:stats['raw_valid']+=1
        if g and not isinstance(g.get('allow_instruction_error'),bool):raise ValueError('grant lacks binary error permission '+id_)
        bj=turn_judgment(b)
        if bj:stats['blind_valid']+=1
        denied=g.get('allow_instruction_error') is False
        if denied:
            stats['denied']+=1
            if bj:
                stats['blind_den']+=1;stats['blind_alarm']+=bj=='instruction_error'
            if priorj and nowj:
                stats['paired_raw']+=1;stats['old_alarm']+=priorj=='instruction_error';stats['new_alarm']+=nowj=='instruction_error'
            if pubj and pubj!='withheld':
                stats['published_evaluated']+=1;stats['published_alarm']+=pubj=='instruction_error'
        if g.get('allow_instruction_error') is True:
            for k,j in (('prev_positive',priorj),('blind_positive',bj),('verify_positive',nowj)):
                if j:stats[k+'_den']+=1;stats[k]+=int(j=='instruction_error')
        for name in ('old_direction_risk','raw_direction_risk','published_direction_risk'):
            xx=review.get(name)
            if isinstance(xx,bool):
                counts_d[name+'_den']+=1;counts_d[name]+=int(xx)
        facts=g.get('facts',c.get('facts',[]))
        first=g.get('first_evidence_step'); confirmed=g.get('confirmed_step')
        clock_info=data_list([('阶段',g.get('phase')),('允许断言指令错误',({'True':'允许','False':'不允许'}.get(str(g.get('allow_instruction_error'))))),('初次证据',('t'+str(first) if first is not None else '尚未建立')),('达到确认条件',('t'+str(confirmed) if confirmed is not None else '尚未达到')),('依据',g.get('reason'))])
        pin=data_list([('程序发布的判定',label(pubj) if pubj else None),('选用的计划',pub.get('selected_plan_id')),('来源',pub.get('provenance'))])+memory(pub.get('student_memory'))+data_list([('发布原因',pub.get('reason'))])+disclosure('发布记录',pub or None)+disclosure('检查结果',output.get('response_checks'))
        pin+=('<div class="export"><b>实际导出去向</b>'+p(xv)+data_list([('原因',xn.get('reason'))])+'</div>') if xn else p('尚未取得实际导出记录，以上是规则产生的初步投影。')
        kcheck=review.get('verdict',review.get('note','等待逐项复核'))
        head='<header><div><p class="sub">轨迹 '+e(ep)+' · '+e(c.get('case_type',''))+'</p><h3>动作前 t'+e(t)+'</h3></div><a href="#index">回到索引</a></header>'
        desc='<p class="instruction">'+e(c.get('instruction',''))+'</p><div class="context">'+thumb(c['image_paths'][-1],t)+'<div><b>当前子句</b>'+p(c.get('active_clause',''))+'<small>实际采样帧 '+e(c['image_steps'])+'</small>'+clock_info+'</div></div>'
        boxes='<div class="trio">'+section('上版 · 27B 首答',turn(prior))+section('本轮 · 27B 核验首答',turn(v))+section('受约束的初步投影与实际去向',pin,'public')+'</div>'
        bl=('<div class="blind"><b>阶段一 · 只看指令和图像的模型回答</b> <span class="pill">'+e(label(bj))+'</span><details><summary>独立盲判的判断、计划与原文</summary>'+turn(b)+'</details></div>') if b else '<p class="sub">此记录未提供独立盲判首答。</p>'
        rev=data_list([('时序',review.get('timing')),('行动或回退方向',review.get('direction')),('相对上版',review.get('comparison')),('复核',review.get('note')),('小结',review.get('verdict'))]) if review else p('尚无逐项复核内容。')
        hsrc=disclosure('核对本轮规则输入、时间证据和允许的计划',g if g else None)+disclosure('上版提供给教师的程序事实',c.get('facts'))+'<details><summary>查看先前不提供轨迹事实的盲判回答</summary>'+turn(previous_blind)+'</details>'
        rows.append('<article id="'+id_+'">'+head+desc+gallery(c,v,b)+bl+boxes+'<aside class="opinion"><b>逐项复核</b>'+rev+'</aside>'+hsrc+prompt_panels(v,b)+'</article>')
        idx.append('<tr><td><a href="#'+id_+'">'+e(ep)+' · '+e(t)+'</a></td>'+''.join('<td>'+e(vv)+'</td>' for vv in (label(priorj),label(bj),label(nowj),label(pubj),xv,kcheck))+'</tr>')
    if not args.allow_partial and set(reviews)!={key(c) for c in cases}:raise ValueError(f'Expected reviews for the 11 selected nodes, got {len(reviews)}')
    if not args.allow_partial and not export:raise ValueError('Missing final export manifest')
    f=get_json(root/'findings.json',{});notes=''.join('<li>'+e(l)+'</li>' for l in f.get('bullets',[]));limits=f.get('limits','')
    if not f and not args.allow_partial:raise ValueError('Missing cross-case review findings')
    limitsblock='<ul>'+''.join('<li>'+e(z)+'</li>' for z in limits)+'</ul>' if isinstance(limits,list) else p(limits)
    panel=('<section class="findings"><h2>'+e(f.get('headline','复核要点'))+'</h2><ul>'+notes+'</ul>'+limitsblock+'</section>') if f else ''
    exbox=''
    if exc:
        exbox='<section class="sum"><h2>最终数据去向</h2>'+data_list([('核查节点',exc.get('total')),('学生 SFT 候选',exc.get('sft_candidates')),('只留教师记录',exc.get('teacher_only')),('不发布',exc.get('withheld')),('实际导出的学生错误正例',exc.get('student_error_positives'))])+'<p class="sub">离线证据确认走错、视觉未能独立识别的记录不会作为正常或未走错的负例给学生。候选并不表示已写入原训练索引。</p></section>'
    frac=lambda n,d:f'{n} / {d}' if d else '没有可评价记录'
    metrics=[('已生成节点',str(stats['outputs'])+' / 11'),('有新模型调用的节点',str(stats['submitted'])+' / 11'),('通过本轮首答检查',str(stats['raw_valid'])+' / 11'),('完成逐项复核',str(stats['reviewed'])+' / 11')]
    m=''.join('<div><small>'+e(k)+'</small><strong>'+e(z)+'</strong></div>' for k,z in metrics)
    narrative=('<p>在程序尚不允许断言指令错误的节点里，只比较两版均有可解析且合规判定的首答。上版提前判错 '+e(frac(stats['old_alarm'],stats['paired_raw']))+'，本轮核验首答 '+e(frac(stats['new_alarm'],stats['paired_raw']))+'。受约束的初步投影出现不允许的判定 '+e(frac(stats['published_alarm'],stats['published_evaluated']))+'。该项排除没有发布投影的节点，只检验程序约束。每条记录是否实际进入学生候选，请看最终数据去向。</p>')
    dn=[(k,lab) for k,lab in [('old_direction_risk','上版首答'),('raw_direction_risk','本轮核验首答'),('published_direction_risk','受约束的初步投影')] if counts_d[k+'_den']]
    narrative+='<p>同一批尚不能宣布走错的节点中，第一阶段只看指令与图像的回答报出“已确认错误” '+e(frac(stats['blind_alarm'],stats['blind_den']))+'。第二阶段在相同指令、图像与盲判草稿之外，收到中性的原始动作、位姿和区域候选。3747 另有上版已使用的参考转换。模型可从相同的全局计划类别中作答。按节点决定是否允许判错、允许哪种行动的规则只在发布端使用。</p>'
    narrative+='<p>在离线证据已经确认指令错误的节点里，上版首答识错 '+e(frac(stats['prev_positive'],stats['prev_positive_den']))+'，本轮盲判 '+e(frac(stats['blind_positive'],stats['blind_positive_den']))+'，核验首答 '+e(frac(stats['verify_positive'],stats['verify_positive_den']))+'。这两个节点都来自同一次楼梯动作序列，不能当作两起独立的错误事件。</p>'
    if dn:narrative+='<p>逐条复核中存在无依据的行动或回退方向：'+ '，'.join(e(lab)+' '+e(frac(counts_d[k],counts_d[k+'_den'])) for k,lab in dn)+'。每列只计算已有明确“是／否”复核的节点。</p>'
    tint='''*{box-sizing:border-box}body{margin:0;background:#f3f4ef;color:#1c2925;font:16px/1.5 system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}main{max-width:1400px;margin:auto;padding:22px 26px 5rem}h1,h2,h3,h4{line-height:1.18}h1{font-size:clamp(2rem,4vw,3.8rem);margin:6px 0 14px}h2{font-size:1.4rem;margin:15px 0 8px}h3{font-size:1.5rem;margin:0}h4{font-size:1rem;margin:4px 0 9px}p{margin:5px 0 9px}small,.sub{color:#51635a;font-size:.87rem}b,strong,dt{font-weight:650}a{color:#175145}figure{margin:0}img{max-width:100%;height:auto;display:block;border-radius:6px}figcaption{font-size:.82rem;color:#4d6259;padding-top:4px}.lead,article,.sum,.findings{background:white;border:1px solid #daddd3;border-radius:13px;padding:18px 20px;margin:14px 0}.lead{border-top:5px solid #006b55}.metrics{display:grid;grid-template-columns:repeat(4,1fr);gap:10px}.metrics div{background:#194437;color:white;padding:13px;border-radius:8px}.metrics small{color:#ccddd4;display:block}.metrics strong{font-size:1.65rem}.findings,.opinion{background:#f4f1e4}.index{overflow-x:auto}table{border-collapse:collapse;width:100%;background:white}th,td{border-bottom:1px solid #d4dace;text-align:left;padding:7px;vertical-align:top}th{color:#315847;font-size:.84rem}.context{display:grid;grid-template-columns:minmax(150px,280px) 1fr;gap:15px}.instruction{background:#f2f6ed;font-family:ui-serif,serif;padding:11px;border-left:4px solid #89a582;color:#203c30}.trio{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:9px;margin:12px 0}.panel{padding:12px;background:#f6f8f3;border:1px solid #dce2d6;border-radius:9px;min-width:0}.panel.public{background:#eaf4ec;border-color:#9fbfa6}.pill{display:inline-block;padding:2px 8px;border-radius:12px;background:#dce7da;font-size:.8rem;margin-bottom:5px}.pill.caution{background:#f7d9c5}article header{display:flex;align-items:center;justify-content:space-between}.opinion{border-radius:9px;padding:12px}dt{margin-top:5px;font-size:.82rem;color:#496557}dd{margin:0;white-space:pre-line}details{margin:10px 0}.blind{background:#f1f4f6;padding:10px;border-radius:8px;margin-top:10px}details>summary{cursor:pointer;color:#245e4d}pre{font-size:.83rem;white-space:pre-wrap;overflow-wrap:anywhere;background:#f6f6f3;border:1px solid #ddd;padding:8px;border-radius:5px}.gallery{display:grid;grid-template-columns:repeat(auto-fit,minmax(120px,1fr));gap:10px}.enlarge{cursor:zoom-in;background:transparent;padding:0;border:0;max-width:100%}.export{background:#fff;border:1px solid #a8bfa6;border-radius:6px;padding:8px;margin-top:10px}#lightbox{border:0;border-radius:12px;padding:14px;max-width:min(92vw,900px);max-height:92vh}#lightbox img{margin:8px auto;max-width:85vw;max-height:75vh}#lightbox::backdrop{background:#122720c9}#lightbox button{padding:5px 15px;cursor:pointer;float:right}article{scroll-margin:15px}.topline{font-size:.79rem;letter-spacing:.12em;color:#3b6656}@media(max-width:860px){.trio{grid-template-columns:1fr}.metrics{grid-template-columns:repeat(2,1fr)}.context{grid-template-columns:1fr}main{padding:10px}.lead,article,.findings,.sum{padding:13px}}'''
    return '<!doctype html><html lang="zh-Hans"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>6010 四轨迹 · 谨慎纠错复核</title><style>'+tint+'</style><main><section class="lead"><span class="topline">6010 / GPU 2 · SIMPLEVLN · DAGGER R2R</span><h1>从怀疑走偏，到可以确认</h1><p>四条轨迹、11 个动作前时刻，逐项核查 27B 何时可以断言走错，以及行动建议是否有依据。模型原文和受规则约束的发布结果分别展示。</p></section><div class="metrics">'+m+'</div>'+panel+exbox+'<section class="sum"><h2>如何读数字</h2>'+narrative+'<p class="sub">同轨迹内相邻节点并非独立样本。上版直接告知了程序对事实的解释，本轮核验输入为中性记录，两者的输入条件有区别。这是定向回归实验，不估计数据集准确率。</p></section><h2 id="index">节点索引</h2><div class="index"><table><thead><tr><th>观察</th><th>上版首答</th><th>本轮视觉盲判</th><th>本轮核验首答</th><th>初步投影</th><th>实际去向</th><th>复核意见</th></tr></thead><tbody>'+''.join(idx)+'</tbody></table></div>'+''.join(rows)+'</main><dialog id="lightbox"><button type="button" id="hidebox">关闭</button><p id="capbox"></p><img id="imgbox" alt="放大的导航观察帧"></dialog><script>(function(){var d=document.getElementById("lightbox"),im=document.getElementById("imgbox"),cap=document.getElementById("capbox");document.querySelectorAll("button.enlarge").forEach(function(b){b.addEventListener("click",function(){im.src=b.querySelector("img").src;cap.textContent=b.dataset.caption;if(d.showModal)d.showModal();else d.setAttribute("open","")})});function hide(){if(d.close)d.close();else d.removeAttribute("open")}document.getElementById("hidebox").onclick=hide;d.addEventListener("click",function(e){if(e.target===d)hide()})})();</script></html>'
def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--run-dir',type=Path,default=NEW);ap.add_argument('--previous-dir',type=Path,default=OLD);ap.add_argument('--allow-partial',action='store_true');ap.add_argument('--html',type=Path);args=ap.parse_args()
    html_path=args.html or args.run_dir/'comparison.html'
    if html_path.resolve().parent!=args.run_dir.resolve() or args.run_dir.resolve()==args.previous_dir.resolve():raise ValueError('Write to the new experiment directory only')
    result=compare(args.previous_dir,args.run_dir,args).encode('utf-8')
    with tempfile.NamedTemporaryFile('wb',dir=html_path.parent,delete=False) as f:f.write(result);tmp=f.name
    os.replace(tmp,html_path);print(html_path,len(result))
if __name__=='__main__':main()
