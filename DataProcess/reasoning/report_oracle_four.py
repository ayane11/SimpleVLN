#!/usr/bin/env python3
"""Render the four-episode Qwen annotation comparison entirely on the server."""
import argparse
import base64
from collections import Counter
from datetime import datetime, timezone, timedelta
from functools import lru_cache
from html import escape
from io import BytesIO
import json
from pathlib import Path
import tempfile


def h(s):
    return escape(str(s), quote=True)


def pretty(v):
    return json.dumps(v, ensure_ascii=False, indent=2) if not isinstance(v, str) else v


def rows(path):
    if not path or not path.is_file():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def key(r):
    return str(r["episode_id"]), int(r["step"])


def block(x):
    return "<pre>" + h(pretty(x)) + "</pre>"


def detail(label, inside, opened=False):
    return "<details" + (" open" if opened else "") + "><summary>" + h(label) + "</summary>" + inside + "</details>"


def data_list(values):
    return "<dl>" + "".join("<dt>"+h(label)+"</dt><dd>"+h(pretty(v))+"</dd>" for label,v in values if v is not None and v!="") + "</dl>"


def path_at(root, names):
    return next((root/n for n in names if (root/n).is_file()), None)


@lru_cache(maxsize=256)
def thumbnail(path, width):
    from PIL import Image
    original = Path(path)
    try:
        with Image.open(original) as im:
            im.thumbnail((width, int(width*0.8)))
            buf = BytesIO()
            im.convert("RGB").save(buf,"JPEG",quality=78,optimize=True)
            return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    except (OSError, ValueError):
        return None


def figure(path, t, curr, width):
    uri = thumbnail(path,width)
    frame = f"t{int(t)}" + (" · 当前" if curr else "")
    contents = ('<img loading="lazy" alt="'+h(frame)+'" src="'+uri+'">') if uri else '<span class="empty">图像不可读</span>'
    return '<figure>'+contents+'<figcaption>'+h(frame)+'</figcaption></figure>'


def atopic(obj):
    if isinstance(obj,dict) and "reasoning" in obj and isinstance(obj["reasoning"],dict):
        return obj["reasoning"]
    return obj


def memory(m):
    m=atopic(m)
    if not isinstance(m,dict):
        return block(m) if m else ""
    if "memory" in m and isinstance(m["memory"],dict):
        m=m["memory"]
    keys=(("所见场景","scene"),("任务进展","progress"),("下一目标","next_plan"),("指令片段","instruction_span"),("证据帧","evidence_steps"))
    html=data_list([(n,m.get(k)) for n,k in keys])
    return html if any(k in m for n,k in keys) else block(m)


def assessment(a):
    if not isinstance(a,dict) or not a:return ""
    verdict=a.get("judgment")
    rest=[("记录依据", a.get("record_basis")),("画面依据",a.get("visual_basis")),("尚无依据",a.get("unsupported_detail"))]
    more={k:v for k,v in a.items() if k not in {"judgment","record_basis","visual_basis","unsupported_detail"}}
    return ('<span class="badge judge">'+h(verdict)+'</span>' if verdict else '')+data_list(rest)+(block(more) if more else '')


def record_panel(record, title, cls):
    out=f'<section class="answer {cls}"><h4>{h(title)}</h4>'
    if not record:
        return out+'<p class="muted">未找到此项首轮结果。</p></section>'
    parsed=record.get("parsed")
    valid=record.get("valid") is True
    tag='结构有效' if valid else '未通过检查'
    out+='<span class="badge '+('ok' if valid else 'bad')+'">'+tag+'</span>'
    if parsed is not None:
        if isinstance(parsed,dict) and isinstance(parsed.get("audit"),dict):
            out+='<h5>教师判定</h5>'+assessment(parsed.get("audit"))
        out+='<h5>导航记忆</h5>'+memory(parsed)
    err=record.get("error") or record.get("validation_error") or record.get("request_error")
    if err:out+='<p class="warning">'+h(pretty(err))+'</p>'
    raw=record.get("raw",record.get("response",{}))
    if isinstance(raw,dict):raw=raw.get("text",raw)
    if raw:out+=detail("首轮返回原文",block(raw),not valid)
    return out+'</section>'


def findings_box(root):
    path=root/"findings.json"
    if not path.is_file():
        return ""
    f=json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(f,dict):
        raise ValueError("findings.json must be a JSON object")
    headline=f.get("headline", "")
    bullets=f.get("bullets") or []
    limits=f.get("limits", "")
    if not isinstance(headline,str) or not isinstance(bullets,list) or not all(isinstance(x,str) for x in bullets) or not isinstance(limits,str):
        raise ValueError("Expected headline: str, bullets: list[str], limits: str")
    items='<ul>'+''.join('<li>'+h(x)+'</li>' for x in bullets)+'</ul>' if bullets else ''
    boundary='<p class="muted"><b>判断边界</b>　'+h(limits)+'</p>' if limits else ''
    return '<section class="notes"><h3>'+h(headline or '核查结论')+'</h3>'+items+boundary+'</section>'


def prompt_transcript(record, row):
    messages=(record or {}).get("messages")
    if not messages or not isinstance(messages,list):
        return ""
    steps=row["image_steps"]
    paths=row["image_paths"]
    cursor=0
    sections=[]
    for message in messages:
        role=str(message.get("role","unknown"))
        content=message.get("content")
        if isinstance(content,str):
            sections.append('<h5 lang="en">'+h(role)+'</h5>'+block(content))
            continue
        if not isinstance(content,list):
            continue
        texts=[]
        for item in content:
            if not isinstance(item,dict):continue
            typ=item.get("type")
            if typ=="text":
                texts.append(str(item.get("text","")))
            elif typ in ("image","image_url","input_image"):
                supplied=item.get("image")
                if not isinstance(supplied,str) or supplied.startswith('data:') or '://' in supplied:
                    supplied=paths[cursor] if cursor<len(paths) else ""
                name=Path(supplied).name if supplied else "未记录文件名"
                if name.startswith('data:') or len(name)>512: name="内嵌图像"
                step=steps[cursor] if cursor<len(steps) else "?"
                texts.append(f"[图像附件 · t{step} · {name}]")
                cursor+=1
        sections.append('<h5 lang="en">'+h(role)+'</h5>'+block("\n\n".join(texts)))
    return detail('展开新版实际发送的完整提示词与图片顺序', '<p class="muted">文本与角色来自该次请求记录。图像附件在原位置显示帧号和文件名。</p>'+''.join(sections))


def load_answer(root, r, arm):
    eid,t=key(r)
    candidates=[root/'results'/f"{eid}_{t}_{arm}.json",root/'results'/arm/f"{eid}_{t}.json"]
    p=next((p for p in candidates if p.is_file()),None)
    return json.loads(p.read_text(encoding="utf-8")) if p else None


CSS="""
*{box-sizing:border-box}body{margin:0;background:#f4f4ee;color:#1c2c29;font:15px/1.6 system-ui,-apple-system,"PingFang SC",sans-serif}
main{max-width:1390px;margin:0 auto;padding:32px 26px 80px}a{color:#145c4e}header.top{padding:18px 2px 13px;border-bottom:2px solid #27483e}
h1{font-size:clamp(28px,4vw,44px);letter-spacing:-.035em;line-height:1.18;margin:8px 0 10px}h2{margin:32px 0 6px}p{margin:7px 0 10px}h3{margin:0;font-size:22px}
h4{font-size:17px;margin:0 0 5px}h5{font-size:13px;color:#3a5e50;margin:12px 0 3px}small,.muted,figcaption{color:#5a6961}#mast{color:#577064;font-weight:650;letter-spacing:.07em}
ul{margin:5px 0;padding-left:20px}.cards,article,.notes,.answer{border-radius:10px}article{padding:19px;margin:15px 0;background:white;border:1px solid #d8ded5;scroll-margin:15px}
.kpis,.links,.head,.gallery{display:flex;gap:10px;align-items:center;flex-wrap:wrap}.kpis{margin:20px 0}.cards{background:white;min-width:155px;padding:12px 17px;border:1px solid #d8ded5}.cards strong{font-size:24px;display:block}
.links a{border-radius:100px;background:#e5ece3;padding:2px 10px;font-size:13px}.head{justify-content:space-between}.head .meta{font-size:12px;color:#556d5b}.prompt{background:#f3f6f1;padding:9px 13px;margin:8px 0 12px;border-left:3px solid #88aa92;font-size:17px}
.overview{display:grid;grid-template-columns:minmax(230px,1fr) minmax(300px,2.5fr);gap:15px;margin:14px 0}.overview img{width:100%;max-height:240px;object-fit:contain}
figure{margin:0}figure img{display:block;border-radius:6px}.gallery figure{flex:0 0 140px}.gallery img{max-width:140px;max-height:110px}.empty{color:#874222}.compare{margin-top:13px;display:grid;grid-template-columns:repeat(2,minmax(220px,1fr));gap:10px}.answer{border:1px solid #d8ded5;padding:12px 16px;min-width:0}.new{background:#edf5ee}.old{background:#f3f4f1}.blind{background:#f3f2f7}
.badge{display:inline-block;font-size:12px;border-radius:5px;padding:1px 6px;margin:4px 4px 2px 0;overflow-wrap:anywhere}.ok{background:#dbeadd;color:#234e37}.bad,.warning{color:#913e25}.bad{background:#f6e9e0}.judge{background:white;border:1px solid #b6cec0}
dt{font-size:12px;font-weight:650;color:#556c61;margin-top:5px}dd{margin:0;overflow-wrap:anywhere}dl{margin:3px 0}details{margin:8px 0}summary{cursor:pointer;color:#245744}pre{white-space:pre-wrap;word-break:break-word;background:#f9faf7;border:1px solid #e1e5dd;padding:10px;border-radius:6px;font:13px/1.6 ui-monospace,SFMono-Regular,monospace}.notes{margin-top:14px;background:#fff9df;border:1px solid #e3d69e;padding:12px 15px}.index{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:14px}td,th{border-bottom:1px solid #d2d9cf;padding:6px 9px;text-align:left;vertical-align:top}
@media(max-width:760px){main{padding:14px 12px}article{padding:14px 10px}.overview,.compare{grid-template-columns:1fr}.gallery figure{flex-basis:110px}.gallery img{max-width:110px}}@media print{body{background:white}main{padding:0}nav{display:none}article{break-before:page}}
"""


def render(root):
    manifest=path_at(root,["manifests/cases.jsonl","cases.jsonl"])
    if not manifest:raise FileNotFoundError("No cases.jsonl at run root or manifests/")
    data=rows(manifest)
    if not data:raise ValueError("Empty case manifest")
    if len({key(r) for r in data})!=len(data):raise ValueError("Duplicate case")
    aux=path_at(root,["manifests/cases.audit.jsonl","cases.audit.jsonl","archive.jsonl"])
    arc={key(r):r for r in rows(aux)}
    rv={key(r):r for r in rows(path_at(root,["review.jsonl","reviews.jsonl","manifests/review.jsonl"]))}
    result={(key(r),arm):load_answer(root,r,arm) for r in data for arm in ("new","old","blind")}
    counts=Counter((arm) for (_,arm),rec in result.items() if rec and rec.get("valid") is True)
    cards=[]; idx=[]; nav=[]
    for r in data:
        k=key(r);eid,t=k;item=arc.get(k,{});review=rv.get(k,{})
        rid=f"ep-{eid}-{t}";title=f"{eid} · t{t}";nav.append(f'<a href="#{h(rid)}">{h(title)}</a>')
        facts=r.get("facts",[]);facts=[facts] if isinstance(facts,str) else facts
        ids,paths=r.get("image_steps",[]),r.get("image_paths",[])
        if len(ids)!=len(paths) or not ids or ids[-1]!=t or max(ids)!=t:
            raise ValueError(f"{k} invalid input frame mapping")
        strip=''.join(figure(p,i,j==len(ids)-1,220) for j,(i,p) in enumerate(zip(ids,paths)))
        block1='<aside>'+figure(paths[-1],t,True,360)+'</aside><div>'+data_list([('当前子句',r.get("active_clause")),('子句定位依据',r.get("clause_basis",r.get("clause_reason")))])+('<h5>程序提供的当前及历史事实</h5><ul>'+''.join('<li>'+h(pretty(f))+'</li>' for f in facts)+'</ul>' if facts else '')+'</div>'
        new,old,blind=[result[(k,arm)] for arm in ("new","old","blind")]
        txt='<div class="compare">'+record_panel(new,'新版 · 带已验证事实','new')+record_panel(old,'旧版 · 同帧复跑','old')+'</div>'
        if blind:txt+=detail('同帧视觉对照的首轮输出',record_panel(blind,'同帧视觉对照','blind'))
        original=item.get("archive") or item.get("old_reasoning") or item.get("old_text")
        orig_status=item.get("archive_status",item.get("old_status"))
        arch=memory(original) if original else '<p class="muted">该时刻没有可展示的旧版归档文本，不能用邻帧文本代替。</p>'
        arch+=(data_list([('归档状态',orig_status),('归档错误',item.get("old_error"))]))
        audit=data_list([('哪一步能确定',review.get("timing")),('回退或方向主张',review.get("direction")),('新旧差别',review.get("comparison")),('复核结论',review.get("verdict"))]) if review else '<p class="muted">本节点尚未附加逐条复核意见。</p>'
        detail_audit={'图片帧号':ids,'图片路径':paths,'分组':item.get("group",r.get("case_type")),'原策略此时调用模型':item.get("model_call"),'复核预期（未作为学生输入）':item.get("expected")}
        article=f'<article id="{h(rid)}"><div class="head"><h3>{h(title)}</h3><span class="meta">动作前观察 · {h(item.get("group",r.get("case_type","")))}</span></div>'
        article+='<p lang="en" class="prompt">'+h(r.get("instruction",""))+'</p><div class="overview">'+block1+'</div>'
        article+=detail('展开这一步实际使用的全部图片，末帧为当前', '<div class="gallery">'+strip+'</div>')
        article+=txt+prompt_transcript(new,r)+'<aside class="notes"><h4>逐步复核</h4>'+audit+'</aside>'+detail('旧版原始归档',arch)+detail('服务器输入路径与节点信息',block(detail_audit))+'</article>'
        cards.append(article)
        def status(rec):
            return '未返回' if rec is None else '通过' if rec.get('valid') is True else '未通过'
        parsed=(new or {}).get("parsed") or {}
        judgment=(parsed.get("audit") or {}).get("judgment","") if isinstance(parsed,dict) else ""
        idx.append('<tr><td><a href="#'+h(rid)+'">'+h(title)+'</a></td>'+''.join('<td>'+h(v)+'</td>' for v in [status(old),status(new),judgment,review.get("verdict","待补")])+'</tr>')
    n=len(data)
    kpis=''.join('<div class="cards"><strong>'+h(num)+'</strong>'+h(name)+'</div>' for name,num in [('轨迹',len({key(r)[0] for r in data})),('动作前时刻',n),('新版结构有效',f'{counts["new"]} / {n}'),('旧版复跑结构有效',f'{counts["old"]} / {n}'),('已附复核意见',f'{len(set(rv)&{key(r) for r in data})} / {n}')])
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M")
    return '<!doctype html><html lang="zh-Hans"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>DAgger R2R · 四轨迹新旧批注核查</title><style>'+CSS+'</style><body><main><header class="top"><div id="mast">6010 / GPU 2 &nbsp; · &nbsp; SIMPLEVLN</div><h1>从哪一步能确认走错</h1><p>四条 DAgger R2R 轨迹的 Qwen3.5-27B 首轮批注对比。每个节点展示动作执行前的图像和记录。</p></header>'+findings_box(root)+'<div class="kpis">'+kpis+'</div><p>新版使用程序提取的事实和原始图像。旧版复跑使用相同时刻的图像与指令，沿用旧的写作规则。两者同时改变了提示规则与事实输入，不能把差异全部归因于提示措辞。旧版历史归档另行展示。</p><p>结构有效只表示回答通过指定检查。准确性要结合可见证据、当前子句和实际位移核对。样本为定向挑选，不代表数据集总体。</p><h2>节点索引</h2><div class="index"><table><thead><tr><th>轨迹与帧</th><th>旧版结构</th><th>新版结构</th><th>新版事件判断</th><th>逐条结论</th></tr></thead><tbody>'+''.join(idx)+'</tbody></table></div><h2>同帧检查</h2><nav class="links">'+''.join(nav)+'</nav>'+''.join(cards)+'<footer><small>生成时间为台北时间 '+h(stamp)+'。本页内嵌缩略图，无外部资源请求。</small></footer></main></body></html>'


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--html','--output',type=Path)
    a=p.parse_args();out=a.html or a.run_dir/'comparison.html'
    page=render(a.run_dir)
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile('w',encoding='utf-8',dir=out.parent,delete=False,suffix='.html.tmp') as f:
        f.write(page);temp=Path(f.name)
    temp.replace(out)
    print(f"{out} ({out.stat().st_size} bytes)")


if __name__=="__main__":
    main()
