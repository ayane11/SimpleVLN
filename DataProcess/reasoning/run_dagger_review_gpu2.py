#!/usr/bin/env python3
"""Run both DAgger splits on the dedicated 6010 GPU 2, isolated from canonical v5.5."""
import argparse, fcntl, hashlib, json, os, signal, socket, subprocess, sys, tempfile, time
from pathlib import Path

CODE=Path(__file__).resolve().parent
BASE=Path('/workspace/VLN/runs/outputs/reasoning')
PREP=BASE/'dagger_qwen35_27b'/'preparation'
MODEL='/data/duyingjie/runs/checkpoints/Qwen3.5-27B'
PORT=22997
UUID='GPU-3bf40a3a-b0df-afe3-7ed5-83c630dabe7a'
def atom(p,d):
    with tempfile.NamedTemporaryFile(mode='w',dir=p.parent,delete=False) as f:
        json.dump(d,f,indent=2);f.write('\n');tmp=f.name
    os.chmod(tmp,0o644);os.replace(tmp,p)
def listening():
    with socket.socket() as s:s.settimeout(0.5);return s.connect_ex(('127.0.0.1',PORT))==0
def ready():
    import urllib.request
    o=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with o.open(f'http://127.0.0.1:{PORT}/v1/models',timeout=2) as resp:return any(x['id']=='qwen35-27b' for x in json.load(resp)['data'])
    except OSError:return False
def stop_own(p):
    if p is None:return
    try:os.killpg(p.pid,signal.SIGTERM)
    except ProcessLookupError:return
    for _ in range(12):
        try:os.killpg(p.pid,0)
        except ProcessLookupError:break
        p.poll();time.sleep(.5)
    try:os.killpg(p.pid,signal.SIGKILL)
    except ProcessLookupError:pass
    try:p.wait(timeout=10)
    except subprocess.TimeoutExpired:pass
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run-dir',type=Path,required=True);ap.add_argument('--workers-per-dataset',type=int,default=3)
    ap.add_argument('--node-scope',choices=['key-events','all-decisions'],default='key-events')
    ap.add_argument('--wait-for-tested-config',action='store_true',help='Warm the GPU while awaiting verified code and config under this run directory')
    a=ap.parse_args();root=a.run_dir.resolve();root.mkdir(parents=True,exist_ok=True);log=root/'logs';log.mkdir(exist_ok=True)
    lock=(root/'.controller.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    os.umask(0o022)
    assert 1<=a.workers_per_dataset<=8
    env=dict(os.environ,CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES='2',PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',TOKENIZERS_PARALLELISM='false',TRANSFORMERS_OFFLINE='1',HF_HUB_OFFLINE='1',VLLM_NO_USAGE_STATS='1')
    s=dict(host='6010',controller_pid=os.getpid(),node_scope=a.node_scope,server_url=f'http://127.0.0.1:{PORT}/v1',gpu_index=2,gpu_uuid=UUID,started_epoch=time.time(),workers={},service_pid=None)
    def status(phase,**kw):s.update(phase=phase,updated_epoch=time.time(),**kw);atom(root/'run_status.json',s)
    def interrupted(*_):raise InterruptedError('controller was asked to stop')
    for sig in [signal.SIGTERM,signal.SIGINT]:signal.signal(sig,interrupted)
    srv=None;jobs={};finished=set()
    def launch(argv,name,child_env):
        with (log/name).open('ab') as f:
            print(f'launching {name} at {time.time():.3f}',flush=True)
            return subprocess.Popen(argv,stdin=subprocess.DEVNULL,stdout=f,stderr=f,cwd=CODE,env=child_env,start_new_session=True)
    try:
        status('preflight')
        gpu,mem=subprocess.check_output(['nvidia-smi','-i','2','--query-gpu=uuid,memory.used','--format=csv,noheader,nounits'],text=True).strip().split(',')
        if gpu.strip()!=UUID or int(mem.strip())>=1024 or listening():raise RuntimeError('GPU2 unavailable or dedicated port already in use; existing processes were left untouched')
        # CUDA-visible device zero must really be physical GPU 2 before allocating the model.
        subprocess.run([sys.executable,'-B','-c','import torch; assert torch.cuda.device_count()==1 and str(torch.cuda.get_device_properties(0).uuid).lower().endswith("'+UUID[4:]+'")'],env=env,check=True,timeout=50)
        cmd=[sys.executable,'-B','-m','vllm.entrypoints.openai.api_server','--model',MODEL,'--served-model-name','qwen35-27b','--tensor-parallel-size','1','--gpu-memory-utilization','.91','--max-model-len','32768','--max-num-seqs','6','--max-num-batched-tokens','8192','--limit-mm-per-prompt','{"image":16,"video":0}','--mm-processor-kwargs','{"max_pixels":262144}','--skip-mm-profiling','--enforce-eager','--no-enable-prefix-caching','--host','127.0.0.1','--port',str(PORT)]
        srv=launch(cmd,'gpu2_vllm.log',env);s['service_pid']=srv.pid;status('loading_model',service_command=cmd)
        end=time.monotonic()+1200
        while not ready():
            if srv.poll() is not None:raise RuntimeError('GPU 2 service exited while loading')
            if time.monotonic()>end:raise TimeoutError('model startup timed out')
            time.sleep(3)
        status('waiting_for_validated_runner')
        release=root/'launch_config.json'
        if a.wait_for_tested_config:
            end=time.monotonic()+1800
            while not release.is_file():
                if srv.poll() is not None or time.monotonic()>end:raise RuntimeError('no validated launch config arrived, releasing own service')
                time.sleep(2)
        cfg=json.loads(release.read_text()) if release.is_file() else {'node_scope':a.node_scope,'workers_per_dataset':a.workers_per_dataset}
        scope=cfg['node_scope'];assert scope in ('key-events','all-decisions')
        s['node_scope']=scope
        for file,h in cfg.get('code_sha256',{}).items():
            assert Path(file).name==file and hashlib.sha256((CODE/file).read_bytes()).hexdigest()==h,'code changed since validation '+file
        legacy='dagger_review_teacher.py' in cfg.get('code_sha256',{}) and 'dagger_binary_teacher.py' not in cfg.get('code_sha256',{})
        runner=CODE/('dagger_review_teacher.py' if legacy else 'dagger_binary_teacher.py')
        s['entrypoint']=runner.name
        for split in ('r2r','rxr'):
            dataset='dagger_'+split;gd=root/'generation'/dataset
            cmd=[sys.executable,'-B',str(runner),'--dataset',dataset,'--prep-dir',str(PREP/dataset),'--image-root','/data/vln/images/dagger/'+split,'--output-dir',str(gd),'--base-url',s['server_url'],'--workers',str(cfg.get('workers_per_dataset',a.workers_per_dataset)),'--node-scope',scope]+cfg.get('extra_args',[])
            job=launch(cmd,dataset+'.log',env);jobs[dataset]=job;s['workers'][dataset]={'pid':job.pid,'command':cmd,'returncode':None}
        status('running')
        while len(finished)<len(jobs):
            for ds,p in jobs.items():
                if ds in finished:continue
                rc=p.poll()
                if rc is None:continue
                s['workers'][ds]['returncode']=rc;finished.add(ds);status('running')
            if srv.poll() is not None and len(finished)<len(jobs):raise RuntimeError('model service ended before both workers completed')
            if len(finished)<len(jobs):time.sleep(4)
        if any(j.returncode!=0 for j in jobs.values()):raise RuntimeError('one or more dataset workers returned nonzero; see dataset logs')
        status('completed')
    except BaseException as e:
        status('stopped' if isinstance(e,InterruptedError) else 'failed',error=repr(e));raise
    finally:
        for j in jobs.values():
            if j.poll() is None:stop_own(j)
        stop_own(srv)
        s['service_released']=True;s['updated_epoch']=time.time();atom(root/'run_status.json',s)
if __name__=='__main__':main()
