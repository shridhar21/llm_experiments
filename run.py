import argparse,json,os,hashlib,platform,subprocess,time,uuid
from bank import ROOT,BOOK,schedule
from pathlib import Path
from contextlib import nullcontext
from sensors import Monitor

def save(path,obj):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=1),encoding='utf8')
    tmp.replace(path)

def batches(cfg, mode, rounds, selected):
    # Keep independent histories for every repetition of a multi-turn chain.
    if mode in ('baseline','energy'):
        for pos,group in enumerate(g for g in schedule(mode,cfg['seed'],1) if g[0]['qid'] in selected):
            histories=[[] for _ in range(rounds)]
            for question in group:
                yield [(r,pos,group,question,h) for r,h in enumerate(histories,1)]
    else:
        for r in range(1,rounds+1):
            for pos,group in enumerate(g for g in schedule(mode,cfg['seed'],r) if g[0]['qid'] in selected):
                history=[]
                for question in group:
                    yield [(r,pos,group,question,history)]


def record_group(base,monitor,pending):
    samples=monitor.flush()
    if not pending:
        return
    rows=[row for _,row in pending]
    first,last=rows[0],rows[-1]
    start,end=first['start_ns'],last['end_ns']
    def endpoint(row,side,edge):
        return dict(t_ns=row[side+'_ns'],power_mw=row[side+'_mw'],
                    counter_ns=row['counter_'+edge+'_ns'],energy_mj=row[edge+'_mj'])
    points=[endpoint(first,'before','start')]
    points.extend(x for x in samples if start<x['t_ns']<end)
    points.append(endpoint(last,'after','end'))
    result=monitor.window(points,start,end)
    result.update(requests=[x['request'] for x in rows],qid=first['qid'],model=first['model'],
                  start_ns=start,end_ns=end,n=len(rows),gap_ms=(end-start)/1e6-sum(x['latency_ms'] for x in rows),
                  same_tokens=all(x['input_ids']==first['input_ids'] and
                                  [t['id'] for t in x['tokens']]==[t['id'] for t in first['tokens']] for x in rows))
    for name in ('gpu_j','integrated_gpu_j'):
        result['mean_'+name]=result[name]/len(rows) if result['same_tokens'] and result[name] is not None else None
    folder=base/'groups'
    folder.mkdir(exist_ok=True)
    save(folder/(monitor.session+'_'+first['qid']+'.json'),result)


def main():
    cfg=json.loads((ROOT/'config.json').read_text())
    p=argparse.ArgumentParser()
    p.add_argument('mode',nargs='?',default='all',choices=['all','discover','download',*cfg['rounds']])
    p.add_argument('--model',choices=cfg['models'],default='qwen')
    p.add_argument('--rounds',type=int)
    p.add_argument('--device',choices=['auto','cuda','cpu','mps'],default='auto')
    p.add_argument('--dtype', choices=['float32','bfloat16','float16'])
    p.add_argument('--replay',type=Path,help='Baseline round directory')
    p.add_argument('--out',type=Path,default=ROOT/'results')
    a=p.parse_args()
    import torch
    from devices import configure, sync
    gpu_uuid=configure(torch,cfg,a.device,a.dtype)
    if a.mode=='discover':
        monitor=Monitor(a.out,cfg,gpu_uuid)
        try:
            print(json.dumps(dict(config=cfg,sample=monitor.sample(),sensors=monitor.meta),indent=2))
        finally:
            monitor.shutdown()
        return
    if a.mode=='all':
        a.out.mkdir(parents=True,exist_ok=True)
        args=['--model',a.model,'--device',cfg['device'],'--dtype',cfg['dtype'],'--out',str(a.out.resolve())]
        def launch(mode):
            subprocess.run([os.sys.executable,str(ROOT/'run.py'),mode,*args],check=True)
        launch('discover')
        launch('download')
        launch('baseline')
        launch('energy')
        report=[os.sys.executable,str(ROOT/'report.py'),str(a.out)]
        subprocess.run(report,check=True)
        import importlib.util
        if importlib.util.find_spec('deepspeed') is None:
            save(a.out/'profiling.json',dict(status='unavailable',reason='DeepSpeed package missing'))
            print('DeepSpeed unavailable. Baseline and energy exported. See README.md for the profiling pass.')
            return
        try:
            launch('deepspeed')
        except subprocess.CalledProcessError as error:
            save(a.out/'profiling.json',dict(status='failed',exit_code=error.returncode))
            print('DeepSpeed incomplete. See traceback above. Retry with python run.py deepspeed.')
            raise SystemExit(error.returncode)
        save(a.out/'profiling.json',dict(status='complete'))
        subprocess.run(report,check=True)
        return
    import transformers
    repo=cfg['models'][a.model]
    from huggingface_hub import snapshot_download
    path=snapshot_download(repo,revision=cfg['revisions'].get(a.model,'main'),local_files_only=a.mode!='download',
        allow_patterns=['*.json','*.safetensors','*.model','*.jinja','*.txt','*.tiktoken'])
    print(repo,path,flush=True)
    if a.mode=='download':return

    from engine import infer
    fixed=schedule('energy',cfg['seed'],1)
    size=cfg['question_count']
    chains=[g for g in fixed if len(g)==5]
    singles=[g for g in fixed if len(g)==1]
    count=max(int(size>=5),(size-len(singles)+4)//5)
    selected={g[0]['qid'] for g in chains[:count]+singles[:size-count*5]}
    if size<1 or sum(len(g) for g in fixed if g[0]['qid'] in selected)!=size:
        raise ValueError('Select 1 to 160 questions')
    if a.rounds is not None and a.rounds<1:
        raise ValueError('Expected at least one round')
    cfg['model_key']=a.model
    torch.manual_seed(cfg['seed'])

    cfg['snapshot']=Path(path).name
    cfg['bank_sha']=hashlib.sha256(BOOK.read_bytes()).hexdigest()
    cfg['code_sha']=hashlib.sha256(b''.join((ROOT/f).read_bytes() for f in ['run.py','engine.py','bank.py','sensors.py','devices.py','meters.py','host.py','flops.py','memory_telemetry.py','run_memory.py','run_lifecycle.py','lifecycle_metrics.py','apple_energy.py'])).hexdigest()
    cfg.update(torch=str(torch.__version__),transformers=transformers.__version__)
    base=a.out/a.model/a.mode
    base.mkdir(parents=True,exist_ok=True)
    manifest=base/'config.json'
    if manifest.exists() and json.loads(manifest.read_text())!=cfg:raise ValueError('Changed experiment. Use a new --out')
    for other in base.parent.glob('*/config.json'):
        if json.loads(other.read_text())!=cfg:
            raise ValueError('Different experiment settings. Use a new --out folder.')
    save(manifest,cfg)
    session=uuid.uuid4().hex
    meta=dict(host=platform.node(),gpu_uuid=gpu_uuid,cuda=torch.version.cuda,job=os.getenv('SLURM_JOB_ID'),
              packages=subprocess.check_output([os.sys.executable,'-m','pip','freeze'],text=True).splitlines())
    tok=transformers.AutoTokenizer.from_pretrained(path,local_files_only=True)
    cls=transformers.Gemma3ForConditionalGeneration if a.model=='gemma' else transformers.AutoModelForCausalLM
    t=time.perf_counter()
    model=cls.from_pretrained(path,dtype=getattr(torch,cfg['dtype']),attn_implementation=cfg['attention'],device_map={'':cfg['device']},local_files_only=True).eval()
    sync(torch,cfg['device'])
    meta.update(load_s=time.perf_counter()-t,parameters=sum(x.numel() for x in model.parameters()),model_config=model.config.to_dict())
    save(base/(session+'.json'),meta)
    monitor=Monitor(base,cfg,gpu_uuid) if a.mode=='energy' else None
    if monitor:
        if platform.system() == 'Darwin' and (not monitor.meter or not monitor.meter.read()):
            diagnostics=json.dumps(monitor.meta)
            monitor.shutdown()
            raise RuntimeError('Apple energy meter unavailable; run sudo -v and discover first: '+diagnostics)
        monitor.start(session)
    try:
        for i in range(cfg['warmups']):
            infer(model,tok,[dict(role='user',content='Describe how a rainbow forms.')],
                  dict(cfg,max_new_tokens=64),'warm','baseline')
        if a.mode=='deepspeed':
            infer(model,tok,[dict(role='user',content='Count to three.')],
                  dict(cfg,max_new_tokens=3),'profile_check','deepspeed')
        if monitor:
            monitor.calibrate()
            meta['sensors']=monitor.meta
            save(base/(session+'.json'),meta)
        for batch in batches(cfg,a.mode,a.rounds or cfg['rounds'][a.mode],selected):
            pending=[]
            for r,pos,g,q,history in batch:
                folder=base/f'r{r:03}'
                folder.mkdir(exist_ok=True)
                key=q['qid']
                dest=folder/(key+'.json')
                history.append(dict(role='user',content=q['question']))
                ref=json.loads((a.replay/(key+'.json')).read_text(encoding='utf8')) if a.replay else None
                if ref and ref['model']!=repo:raise ValueError('Replay model mismatch')
                if dest.exists():
                    row=json.loads(dest.read_text(encoding='utf8'))
                    if row['history']!=history:raise ValueError('Resume context mismatch')
                else:
                    label=f'{session}/{r}/{key}'
                    prof=torch.profiler.profile(record_shapes=True,profile_memory=True,with_flops=True) if a.mode=='torch' else nullcontext()
                    print(label,flush=True)
                    nvtx=torch.cuda.nvtx.range(label) if a.mode in ('nsys','ncu') else nullcontext()
                    with prof as pr,nvtx:
                        row=infer(model,tok,history,cfg,label,a.mode,monitor)
                    if ref and row['input_ids']!=ref['input_ids']:raise ValueError('Replay tokens differ')
                    if pr:
                        pr.export_chrome_trace(str(dest.with_suffix('.trace.json.gz')))
                        save(dest.with_suffix('.ops.json'),[dict(name=x.key,count=x.count,cpu_us=x.cpu_time_total,device_us=x.device_time_total,flops=x.flops) for x in pr.key_averages()])
                    row.update(q,backend=cfg['device'],dtype=cfg['dtype'],system=platform.system(),request=label,model=repo,mode=a.mode,round=r,position=pos,history=list(history),chain=g[0]['qid'],replay=ref['request'] if ref else None)
                    pending.append((dest,row))
                history.append(dict(role='assistant',content=(ref or row)['answer']))
            if monitor:
                record_group(base,monitor,pending)
            for dest,row in pending:
                save(dest,row)
        if monitor:
            monitor.idle('idle_after')
            save(base/(session+'.json'),meta)
    finally:
        if monitor:monitor.close()
if __name__=='__main__':main()

