import argparse,json,os,hashlib,platform,subprocess,time,uuid
from bank import ROOT,BOOK,schedule
from pathlib import Path
from contextlib import nullcontext
from sensors import Monitor

def save(path,obj):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=1),encoding='utf8')
    tmp.replace(path)

def main():
    cfg=json.loads((ROOT/'config.json').read_text())
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['discover','download',*cfg['rounds']])
    p.add_argument('--model',choices=cfg['models'],default='llama')
    p.add_argument('--rounds',type=int)
    p.add_argument('--units',type=int)
    p.add_argument('--replay',type=Path,help='Baseline round directory')
    p.add_argument('--out',type=Path,default=ROOT/'results')
    a=p.parse_args()
    if a.mode!='download':
        from guard import assigned_uuid
        gpu_uuid=assigned_uuid()
    import torch,transformers
    if a.mode!='download' and torch.cuda.device_count()!=1:
        raise RuntimeError('Expected one visible GPU')
    if a.mode=='discover':
        import shutil
        print(platform.platform(),torch.__version__,transformers.__version__,torch.version.cuda)
        print({k:shutil.which(k) for k in ('nsys','ncu','nvidia-smi','sbatch')})
        if torch.cuda.is_available():
            d=torch.cuda.get_device_properties(0)
            print(d,d.uuid)
            print(Monitor(a.out,cfg,gpu_uuid).sample())
        return
    repo=cfg['models'][a.model]
    from huggingface_hub import snapshot_download
    path=snapshot_download(repo,revision=cfg['revisions'].get(a.model,'main'),local_files_only=a.mode!='download',
        allow_patterns=['*.json','*.safetensors','*.model','*.jinja','*.txt','*.tiktoken'])
    print(repo,path,flush=True)
    if a.mode=='download':return
    if not torch.cuda.is_available():raise RuntimeError('Request a CUDA compute node')
    from engine import infer
    cfg['model_key']=a.model
    torch.manual_seed(cfg['seed'])
    dev=torch.cuda.get_device_properties(0)
    cfg['snapshot']=Path(path).name
    cfg['bank_sha']=hashlib.sha256(BOOK.read_bytes()).hexdigest()
    cfg['code_sha']=hashlib.sha256(b''.join((ROOT/f).read_bytes() for f in ['run.py','engine.py','bank.py','sensors.py'])).hexdigest()
    cfg.update(torch=str(torch.__version__),transformers=transformers.__version__,gpu=dev.name)
    base=a.out/a.model/a.mode
    base.mkdir(parents=True,exist_ok=True)
    manifest=base/'config.json'
    if manifest.exists() and json.loads(manifest.read_text())!=cfg:raise ValueError('Changed experiment. Use a new --out')
    save(manifest,cfg)
    session=uuid.uuid4().hex
    meta=dict(host=platform.node(),gpu_uuid=str(dev.uuid),cuda=torch.version.cuda,job=os.getenv('SLURM_JOB_ID'),
              packages=subprocess.check_output([os.sys.executable,'-m','pip','freeze'],text=True).splitlines())
    tok=transformers.AutoTokenizer.from_pretrained(path,local_files_only=True)
    cls=transformers.Gemma3ForConditionalGeneration if a.model=='gemma' else transformers.AutoModelForCausalLM
    t=time.perf_counter()
    model=cls.from_pretrained(path,dtype=getattr(torch,cfg['dtype']),attn_implementation=cfg['attention'],device_map={'':0},local_files_only=True).eval()
    torch.cuda.synchronize()
    meta.update(load_s=time.perf_counter()-t,parameters=sum(x.numel() for x in model.parameters()),model_config=model.config.to_dict())
    save(base/(session+'.json'),meta)
    for i in range(cfg['warmups']):
        infer(model,tok,[dict(role='user',content='Describe how a rainbow forms.')],dict(cfg,max_new_tokens=64),'warm','baseline')
    monitor=Monitor(base,cfg,gpu_uuid) if a.mode in ('pilot','energy') else None
    if monitor:monitor.start()
    try:
        for r in range(1,1+(a.rounds or cfg['rounds'][a.mode])):
            folder=base/f'r{r:03}'
            folder.mkdir(exist_ok=True)
            units=schedule(a.mode,cfg['seed'],r)
            if a.mode=='validate':units=[next(g for g in units if len(g)==5),next(g for g in units if len(g)==1)]
            for pos,g in enumerate(units[:a.units]):
                history=[]
                for q in g:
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
                        row.update(q,request=label,model=repo,mode=a.mode,round=r,position=pos,history=history,chain=g[0]['qid'],replay=ref['request'] if ref else None)
                        save(dest,row)
                    history.append(dict(role='assistant',content=(ref or row)['answer']))
    finally:
        if monitor:monitor.close()
if __name__=='__main__':main()
