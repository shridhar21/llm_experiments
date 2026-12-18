import torch,re
from sensors import now,energy_fields
from contextlib import contextmanager

class Trace:
    def __init__(self,gpu,detail):
        self.gpu,self.detail=gpu,detail
        self.rows=[]
        self.stack=[]
        self.tokens=[]
        self.prompt=True
    def mark(self,name):
        if self.detail:
            if self.gpu:torch.cuda.nvtx.range_push(name)
            ctx=torch.profiler.record_function(name)
            ctx.__enter__()
        else:ctx=None
        ev=torch.cuda.Event(enable_timing=True) if self.gpu else None
        if ev:ev.record()
        self.stack.append((name,ctx,ev,now()))
    def finish(self):
        end=now()
        name,ctx,ev,start=self.stack.pop()
        last=None
        if ev:
            last=torch.cuda.Event(enable_timing=True)
            last.record()
        if ctx:ctx.__exit__(None,None,None)
        if self.detail and self.gpu:torch.cuda.nvtx.range_pop()
        self.rows.append((dict(phase=name,start_ns=start,end_ns=end,host_ms=(end-start)/1e6),ev,last))
    @contextmanager
    def phase(self,name):
        self.mark(name)
        try:yield
        finally:self.finish()
    def put(self,x):
        if self.prompt:self.prompt=False
        else:self.tokens.append((now(),x.item()))
    def end(self):pass
    def results(self):
        return [dict(row,gpu_ms=a.elapsed_time(b) if a else None) for row,a,b in self.rows]

@torch.inference_mode()
def infer(model,tok,history,cfg,key,mode,monitor=None):
    gpu=model.device.type=='cuda'
    trace=Trace(gpu,mode in ('torch','nsys','ncu'))
    if gpu:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    if monitor:monitor.job=key
    a=monitor.energy() if monitor else None
    start=now()
    with trace.phase('template'):
        text=tok.apply_chat_template(history,tokenize=False,add_generation_prompt=True,enable_thinking=cfg['thinking'])
    with trace.phase('tokenize'):
        cpu=tok(text,return_tensors='pt',add_special_tokens=False)
    n=cpu.input_ids.shape[-1]
    limit=getattr(getattr(model.config,'text_config',model.config),'max_position_embeddings',None)
    if limit and n+cfg['max_new_tokens']>limit:raise ValueError('Context budget exceeded: '+key)
    with trace.phase('H2D'):
        inputs={k:v.to(model.device) for k,v in cpu.items() if k in ('input_ids','attention_mask')}
    steps=[]
    def pre(m,args,kwargs):
        trace.mark('prefill' if not steps else 'decode')
    def post(m,args,out):
        trace.finish()
        cache=getattr(out,'past_key_values',None)
        layers=getattr(cache,'layers',[])
        size=sum(t.numel()*t.element_size() for layer in layers for t in
                 (getattr(layer,'keys',None),getattr(layer,'values',None)) if isinstance(t,torch.Tensor)) if trace.detail else 0
        steps.append(size or None)
    hooks=[model.register_forward_pre_hook(pre,with_kwargs=True),model.register_forward_hook(post)]
    opts=dict(do_sample=False,num_beams=1,use_cache=True,max_new_tokens=cfg['max_new_tokens'],
              return_dict_in_generate=False,pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    try:
        result=model.generate(**inputs,**opts,streamer=trace)
    finally:
        for h in hooks:h.remove()
    with trace.phase('D2H_final'):
        ids=result[0,n:].tolist()
    with trace.phase('detokenize'):
        answer=tok.decode(ids,skip_special_tokens=True)
    if gpu:torch.cuda.synchronize()
    end=now()
    b=monitor.energy() if monitor else None
    if monitor:monitor.job=None
    peak=torch.cuda.max_memory_allocated() if gpu else None
    if ids!=[x[1] for x in trace.tokens] or len(ids)!=len(steps):raise RuntimeError('Unexpected generation trace')
    if mode=='validate':
        ref=model.generate(**inputs,**opts)
        if not torch.equal(ref,result):raise RuntimeError('Reference generation differs')
    rows=trace.results()
    forwards=[r for r in rows if r['phase'] in ('prefill','decode')]
    tokens=[dict(index=i+1,id=v,t_ns=t,context=n+i,gap_ms=(t-trace.tokens[i-1][0])/1e6 if i else None,
                 kv_tensor_bytes=steps[i],forward_ms=forwards[i]['gpu_ms']) for i,(t,v) in enumerate(trace.tokens)]
    ttft=(tokens[0]['t_ns']-start)/1e6
    tpot=(tokens[-1]['t_ns']-tokens[0]['t_ns'])/1e6/(len(ids)-1) if len(ids)>1 else None
    pf=forwards[0]['gpu_ms']
    dec=sum(r['gpu_ms'] or 0 for r in forwards[1:])
    visible=thinking=first=None
    if cfg.get('model_key') in ('smol','qwen'):
        boundary=tok.convert_tokens_to_ids('</think>')
        if boundary is not None and boundary!=tok.unk_token_id and boundary in ids:
            split=ids.index(boundary)
            thinking=split
            visible=sum(v not in tok.all_special_ids for v in ids[split+1:])
            first=next(((t['t_ns']-start)/1e6 for t in tokens[split+1:] if t['id'] not in tok.all_special_ids and tok.decode([t['id']]).strip()),None)
    else:
        visible=sum(v not in tok.all_special_ids for v in ids)
        first=next(((t['t_ns']-start)/1e6 for t in tokens if t['id'] not in tok.all_special_ids and tok.decode([t['id']]).strip()),None)
    return dict(start_ns=start,end_ns=end,latency_ms=(end-start)/1e6,ttft_ms=ttft,tpot_ms=tpot,
        isl=n,uncached=n,cached=0,osl=len(ids),visible=visible,thinking_segment=thinking,first_visible_ms=first,
        prefill_ms=pf,decode_ms=dec if gpu else None,prefill_tps=n*1000/pf if pf else None,
        decode_tps=(len(ids)-1)*1000/dec if dec else None,peak_allocated=peak,
        peak_reserved=torch.cuda.max_memory_reserved() if gpu else None,
        at_cap=len(ids)==cfg['max_new_tokens'],prompt=text,input_ids=cpu.input_ids[0].tolist(),
        answer=answer,tokens=tokens,phases=rows,**energy_fields(a,b,(end-start)/1e9,
        monitor.idle_w if monitor else None,cfg['carbon_g_per_kwh']))
