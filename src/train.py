"""Local causal LM training, no upload. See README for exact recipes.
All inputs are flat uint16 arrays. Evaluation uses the original validation file.
"""
from pathlib import Path
from dataclasses import asdict
import argparse,json,os,time,math,sys,platform,copy
import numpy as np
import torch
import torch.nn.functional as F
from model import Config,LanguageModel,native_state,load

def parser():
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('--data',default='data/clean.npy')
    p.add_argument('--val',default='data/valid_sample.npy')
    p.add_argument('--out',default='runs')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--batch',type=int,default=32)
    p.add_argument('--micro-batch',type=int,default=0,help='Accumulate gradients over equally sized pieces of a batch')
    p.add_argument('--val-budget',type=int,default=4096,help='Maximum validation input tokens per forward pass')
    p.add_argument('--memory-fraction',type=float,default=0.,help='Optional CUDA allocator fraction for this process only')
    p.add_argument('--pack',type=int,default=0,help='Sample longer common blocks, then reshape inputs and labels separately')
    p.add_argument('--steps',type=int,default=4000)
    p.add_argument('--warm',type=int,default=200)
    p.add_argument('--lr',type=float,default=.0015)
    p.add_argument('--minfrac',type=float,default=.1)
    p.add_argument('--plateau',type=float,default=0.)
    p.add_argument('--wd',type=float,default=.1)
    p.add_argument('--b1',type=float,default=.9)
    p.add_argument('--b2',type=float,default=.95)
    p.add_argument('--clip',type=float,default=1.)
    p.add_argument('--every',type=int,default=500)
    p.add_argument('--print-every',type=int,default=100)
    p.add_argument('--quick',type=int,default=65536,help='Targets for interim validation only, 0 for full')
    p.add_argument('--monitor-64',action='store_true',help='Also track the fixed 64-token score while training')
    p.add_argument('--snapshot-ema',action='store_true',help='Store EMA snapshots instead of raw snapshots when available')
    p.add_argument('--save-every',type=int,default=0)
    p.add_argument('--snapshots',type=int,nargs='*',default=[])
    p.add_argument('--resume',action='store_true')
    p.add_argument('--init-from',type=str)
    p.add_argument('--teacher',type=str,help='Frozen teacher checkpoint, used exclusively on the training stream')
    p.add_argument('--kd',type=float,default=0.,help='Teacher probability fraction in the target (temperature 1)')
    p.add_argument('--eager',action='store_true')
    p.add_argument('--kernels',action='store_true')
    p.add_argument('--no-amp',action='store_true')
    p.add_argument('--head-mult',type=float,default=1.)
    p.add_argument('--muon',type=float,default=0.,help='Peak Muon LR for hidden matrices, zero for all AdamW')
    p.add_argument('--ns-steps',type=int,default=5)
    p.add_argument('--muon-wd',type=float,default=.01)
    p.add_argument('--emb-mult',type=float,default=1.)
    p.add_argument('--ema',type=float,default=0.)
    p.add_argument('--ema-every',type=int,default=10)
    p.add_argument('--device',type=str,default='cuda')
    p.add_argument('--limit',type=int,default=0)
    for k,v in asdict(Config()).items():
        name='--'+k.replace('_','-')
        if isinstance(v,bool): p.add_argument(name,action='store_true',default=v)
        else: p.add_argument(name,type=type(v),default=v)
    return p

def scalar_lr(i,a):
    if i<a.warm:
        return a.lr*i/a.warm
    flat=max(a.warm,int(a.steps*a.plateau))
    if i<=flat: return a.lr
    progress=min(1.,(i-flat)/(a.steps-flat))
    return a.lr*(a.minfrac+(1-a.minfrac)*(1+math.cos(math.pi*progress))*.5)

class Batches:
    """Shuffle non-overlapping target blocks; randomize first offset on each pass.
    Block order and epoch boundaries depend only on step and seed. No validation input.
    """
    def __init__(self,path,seed,b,t,limit=0):
        self.data=np.load(path,mmap_mode='r',allow_pickle=False)
        if limit: self.data=self.data[:limit]
        assert self.data.ndim==1 and self.data.dtype==np.uint16
        self.b=b
        self.t=t
        self.epoch=-1
        self.seed=seed
        self.n=((len(self.data)-1)//t-1)//b
        self.offsets=np.arange(t+1,dtype=np.int64)
        assert self.n>0
    def get(self,i):
        epoch,idx=divmod(i,self.n)
        if self.epoch!=epoch:
            g=np.random.default_rng(self.seed+epoch*10007)
            shift=g.integers(self.t)
            self.starts=g.permutation(self.n*self.b).reshape(-1,self.b)*self.t+shift
            self.epoch=epoch
        # Numpy advanced indexing returns an independent, contiguous CPU copy.
        return torch.from_numpy(self.data[self.starts[idx,:,None]+self.offsets].astype('int64'))

@torch.inference_mode()
def validate(net,series,t,amp=True,budget=4096):
    was_training=net.training
    old=net.kernels
    net.kernels=None
    net.eval()
    n=series.numel()-1
    padded=F.pad(series,(0,(-n)%t))
    xs,ys=padded[:-1].view(-1,t),padded[1:].view(-1,t)
    vals=[]
    b=max(1,budget//t)
    with torch.autocast(device_type=series.device.type,dtype=torch.bfloat16,enabled=amp):
        for x,y in zip(xs.split(b),ys.split(b)):
            logits=net(x).flatten(0,1)
            vals.append(F.cross_entropy(logits.float(),y.flatten(),reduction='none'))
            del logits
    val=torch.cat(vals)[:n].double().mean().item()
    net.train(was_training)
    net.kernels=old
    return val

def write_pt(obj,path):
    tmp=path.with_suffix('.tmp')
    torch.save(obj,tmp)
    os.replace(tmp,path)

def train(a):
    start=time.perf_counter()
    c=Config(**{k:getattr(a,k) for k in asdict(Config())})
    d=torch.device(a.device)
    gpu=d.type=='cuda'
    amp=gpu and not a.no_amp
    graph=gpu and not a.eager
    assert c.vocab in (10000,257) and c.length>=64
    if c.vocab==257:
        assert str(a.data).endswith('_bytes.npy') and str(a.val).endswith('_bytes.npy')
    out=Path(a.out)/a.name
    out.mkdir(parents=True,exist_ok=True)
    pause_file=Path(a.out)/'PAUSE'
    if pause_file.is_file():
        raise SystemExit('Training paused. Move the PAUSE file out of the runs folder to continue.')
    if (out/'done.json').exists() or ((out/'metrics.jsonl').exists() and not a.resume):
        raise FileExistsError(f'Use a fresh run name or --resume for unfinished run: {out}')
    torch.set_num_threads(3)
    micro=a.micro_batch or a.batch
    assert 1<=micro<=a.batch and a.batch%micro==0
    parts=a.batch//micro
    assert a.val_budget>=c.length and 0<=a.memory_fraction<=1
    torch.manual_seed(a.seed)
    if gpu:
        if d.index is not None:torch.cuda.set_device(d.index)
        if a.memory_fraction: torch.cuda.set_per_process_memory_fraction(float(a.memory_fraction),torch.cuda.current_device())
        torch.cuda.manual_seed_all(a.seed)
        torch.backends.cuda.matmul.allow_tf32=False
    np.random.seed(a.seed)
    tokens=a.batch*c.length
    pack=a.pack or c.length
    assert pack%c.length==0 and tokens%pack==0
    data=Batches(a.data,a.seed,tokens//pack,pack,a.limit)
    # Kernels access the target index directly. Reject invalid IDs before
    # uploading any training batch.
    if data.data.max()>=c.vocab: raise ValueError('Training tokens exceed vocabulary')
    val=torch.from_numpy(np.load(a.val).astype('int64')).to(d)
    net=LanguageModel(c)
    if a.init_from:
        ck=torch.load(a.init_from,map_location='cpu',weights_only=True)
        net.load_state_dict(native_state(ck),strict=True)
        del ck
    net=net.to(d).train()
    params=list(net.parameters())
    total_params=sum(p.numel() for p in params)
    ema=None
    if a.ema>0:
        ema=copy.deepcopy(net).eval().requires_grad_(False)
    kernels=None
    if a.kernels:
        assert amp
        import fast_ops
        kernels=fast_ops.Kernels(c)
        net.kernels=kernels
    if bool(a.teacher)!=(0.<a.kd<=1.) or not 0.<=a.kd<=1.:
        raise ValueError('Set --teacher and --kd in (0,1] together')
    teacher=None
    if a.teacher:
        teacher=load(a.teacher,d).requires_grad_(False).eval()
        assert c.vocab==teacher.c.vocab and c.length<=teacher.c.length
        if kernels is not None:teacher.kernels=fast_ops.Kernels(teacher.c)
    groups={}
    matrices=[]
    for name,param in net.named_parameters():
        if a.muon and param.ndim==2 and name.startswith('blocks.'):
            matrices.append(param)
            continue
        decay=a.wd if param.ndim>1 else 0.
        rate=a.emb_mult if name.startswith(('embed.','big.')) else a.head_mult if name.startswith('head.') else 1.
        groups.setdefault((decay,rate),[]).append(param)
    rates={r:torch.tensor(a.lr*r,device=d,dtype=torch.float32) for _,r in groups}
    matrix_opt=None
    if matrices:
        from matrix_opt import MatrixOpt
        mrate=torch.tensor(a.muon,device=d)
        matrix_opt=MatrixOpt(matrices,mrate,steps=a.ns_steps,wd=a.muon_wd)
    opt=torch.optim.AdamW([dict(params=ps,lr=rates[r],weight_decay=decay) for (decay,r),ps in groups.items()],
                         lr=a.lr,betas=(a.b1,a.b2),fused=gpu,capturable=graph)
    step0=0
    best=float('inf')
    if a.resume:
        ck=torch.load(out/'resume.pt',map_location='cpu',weights_only=True)
        assert ck['config']==asdict(c)
        net.load_state_dict(ck['model'])
        opt.load_state_dict(ck['optimizer'])
        if matrix_opt: matrix_opt.load_state_dict(ck['muon'])
        if ema is not None: ema.load_state_dict(ck['ema'])
        step0=ck['step']
        best=ck['best']
        if gpu: torch.cuda.set_rng_state(ck['rng'])
        for group,(_,r) in zip(opt.param_groups,groups):
            group['lr']=rates[r]
        del ck
    meta={'options':vars(a),'config':asdict(c),'params':total_params,'tokens_per_step':tokens,
        'train_size':len(data.data),'steps_per_epoch':data.n,'val_size':len(val),'python':platform.python_version(),
        'torch':str(torch.__version__),'cuda':torch.version.cuda,'device':torch.cuda.get_device_name() if gpu else 'cpu',
        'started':time.strftime('%Y-%m-%d %H:%M:%S')}
    if not a.resume: (out/'config.json').write_text(json.dumps(meta,indent=2))
    print('start',a.name,'params',total_params,'steps',a.steps,'tokens/step',tokens,'steps per epoch',data.n,flush=True)
    static=torch.empty((tokens//pack,pack+1),device=d,dtype=torch.long)
    stats=torch.zeros(2,device=d,dtype=torch.float32)
    def partial_backward(x,target):
        with torch.autocast(device_type=d.type,dtype=torch.bfloat16,enabled=amp,cache_enabled=False):
            with torch.no_grad():
                hint=teacher(x).view(-1,c.vocab) if teacher is not None else None
            logits=net(x).view(-1,c.vocab)
            y=target.reshape(-1)
            if kernels is None:
                z=logits.float()
                loss=F.cross_entropy(z,y)
                objective=loss
                if hint is not None:
                    soft=F.softmax(hint.float(),dim=-1)
                    objective=(1.-a.kd)*loss+a.kd*F.cross_entropy(z,soft)
            else:
                loss,grad=kernels.loss_grad(logits.detach(),y,hint,a.kd)
        if parts!=1:
            loss=loss/parts
            if kernels is not None: grad.div_(parts)
        if kernels is None: (objective/parts).backward()
        else: logits.backward(grad)
        stats[0].add_(loss.detach())
    def update():
        opt.zero_grad(set_to_none=True)
        if matrix_opt: matrix_opt.zero_grad()
        xs=static[:,:-1].reshape(a.batch,c.length)
        ys=static[:,1:].reshape(a.batch,c.length)
        if parts==1:partial_backward(xs,ys)
        else:
            for x,y in zip(xs.split(micro),ys.split(micro)):
                partial_backward(x,y)
        norm=torch.nn.utils.clip_grad_norm_(params,a.clip,foreach=gpu)
        opt.step()
        if matrix_opt: matrix_opt.step()
        stats[1].add_(norm.detach())
    def state(m,i):
        return {'config':asdict(c),'model':m.state_dict(),'step':i,'name':a.name}
    log=(out/'metrics.jsonl').open('a' if a.resume else 'w',encoding='utf-8')
    if graph:
        capt=torch.cuda.CUDAGraph()
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        torch.cuda.set_stream(stream)
    last=time.perf_counter()
    tick=last
    prev=step0
    for i in range(step0+1,a.steps+1):
        static.copy_(data.get(i-1),non_blocking=True)
        lr=scalar_lr(i,a)
        for r,tensor in rates.items(): tensor.fill_(lr*r)
        if matrix_opt: mrate.fill_(lr*a.muon/a.lr)
        if graph and i-step0>=5:
            if i-step0==5:
                torch.cuda.synchronize()
                opt.zero_grad(set_to_none=True)
                with torch.cuda.graph(capt,stream=stream):
                    update()
            capt.replay()
        else:
            update()
        if ema is not None and (i%a.ema_every==0 or i==a.steps):
            with torch.no_grad():
                torch._foreach_lerp_(list(ema.parameters()),params,1.-a.ema if i>a.ema_every else 1.)
        check=(i%a.every==0 or i==a.steps)
        if i%a.print_every==0 or check or i-step0 in (1,10,50):
            train_loss,norm=(stats/(i-prev)).tolist()
            stats.zero_()
            now=time.perf_counter()
            speed=(i-prev)*tokens/max(now-tick,1e-8)
            prev=i
            if not (math.isfinite(train_loss) and math.isfinite(norm)):
                raise ArithmeticError(f'Unstable training at {i}: {train_loss}, {norm}')
            row={'step':i,'tokens':tokens*i,'train':train_loss,'grad_norm':norm,'lr':lr,'tok_s':round(speed,1),
                'seconds':now-start,'epoch':data.epoch,'max_mem_MB':round(torch.cuda.max_memory_allocated()/1e6,1) if gpu else 0,
                'reserved_MiB':round(torch.cuda.max_memory_reserved()/2**20,1) if gpu else 0,
                'free_MiB':int(torch.cuda.mem_get_info(d)[0]//2**20) if gpu else 0}
            if check:
                sub=val[:a.quick+1] if a.quick else val
                for tag,m in [('raw',net),('ema',ema)]:
                    if m is None: continue
                    v=validate(m,sub,c.length,amp,a.val_budget)
                    row[tag+'_quick']=v
                    if a.monitor_64 and c.length!=64 and (tag=='ema' or ema is None):
                        row[tag+'_quick64']=validate(m,sub,64,amp,a.val_budget)
                    if v<best:
                        best=v
                        write_pt({**state(m,i),'best_quick':best,'kind':tag},out/'best.pt')
                if i==a.steps:
                    for tag,m in [('raw',net),('ema',ema)]:
                        if m is None: continue
                        for length in sorted(set([64,c.length])):
                            row[f'{tag}_val{length}']=validate(m,val,length,False,a.val_budget)
                        write_pt(state(m,i),out/('last.pt' if tag=='raw' else 'ema.pt'))
            row['wall']=time.perf_counter()-start
            log.write(json.dumps(row)+'\n')
            log.flush()
            print(a.name,i,round(train_loss,5),'lr',round(lr,7),'tok/s',int(speed),'MB',row['max_mem_MB'],
                  's',int(row['wall']),{k:round(v,6) for k,v in row.items() if k.startswith(('raw','ema'))},flush=True)
            tick=time.perf_counter()
        if i in a.snapshots:
            pick=ema if a.snapshot_ema and ema is not None else net
            write_pt(state(pick,i),out/f'iter{i}.pt')
        pause=(i%20==0 and pause_file.is_file() and i<a.steps)
        if pause or (a.save_every and i%a.save_every==0 and i<a.steps):
            write_pt({**state(net,i),'optimizer':opt.state_dict(),'muon':matrix_opt.state_dict() if matrix_opt else None,'best':best,'rng':torch.cuda.get_rng_state() if gpu else None,
                      'ema':ema.state_dict() if ema is not None else None},out/'resume.pt')
            tick=time.perf_counter()
            if pause:
                log.close()
                (out/'paused.json').write_text(json.dumps({'step':i,'tokens':i*tokens}))
                print('Paused at',i,'with resume.pt',flush=True)
                raise SystemExit(75)
    log.close()
    (out/'done.json').write_text(json.dumps(row,indent=2))
    if graph:
        torch.cuda.synchronize()
        torch.cuda.set_stream(torch.cuda.default_stream())
    print('done',a.name,'wall',time.perf_counter()-start,flush=True)

if __name__=='__main__':
    train(parser().parse_args())
