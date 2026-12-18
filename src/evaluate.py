"""Deterministic next-token NLL in nats. Constant-temperature scaling optional.
Both disjoint blocks and sliding windows score positions 1..N-1 once, including
all story boundaries and the final partial block. No gradient or future input.
"""
import argparse, math, json, time, hashlib, sys
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from model import load

def chunks(series,t,stride,budget):
    # A row starting at s predicts series[s+1:s+t+1]. Context never exceeds t.
    n=len(series)-1
    assert n>0 and 1<=stride<=t
    if stride==t:
        padded=F.pad(series,(0,(-n)%t))
        xb,yb=padded[:-1].reshape(-1,t),padded[1:].reshape(-1,t)
        b=max(1,budget//t)
        for x,y in zip(xb.split(b),yb.split(b)):
            yield x,y,0
    else:
        end=t+max(0,(n-t+stride-1)//stride)*stride
        padded=F.pad(series,(0,end-n))
        block=padded.unfold(0,t+1,stride)
        yield block[:1,:-1],block[:1,1:],0
        for z in block[1:].split(max(1,budget//t)):
            yield z[:,:-1],z[:,1:],t-stride

@torch.inference_mode()
def token_losses(model,series,t,stride=None,temps=(1.,),budget=4096,amp=False,top1=False):
    assert t<=model.c.length and len(temps) and min(temps)>0
    s=stride or t
    model.eval()
    n=series.numel()-1
    meters,accuracies=[],[]
    with torch.autocast(series.device.type,dtype=torch.bfloat16,enabled=amp):
        for x,y,start in chunks(series,t,s,budget):
            h=model.features(x)
            z=model.head(h[:,start:]).reshape(-1,model.c.vocab).float()
            gold=y[:,start:].reshape(-1)
            losses=[]
            for temp in temps:
                out=z if temp==1. else z*(1./temp)
                losses.append(F.cross_entropy(out,gold,reduction='none'))
                del out
            meters.append(torch.stack(losses,dim=-1))
            if top1: accuracies.append(z.argmax(-1)==gold)
            del z,h
    result=torch.cat(meters,dim=0)[:n].cpu().numpy()
    assert result.shape==(n,len(temps)) and np.isfinite(result).all()
    acc=torch.cat(accuracies)[:n].cpu().numpy() if top1 else None
    return result,acc

def mixture(nll,weights):
    # Each component supplies a full normalized distribution. For log loss we
    # only need the probability assigned by each one to the observed next token.
    weights=np.asarray(weights,dtype=np.float64)
    assert weights.ndim==1 and nll.shape[-1]==len(weights)
    assert np.all(weights>=0) and weights.sum()>0
    weights=weights/weights.sum()
    cols=weights>0
    return -np.logaddexp.reduce(np.log(weights[cols])-nll[...,cols],axis=-1)

def summary(nll):
    loss=float(np.mean(nll,dtype='float64'))
    return {'tokens':len(nll),'loss':loss,'ppl':math.exp(loss)}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint',type=Path)
    p.add_argument('--data',default='data/valid_sample.npy',type=Path)
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--length',type=int,nargs='+',default=[64])
    p.add_argument('--stride',type=int)
    p.add_argument('--temps',type=float,nargs='+',default=[1.])
    p.add_argument('--budget',type=int,default=4096)
    p.add_argument('--amp',action='store_true')
    p.add_argument('--top1',action='store_true')
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_num_threads(4)
    m=load(a.checkpoint,a.device)
    data=np.load(a.data,allow_pickle=False)
    assert data.ndim==1 and data.min()>=0 and data.max()<m.c.vocab
    series=torch.from_numpy(data.astype('int64')).to(a.device)
    with a.data.open('rb') as f: digest=hashlib.file_digest(f,'sha256').hexdigest()
    print('file',a.data.name,'SHA256',digest,'targets',len(series)-1,'device',a.device)
    for t in a.length:
        start=time.perf_counter()
        scores,hit=token_losses(m,series,t,a.stride,a.temps,a.budget,a.amp,a.top1)
        measurements=[{'temperature':temp,**summary(col)} for col,temp in zip(scores.T,a.temps)]
        metrics={'checkpoint':a.checkpoint.name,'run':a.checkpoint.parent.name,'file':a.data.name,'data_sha256':digest,
                 'length':t,'stride':a.stride or t,'amp':a.amp,'metrics':measurements,'seconds':time.perf_counter()-start}
        if hit is not None: metrics['top1']=float(hit.mean())
        print(json.dumps(metrics),flush=True)
        if a.out:
            a.out.parent.mkdir(exist_ok=True,parents=True)
            f=str(a.out)+f'_t{t}_s{a.stride or t}'
            Path(f+'.json').write_text(json.dumps(metrics,indent=2))
            np.savez(f+'.npz',nll=scores,temps=np.asarray(a.temps),**({'top1':hit} if hit is not None else {}))
if __name__=='__main__': main()
