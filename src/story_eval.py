"""Online-valid story reset scoring. Position i predicts token i + 1 using
only previous inputs up to and including i, starting at the last observed EOT.
Scores every target once. Document lengths are used only to batch/pad work.
"""
from collections import defaultdict
import argparse,time,json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from model import load
from evaluate import summary

def packing(ids,t,stride=64,unit=32):
    assert 0<stride<=t
    starts=np.flatnonzero(ids==256)
    last=len(ids)-1
    e=np.r_[0,starts[(starts>0)&(starts<last)],last]
    groups=defaultdict(list)
    for s,end in zip(e[:-1].tolist(),e[1:].tolist()):
        i=s
        while i<end:
            if i==s:
                width=min(t,((end-i+unit-1)//unit)*unit)
                z=i
            else:
                width=t
                z=i-(t-stride)
            j=min(z+width,end)
            groups[width].append((z,i-z,j-z))
            i=j
    return groups

def iter_groups(ids,t,stride,budget):
    groups=packing(ids,t,stride)
    for w,specs in sorted(groups.items()):
        b=max(1,budget//w)
        xx=np.arange(w)[None,:]
        for base in range(0,len(specs),b):
            z,i,j=np.array(specs[base:base+b]).T[:,:,None]
            idx=z+xx
            valid=(xx<j)&(xx>=i)
            yield np.where(xx<j,idx,0),valid,idx[valid]

@torch.inference_mode()
def score_story(model,ids,t,stride=64,temps=(1.,),budget=4096,amp=False,device='cuda'):
    assert t<=model.c.length
    n=len(ids)-1
    v=torch.as_tensor(ids.astype('int64'),device=device)
    pos=np.zeros(n,dtype=np.int16)
    result=torch.empty((n,len(temps)),device=device)
    acc=torch.empty(n,device=device,dtype=torch.bool)
    model.eval()
    with torch.autocast(device_type=torch.device(device).type,dtype=torch.bfloat16,enabled=amp):
        for idx,mask,selected in iter_groups(ids,t,stride,budget):
            ix=torch.as_tensor(idx,device=device)
            k=torch.as_tensor(selected,device=device)
            take=torch.as_tensor(np.flatnonzero(mask),device=device)
            pos[selected]+=1
            h=model.features(v[ix]).flatten(0,1).index_select(0,take)
            z=model.head(h).float()
            label=v[k+1]
            loss=torch.stack([F.cross_entropy(z/temp,label,reduction='none') for temp in temps],-1)
            result.index_copy_(0,k,loss)
            acc.index_copy_(0,k,z.argmax(-1)==label)
            del z
    assert np.all(pos==1) and torch.isfinite(result).all()
    return result.cpu().numpy(),acc.cpu().numpy()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('checkpoint',type=Path)
    p.add_argument('--data',type=Path,default=Path('data/valid_sample.npy'))
    p.add_argument('--length',type=int)
    p.add_argument('--stride',type=int,default=64)
    p.add_argument('--temps',type=float,nargs='+',default=[1.])
    p.add_argument('--budget',type=int,default=4096)
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--amp',action='store_true')
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32=False
    m=load(a.checkpoint,a.device)
    t=a.length or m.c.length
    ids=np.load(a.data)
    start=time.perf_counter()
    nll,acc=score_story(m,ids,t,a.stride,a.temps,a.budget,a.amp,a.device)
    info={'run':a.checkpoint.parent.name,'checkpoint':a.checkpoint.name,'data':a.data.name,'context':t,'stride':a.stride,
          'amp':a.amp,'metrics':[dict(temperature=temp,**summary(l)) for temp,l in zip(a.temps,nll.T)],
          'top1':float(acc.mean()),'seconds':time.perf_counter()-start}
    print(json.dumps(info))
    if a.out:
        a.out.parent.mkdir(exist_ok=True,parents=True)
        np.savez(str(a.out)+'.npz',nll=nll,top1=acc,temps=a.temps)
        Path(str(a.out)+'.json').write_text(json.dumps(info,indent=2))
