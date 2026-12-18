"""Select a convex combination of normalized next-token distributions on DEV.
Weights depend only on available history length. Scoring never adjusts weights.
"""
from pathlib import Path
import argparse,json,hashlib,time,gc
import numpy as np
from evaluate import mixture,summary

def fit(nll,maxiter=100,tol=2e-6):
    # Optimize negative log likelihood on the probability simplex. A step shifts
    # mass between two models with most disparate directional derivatives, and
    # a line search maximizes likelihood along that segment.
    nll=np.asarray(nll,dtype=np.float64)
    assert nll.ndim==2 and nll.shape[0] and np.isfinite(nll).all()
    if nll.shape[1]==1:return np.ones(1)
    prob=np.ascontiguousarray(np.exp(nll.min(1,keepdims=True)-nll).T)
    w=np.zeros(nll.shape[1])
    w[nll.mean(0).argmin()]=1.
    for it in range(maxiter):
        cur=np.einsum('i,ij->j',w,prob,optimize=False)
        slopes=np.einsum('ij,j->i',prob,1./cur,optimize=False)/cur.size
        i=slopes.argmax()
        j=np.where(w>0,slopes,np.inf).argmin()
        if slopes[i]-slopes[j]<=tol: break
        d=prob[i]-prob[j]
        def deriv(s):
            return np.mean(d/np.maximum(cur+s*d,1.e-120))
        if deriv(w[j])>=0:
            alpha=w[j]
        else:
            lo,hi=0.,w[j]
            for _ in range(19):
                mid=(lo+hi)*.5
                if deriv(mid)>0: lo=mid
                else: hi=mid
            alpha=(lo+hi)*.5
        w[i]+=alpha
        w[j]-=alpha
    w[w<.0002]=0.
    return w/w.sum()

def ages(ids,layout,context,stride):
    # Age 1 means exactly one known input token at the start of the window.
    n=len(ids)-1
    idx=np.arange(n,dtype=np.int32)
    if layout=='story':
        reset=np.maximum.accumulate(np.where(ids[:-1]==256,idx,0))
        idx=idx-reset
    if layout=='blocks': return idx%context+1
    return np.where(idx<context,idx+1,context-stride+1+(idx-context)%stride)

def select(args):
    v=np.load(args.dev,mmap_mode='r')
    sha=hashlib.sha256(args.dev.read_bytes()).hexdigest()
    if sha!='94139d1cd2a42a3ec20b36ba5e96d4e367b20a8a3a37e76879cdcc839f848e5d':
        raise ValueError('This recipe was designed for the reserved dev split.')
    assert len(args.files)==len(args.models)>0
    columns,components=[],[]
    for file,model in zip(args.files,args.models):
        info=json.loads(file.with_suffix('.json').read_text(encoding='utf-8'))
        assert info.get('file',info.get('data'))==args.dev.name
        assert info.get('length',info.get('context'))==args.length and info['stride']==(args.stride or args.length)
        if 'data_sha256' in info: assert info['data_sha256']==sha
        assert not info['amp']
        with np.load(file) as z:
            assert len(z['nll'])==len(v)-1
            for col,t in zip(z['nll'].T,z['temps']):
                columns.append(col.astype(np.float64))
                components.append(dict(file=model,temperature=float(t)))
    if args.pairs:
        from pairs import Pairs
        p=Pairs(args.pairs)
        columns.append(-np.log(p.prob(v[:-1],v[1:])))
        components.append(dict(file=args.pairs.name,kind='bigram'))
    a=np.column_stack(columns)
    assert np.all((a>=0)&np.isfinite(a))
    age=ages(v,args.layout,args.length,args.stride or args.length)
    groups=[]
    lower=0
    blend=np.zeros(len(v)-1,dtype=np.float64)
    for upper in args.breaks+[args.length]:
        if upper<=lower:raise ValueError('Breaks must increase and be below context.')
        mask=(age>lower)&(age<=upper)
        assert mask.any()
        b=a[mask]
        w=fit(b,maxiter=args.iterations)
        blend[mask]=mixture(b,w)
        groups.append(dict(through=upper,positions=int(mask.sum()),weights=w.tolist(),dev=float(blend[mask].mean())))
        lower=upper
    obj={'layout':args.layout,'length':args.length,'stride':args.stride or args.length,
         'calibration_sha256':sha,'components':components,'groups':groups,
         'individual_dev':a.mean(axis=0).tolist(),'dev_loss':float(blend.mean())}
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(obj,indent=2))
    print('Dev loss',obj['dev_loss'],'best single input',min(obj['individual_dev']))
    for g in groups:
        print('through',g['through'],'count',g['positions'],'weights',[(c['file'],c.get('temperature'),round(w,5)) for c,w in zip(components,g['weights']) if w])

def score(manifest,data,folder,device='cuda',budget=4096,out=None):
    import torch
    from model import load
    from evaluate import token_losses
    from story_eval import score_story
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_num_threads(3)
    t0=time.perf_counter()
    v=np.load(data)
    assert v.ndim==1 and v.max()<10000
    layout=manifest['layout']
    t,s=manifest['length'],manifest['stride']
    age=ages(v,layout,t,s)
    buckets=np.searchsorted([g['through'] for g in manifest['groups']],age).astype(np.int16)
    weights=np.asarray([g['weights'] for g in manifest['groups']],dtype=np.float64)
    assert (weights>=0).all() and np.allclose(weights.sum(1),1.) and weights.shape[1]==len(manifest['components'])
    mix=np.zeros(len(v)-1,dtype=np.float64)
    raw={}
    files=list(dict.fromkeys(c['file'] for j,c in enumerate(manifest['components']) if weights[:,j].max()>0))
    for path in files:
        cols=[i for i,c in enumerate(manifest['components']) if c['file']==path and weights[:,i].max()>0]
        comp=manifest['components'][cols[0]]
        if comp.get('kind')=='bigram':
            from pairs import Pairs
            p=Pairs(folder/path)
            probs=p.prob(v[:-1],v[1:])
            mix+=weights[buckets,cols[0]]*probs
            del p,probs
            continue
        model=load(folder/path,device)
        temps=[manifest['components'][i]['temperature'] for i in cols]
        if 1. not in temps: temps.append(1.)
        assert model.c.length>=t and model.c.vocab==10000
        if layout=='story':
            values,_=score_story(model,v,t,s,temps,budget,False,device)
        else:
            x=torch.from_numpy(v.astype('int64')).to(device)
            values,_=token_losses(model,x,t,s,temps,budget,False)
            del x
        raw[path]=summary(values[:,temps.index(1.)])
        for i,k in enumerate(cols):
            mix+=np.exp(-values[:,i].astype(np.float64))*weights[buckets,k]
        print(path,raw[path],flush=True)
        del values,model
        gc.collect()
        if device.startswith('cuda'):torch.cuda.empty_cache()
    assert mix.min()>0 and mix.max()<=1.000001
    nll=-np.log(mix)
    r=dict(summary(nll),data=data.name,data_sha256=hashlib.sha256(data.read_bytes()).hexdigest(),
           individual=raw,layout=layout,length=t,stride=s,seconds=time.perf_counter()-t0)
    if out:
        out.parent.mkdir(exist_ok=True,parents=True)
        Path(str(out)+'.json').write_text(json.dumps(r,indent=2))
        np.save(str(out)+'.npy',nll.astype(np.float32))
    print('Mixture',json.dumps(r))
    return nll

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='action',required=True)
    f=sub.add_parser('fit')
    f.add_argument('--dev',type=Path,default=Path('data/dev.npy'))
    f.add_argument('--files',nargs='+',type=Path,required=True)
    f.add_argument('--models',nargs='+',required=True)
    f.add_argument('--pairs',type=Path)
    f.add_argument('--length',type=int,required=True)
    f.add_argument('--stride',type=int)
    f.add_argument('--layout',choices=['blocks','sliding','story'],default='blocks')
    f.add_argument('--breaks',type=int,nargs='*',default=[])
    f.add_argument('--iterations',type=int,default=70)
    f.add_argument('--out',type=Path,required=True)
    s=sub.add_parser('score')
    s.add_argument('manifest',type=Path)
    s.add_argument('--data',type=Path,default=Path('data/valid_sample.npy'))
    s.add_argument('--device',default='cuda')
    s.add_argument('--budget',type=int,default=4096)
    s.add_argument('--out',type=Path)
    a=p.parse_args()
    if a.action=='fit':select(a)
    else: score(json.loads(a.manifest.read_text()),a.data,a.manifest.parent,a.device,a.budget,a.out)
