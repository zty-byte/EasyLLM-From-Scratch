"""Fit a normalized bigram interpolation on development only, then evaluate."""
import argparse,json
from pathlib import Path
import numpy as np
from pairs import Pairs

def targets(part,path='analysis/pairs.npz'):
    x=np.load(f'data/{part}.npy')
    count_model=Pairs(path)
    return -np.log(count_model.prob(x[:-1],x[1:]))

def fit(loss,other):
    # Minimize mean negative log probability on [0,1].
    r=np.exp(loss-other)-1.
    def grad(w):return float(-(r/(1.+r*w)).mean())
    if grad(0)>=0: return 0.
    if grad(1.)<=0: return 1.
    lo,hi=0.,1.
    for i in range(24):
        m=(lo+hi)/2
        if grad(m)<0: lo=m
        else: hi=m
    return (lo+hi)/2

def blend(loss,other,w):
    return loss-np.log1p(w*np.expm1(loss-other))

def evaluate(dev,ref,part='valid_sample',length=64):
    book=targets('dev')
    va=targets(part)
    assert len(dev)==len(book) and len(ref)==len(va)
    results={'dev_model':float(dev.mean()),'dev_pairs':float(book.mean()),'eval_model':float(ref.mean()),'eval_pairs':float(va.mean())}
    out=ref.copy()
    for start,end in [(0,1),(1,4),(4,16),(16,length)]:
        def mask(n):return ((np.arange(n)%length)>=start)&((np.arange(n)%length)<end)
        use=mask(len(book))
        test=mask(len(va))
        w=fit(dev[use],book[use])
        x,y=ref[test],va[test]
        out[test]=blend(x,y,w)
        results[str(start+1)]={'weight':w,'positions':int(len(x)),'before':float(x.mean()),'bigram':float(y.mean()),'after':float(out[test].mean())}
    results['eval_mix']=float(out.mean())
    return results,out

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('--temp',default=1.,type=float)
    p.add_argument('--length',default=64,type=int)
    a=p.parse_args()
    def read(prefix):
        with np.load(f'analysis/{prefix}{a.name}_t{a.length}_s{a.length}.npz') as f:
            return f['nll'][:,list(f['temps']).index(a.temp)].astype(np.float64)
    stats,out=evaluate(read('dev_'),read(''),length=a.length)
    path=Path(f'analysis/pairs_{a.name}_{a.length}.json')
    path.write_text(json.dumps(stats,indent=2))
    print(path.read_text())
