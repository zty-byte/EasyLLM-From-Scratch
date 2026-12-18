"""A compact, normalized bigram model trained without any validation input.
The optional compiler is only needed to rebuild the counts, not to use them.
"""
import numpy as np
from pathlib import Path
import argparse,ctypes as ct,subprocess,os,hashlib

def build(path,dest,vocab=10000,rows=1000):
    src=Path(__file__).with_name('pairs.c')
    dest.parent.mkdir(exist_ok=True,parents=True)
    so=dest.with_suffix('.dll' if os.name=='nt' else '.so')
    subprocess.run(['gcc','-std=c11','-O3','-shared','-fPIC',str(src),'-o',str(so)],check=True)
    lib=ct.CDLL(str(so.resolve()))
    fn=lib.add_pairs
    ptr=np.ctypeslib.ndpointer
    fn.argtypes=[ptr(np.uint16,ndim=1,flags='C_CONTIGUOUS'),ct.c_int,
        ptr(np.uint32,ndim=2,flags='C_CONTIGUOUS,WRITEABLE'),ct.c_int,ct.c_int,ct.c_int]
    fn.restype=ct.c_int
    with path.open('rb') as f: digest=hashlib.file_digest(f,'sha256').hexdigest()
    x=np.load(path,mmap_mode='r')
    assert x.ndim==1 and x.dtype==np.uint16 and x.max()<vocab and len(x)<2**32
    keys,cnts=[],[]
    for start in range(0,vocab,rows):
        n=min(rows,vocab-start)
        out=np.zeros((n,vocab),dtype=np.uint32)
        status=fn(x,len(x),out,start,n,vocab)
        if status: raise ValueError(status)
        idx=np.flatnonzero(out).astype(np.int32)
        keys.append(idx+start*vocab)
        cnts.append(out.ravel()[idx])
        print('prefix',start,'pairs',len(idx))
        del out
    keys,cnts=np.concatenate(keys),np.concatenate(cnts)
    assert cnts.sum()==len(x)-1
    np.savez_compressed(dest,keys=keys,counts=cnts,vocab=vocab,source_sha256=digest)
    print('total types',len(keys),'total observations',int(cnts.sum()))

class Pairs:
    def __init__(self,path,discount=.75):
        with np.load(path,allow_pickle=False) as f:
            self.k=f['keys']
            self.c=f['counts']
            self.v=int(f['vocab'])
        assert 0<discount<1
        p=self.k//self.v
        self.total=np.bincount(p,weights=self.c,minlength=self.v)
        self.types=np.bincount(p,minlength=self.v)
        continuation=np.bincount(self.k%self.v,minlength=self.v).astype(np.float64)+1
        self.prior=continuation/continuation.sum()
        self.d=discount
    def prob(self,x,y):
        x,y=np.asarray(x,dtype=np.int64),np.asarray(y,dtype=np.int64)
        assert (x>=0).all() and (x<self.v).all() and (y>=0).all() and (y<self.v).all()
        k=x*self.v+y
        idx=np.searchsorted(self.k,k).clip(max=len(self.k)-1)
        count=self.c[idx]*(self.k[idx]==k)
        tot=self.total[x]
        return np.where(tot>0,(np.maximum(0.,count-self.d)+self.d*self.types[x]*self.prior[y])/np.maximum(tot,1),self.prior[y])
    def dist(self,x):
        return self.prob(x,np.arange(self.v))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,default=Path('data/clean.npy'))
    p.add_argument('--out',type=Path,default=Path('analysis/pairs.npz'))
    p.add_argument('--rows',type=int,default=1000)
    args=p.parse_args()
    build(args.data,args.out,rows=args.rows)
    pairs=Pairs(args.out)
    for token in [0,1,13,32,256,259,437,715,9999]:
        assert abs(pairs.dist(token).sum()-1.)<1e-10
    print('Normalization tests passed.')
