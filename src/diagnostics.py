"""Paired moving-block uncertainty, rare-token and context-position diagnostics.
The bootstrap describes uncertainty across text spans, not retraining variance.
"""
from pathlib import Path
import json,argparse,math
import numpy as np

def describe(v):
    return {'n':len(v),'loss':float(v.mean()),'ppl':math.exp(float(v.mean()))}

def intervals(reference,candidate,size=2048,count=10000,seed=429):
    x=np.column_stack([reference,candidate,candidate-reference]).astype(np.float64)
    g=np.random.default_rng(seed)
    n=len(x)
    m=(n+size-1)//size
    # Moving circular blocks of contiguous target positions preserve local correlation.
    cs=np.vstack((np.zeros((1,x.shape[1])),np.cumsum(np.concatenate((x,x[:size])),axis=0)))
    values=[]
    for start in range(0,count,500):
        begin=g.integers(n,size=(min(500,count-start),m))
        end=begin+size
        end[:,-1]-=m*size-n
        values.append((cs[end]-cs[begin]).sum(1)/n)
    vals=np.concatenate(values)
    return {'block':size,'replicates':count,'seed':seed,'ref_cand_diff':x.mean(axis=0).tolist(),
            'low':np.quantile(vals,.025,axis=0).tolist(),'high':np.quantile(vals,.975,axis=0).tolist()}

def diagnostic(candidate,t=64,reference=None):
    ref=np.load('analysis/baseline_best_token_nll.npy').astype('float64') if reference is None else reference
    val=np.load('data/valid_sample.npy')
    y=val[1:]
    assert len(candidate)==len(ref)==len(y)
    seen=np.bincount(np.load('data/train_sample.npy'),minlength=10000)[y]
    buckets={'unseen':seen==0,'1-5':(seen>0)&(seen<=5),'6-50':(seen>5)&(seen<=50),'51+':seen>50}
    xx=(np.arange(len(y))%t)+1
    pos={'1':xx==1,'2-4':(xx>=2)&(xx<=4),'5-16':(xx>=5)&(xx<=16),'17-32':(xx>=17)&(xx<=32),
         '33-64':(xx>=33)&(xx<=64)}
    if t>64: pos['65-128']=(xx>=65)&(xx<=128)
    if t>128: pos['129+']=xx>=129
    def compare(groups):
        out={}
        for k,mask in groups.items():
            out[k]={'positions':int(mask.sum()),'ref':float(ref[mask].mean()),'model':float(candidate[mask].mean()),
                    'drop':float((ref-candidate)[mask].mean()),'contribution':float((ref-candidate)[mask].sum()/len(ref))}
        return out
    return {'positions':compare(pos),'sample_counts':compare(buckets),
            'boundary':compare({'eot':y==256,'first_word':val[:-1]==256,'other':(y!=256)&(val[:-1]!=256)}),
            'bootstrap':intervals(ref,candidate)}

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('scores',type=Path)
    p.add_argument('--col',type=int,default=0)
    p.add_argument('--t',type=int,default=64)
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    nll=np.load(a.scores)
    if isinstance(nll,np.lib.npyio.NpzFile): nll=nll['nll'][:,a.col]
    result=diagnostic(nll.astype('float64'),a.t)
    if a.out:a.out.write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
