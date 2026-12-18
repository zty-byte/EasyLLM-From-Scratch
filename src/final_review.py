"""Freeze the recipe before loading the independent split. Sequential, FP32, batch=2048 tokens."""
from pathlib import Path
import json, hashlib, argparse, time
from types import SimpleNamespace
import numpy as np
import torch
from model import load
from evaluate import token_losses, summary
from story_eval import score_story
from ensemble import select, ages
from pairs import Pairs
from diagnostics import intervals

MODELS=['S0','S1','S2','D1']
TEMPS=[.94,.97,1.,1.03,1.06]

def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def save(path,data):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf-8')
    tmp.replace(path)

def guard():
    if Path('runs/PAUSE').exists():raise SystemExit(75)

def freeze(w,out,device):
    dev=Path('data/dev.npy')
    digest=sha(dev)
    ids=torch.tensor(np.load(dev).astype('int64'),device=device)
    files=[]
    for key in MODELS:
        guard()
        path=out/f'dev_{key}_64.npz'
        files.append(path)
        m=load(w/(key+'.pt'),device)
        vals,_=token_losses(m,ids,64,64,TEMPS,2048)
        del m
        np.savez(path,nll=vals,temps=TEMPS)
        save(path.with_suffix('.json'),dict(file=dev.name,length=64,stride=64,data_sha256=digest,amp=False))
        print('Dev',key,summary(vals[:,2]),flush=True)
    mix=out/'blend64.json'
    select(SimpleNamespace(dev=dev,files=files,models=[k+'.pt' for k in MODELS],
          pairs=w/'pairs.npz',layout='blocks',length=64,stride=64,breaks=[1,4,16],iterations=70,out=mix))
    spec=json.loads(mix.read_text())
    scores={c['file']:v for c,v in zip(spec['components'],spec['individual_dev']) if c.get('temperature')==1}
    record=dict(models={n:sha(w/n) for n in list(scores)+['pairs.npz']},
                dev_loss=scores,primary=min(scores,key=scores.get),blend_sha256=sha(mix),
                metrics='64 all models; 512 for S1/S2/D1; story reset stride 64 for D1')
    save(out/'frozen.json',record)

def review(w,out,split,device):
    record=json.loads((out/'frozen.json').read_text())
    assert all(sha(w/n)==d for n,d in record['models'].items())
    assert sha(out/'blend64.json')==record['blend_sha256']
    spec=json.loads((out/'blend64.json').read_text())
    file=Path('data')/(split+'.npy')
    v=np.load(file)
    ids=torch.tensor(v.astype('int64'),device=device)
    edges=[g['through'] for g in spec['groups']]
    groups=np.searchsorted(edges,ages(v,'blocks',64,64))
    weights=np.array([g['weights'] for g in spec['groups']])
    assert np.allclose(weights.sum(1),1) and weights.min()>=0
    mix=np.zeros(len(v)-1,dtype=np.float64)
    results={'targets':len(mix),'sha256':sha(file),'scores':{}}
    cols=spec['components']
    nll={}
    for key in MODELS:
        guard()
        started=time.monotonic()
        m=load(w/(key+'.pt'),device)
        active=[i for i,c in enumerate(cols) if c['file']==key+'.pt' and weights[:,i].max()>0]
        temps=sorted(set([1.]+[cols[i]['temperature'] for i in active]))
        scores,correct=token_losses(m,ids,64,64,temps,2048,False,True)
        for i in active:
            mix+=weights[groups,i]*np.exp(-scores[:,temps.index(cols[i]['temperature'])].astype('float64'))
        nll[key]=scores[:,temps.index(1.)].copy()
        row={'t64':summary(nll[key]),'accuracy64':float(correct.mean())}
        if key in ['S1','S2','D1']:
            guard()
            vals,_=token_losses(m,ids,512,512,[1.],2048)
            row['t512']=summary(vals[:,0])
        if key=='D1':
            guard()
            vals,_=score_story(m,v,512,64,[1.],2048,False,device)
            row['story']=summary(vals[:,0])
        del m
        results['scores'][key]=row
        print(split,key,round(row['t64']['loss'],6),round(time.monotonic()-started,1),flush=True)
    for i,c in enumerate(cols):
        if c.get('kind')=='bigram' and weights[:,i].max()>0:
            pairs=Pairs(w/c['file'])
            for a in range(0,len(mix),200000):
                b=min(a+200000,len(mix))
                mix[a:b]+=weights[groups[a:b],i]*pairs.prob(v[a:b],v[a+1:b+1])
    assert mix.min()>0 and mix.max()<=1.000001
    nll['blend']=-np.log(mix)
    results['blend']=summary(nll['blend'])
    results['delta']={b+'-minus-'+a:intervals(nll[a],nll[b],count=3000)
             for a,b in [('S1','S2'),('D1','blend')]}
    save(out/(split+'.json'),results)
    print('Blend',split,results['blend'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--weights',type=Path,default=Path('weights'))
    p.add_argument('--out',type=Path,default=Path('analysis/replication'))
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--frozen',action='store_true',help='Use an existing frozen.json and blend64.json')
    a=p.parse_args()
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32=False
    a.out.mkdir(exist_ok=True,parents=True)
    if not a.frozen:freeze(a.weights,a.out,a.device)
    for split in ('valid_sample','test'):
        guard()
        review(a.weights,a.out,split,a.device)
