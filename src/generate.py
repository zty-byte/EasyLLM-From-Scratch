"""Offline sampling. Accept a stand-alone exported .pt or a local mixture manifest.
No validation data is used in generation.
"""
from pathlib import Path
import sys, argparse, json
import torch
import torch.nn.functional as F
from model import load

def components(path,device):
    if path.suffix=='.pt':
        m=load(path,device)
        return m.c.vocab,m.c.length,[(m,[(0,1.)])],[dict(through=m.c.length,weights=[1.])]
    spec=json.loads(path.read_text(encoding='utf-8'))
    groups=spec['groups']
    models=[]
    for file in dict.fromkeys(comp['file'] for comp in spec['components']):
        keep=[(i,comp.get('temperature',1.)) for i,comp in enumerate(spec['components'])
              if comp['file']==file and any(g['weights'][i]>0 for g in groups)]
        if not keep:continue
        if file.endswith('.npz'):
            from pairs import Pairs
            m=Pairs(path.parent/file)
        else:
            m=load(path.parent/file,device)
            assert m.c.vocab==10000 and m.c.length>=spec['length']
        models.append((m,keep))
    return 10000,spec['length'],models,groups

def codec(vocab,project):
    if vocab==257:
        return (lambda s:list(s.encode('utf-8'))),(lambda ids:bytes(i for i in ids if i!=256).decode('utf-8',errors='replace'))
    if project:
        sys.path.insert(0,str(project/'scripts'))
        d=project/'results/tokenizer/TinyStoriesV2-GPT4-train'
    else:
        d=Path(__file__).resolve().parents[1]/'tokenizer'
    from bpe_tokenizer import Tokenizer
    tokenizer=Tokenizer()
    tokenizer.from_files(str(d/'vocab.json'),str(d/'merge.txt'),['<|end_of_text|>'])
    assert tokenizer.vocab[256]==b'<|end_of_text|>'
    return tokenizer.encode,tokenizer.decode

@torch.inference_mode()
def sample(ensemble,prompt,limit,temperature,top_p,device,seed,kv_cache=False,cuda_graph=False):
    if not 0<top_p<=1 or temperature<0:
        raise ValueError('Use 0 < top_p <= 1 and nonnegative temperature')
    gen=torch.Generator(device=device).manual_seed(seed)
    _,context,models,groups=ensemble
    cache=None
    if kv_cache or cuda_graph:
        from kv_cache import KVCache
        if len(models)!=1 or hasattr(models[0][0],'dist') or models[0][0].c.length!=context or len(groups)!=1:
            raise ValueError('Use a single .pt checkpoint for cached generation')
        cache=KVCache(models[0][0],graph=cuda_graph)
    ids=torch.tensor(prompt if prompt else [256],dtype=torch.long,device=device).view(1,-1)
    for _ in range(limit):
        probs=None
        x=ids[:,-context:]
        weights=next(g['weights'] for g in groups if g['through']>=x.size(1))
        for m,cols in models:
            if not any(weights[j]>0 for j,_ in cols): continue
            if hasattr(m,'dist'):
                piece=torch.tensor(m.dist(int(x[0,-1])),device=device,dtype=torch.float32)*weights[cols[0][0]]
                probs=piece if probs is None else probs+piece
            else:
                logits=(cache.next_logits(x) if cache else m.head(m.features(x)[:,-1,:])).float().flatten()
                for j,tau in cols:
                    if weights[j]<=0:continue
                    piece=F.softmax(logits/tau,dim=-1)*weights[j]
                    probs=piece if probs is None else probs+piece
        if temperature==0:
            y=probs.argmax()
        else:
            p=F.softmax(probs.clamp_min(1e-38).log()/temperature,dim=-1)
            if top_p<1.:
                ps,ix=p.sort(descending=True)
                ps.masked_fill_(ps.cumsum(0)-ps>=top_p,0)
                y=ix[torch.multinomial(ps,1,generator=gen)].squeeze()
            else:
                y=torch.multinomial(p,1,generator=gen).squeeze()
        if int(y)==256: break
        ids=torch.cat([ids,y.reshape(1,1)],dim=1)
    return ids[0,(0 if prompt else 1):].tolist()

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint',type=Path)
    p.add_argument('--project',type=Path,help='Original easy-llm root. Omit in bundled release.')
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--prompt',default='Once upon a time, a little fox found a blue key.')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--max-new',type=int,default=180)
    p.add_argument('--top-p',type=float,default=.95)
    p.add_argument('--temperature',type=float,default=.85)
    p.add_argument('--kv-cache',action='store_true',help='Reuse per-layer keys and values within the context window')
    p.add_argument('--cuda-graph',action='store_true',help='Enable KV cache with CUDA graph replay for decoding')
    a=p.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    models=components(a.checkpoint,a.device)
    vocab=models[0]
    encode,decode=codec(vocab,a.project)
    ids=sample(models,encode(a.prompt),a.max_new,a.temperature,a.top_p,a.device,a.seed,a.kv_cache,a.cuda_graph)
    print(decode(ids))
