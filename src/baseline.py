"""Evaluate original Easy-LLM checkpoints with deterministic, exhaustive scoring."""
import json, csv, sys, time, math, argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

@torch.inference_mode()
def score(model, series, length=64, batch=64):
    # Every next-token target exactly once. A padded suffix is never scored.
    n=len(series)-1
    pad=(-n)%length
    data=F.pad(series,(0,pad))
    x,y=data[:-1].reshape(-1,length),data[1:].reshape(-1,length)
    losses=[]
    for a,b in zip(x.split(batch),y.split(batch)):
        out=model(a)
        losses.append(F.cross_entropy(out.flatten(0,1).float(), b.flatten(),reduction='none'))
    return torch.cat(losses)[:n].cpu().numpy().astype('float64')

def main():
    p=argparse.ArgumentParser()
    p.add_argument('project',type=Path)
    p.add_argument('--out',type=Path,default=Path('analysis'))
    p.add_argument('--device',default='cuda')
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(args.project/'scripts'))
    from transformer import TransformerLM
    from training_utils import cross_entropy
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.manual_seed(42)
    source=args.project/'data/TinyStories-sample'
    train,val=[torch.as_tensor(np.load(source/f'TinyStoriesV2-GPT4-{k}.sample.npy').astype('int64'),device=args.device) for k in ['train','valid']]
    model=TransformerLM(d_model=128,num_heads=4,d_ff=320,vocab_size=10000,context_length=64,num_layers=2,rope_theta=10000,embed_init_std=.02).eval().to(args.device)
    print('parameters',sum(p.numel() for p in model.parameters()),'targets',len(val)-1)
    files=sorted((args.project/'results/checkpoints/TinyStories-sample').glob('*/*.pt'))
    if not files: raise FileNotFoundError('No historical checkpoints found.')
    result=[]
    t0=time.time()
    with (args.out/'baseline.csv').open('w',newline='',encoding='utf-8') as f, torch.inference_mode():
        for k,path in enumerate(files):
            ckpt=torch.load(path,map_location='cpu',weights_only=True)
            model.load_state_dict(ckpt['model'])
            step=ckpt['iter_num']
            del ckpt
            if k==0:
                out=model(val[:512].view(8,64))
                y=val[1:513].view(8,64)
                a=cross_entropy(out,y).mean().item()
                b=F.cross_entropy(out.flatten(0,1),y.flatten()).item()
                print('Original CE vs torch',a,b,'difference',abs(a-b))
                assert abs(a-b)<1e-5
            loss=score(model,val)
            train_loss=score(model,train)
            r={'name':path.parent.name,'step':step,'train':train_loss.mean(),'val64':loss.mean(),'ppl64':math.exp(loss.mean()),'std_blocks':loss[:len(loss)//64*64].reshape(-1,64).mean(1).std(ddof=1)}
            if k==0:
                writer=csv.DictWriter(f,fieldnames=list(r))
                writer.writeheader()
            writer.writerow(r)
            f.flush()
            if not result or r['val64']<min(m['val64'] for m in result):
                np.save(args.out/'baseline_best_token_nll.npy',loss.astype(np.float32))
            result.append(r)
            print(path.parent.name,step,round(r['train'],5),round(r['val64'],5),round(time.time()-t0,1))
    best=min(result,key=lambda m:m['val64'])
    print('Best',best)
    with (args.out/'baseline_best.json').open('w') as f:
        json.dump(best,f,indent=2)

if __name__=='__main__':main()
