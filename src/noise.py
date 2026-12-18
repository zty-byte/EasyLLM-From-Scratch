"""Estimate noise in the historical 8 x 64 validation scheme without using it for selection."""
import argparse,sys,json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from model import load

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('project',type=Path)
    p.add_argument('--candidate',type=Path)
    p.add_argument('--batches',type=int,default=256)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--device',default='cuda')
    p.add_argument('--out',type=Path,default=Path('analysis/noise_old.json'))
    a=p.parse_args()
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32=False
    if a.candidate:
        m=load(a.candidate,a.device)
    else:
        sys.path.insert(0,str(a.project/'scripts'))
        from transformer import TransformerLM
        m=TransformerLM(d_model=128,num_heads=4,d_ff=320,vocab_size=10000,context_length=64,num_layers=2,rope_theta=10000,embed_init_std=.02)
        ckpt=a.project/'results/checkpoints/TinyStories-sample/lr2.4e-3-5000steps-s42/iter004000.pt'
        m.load_state_dict(torch.load(ckpt,map_location='cpu',weights_only=True)['model'])
        m=m.eval().to(a.device)
    v=np.load(a.project/'data/TinyStories-sample/TinyStoriesV2-GPT4-valid.sample.npy')
    idx=np.random.RandomState(a.seed).randint(0,len(v)-64,size=(a.batches*8,1))
    data=torch.from_numpy(v[idx+np.arange(65)].astype('int64')).to(a.device)
    losses=[]
    for block in data.split(32):
        x,y=block[:,:-1],block[:,1:]
        logits=m(x)
        losses.append(F.cross_entropy(logits.flatten(0,1),y.reshape(-1),reduction='none').reshape(-1,8*64).double().mean(1))
    values=torch.cat(losses).cpu().numpy()
    report={'batches':len(values),'mean':values.mean(),'std':values.std(ddof=1),'p05':np.quantile(values,.05),'p95':np.quantile(values,.95),
            'min':values.min(),'max':values.max(),'seed':a.seed}
    print(report)
    a.out.write_text(json.dumps({**report,'batch_losses':values.tolist()},indent=2))
if __name__=='__main__':main()
