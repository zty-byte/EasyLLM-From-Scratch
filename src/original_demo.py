"""Use the unmodified model, checkpoint loader, tokenizer and CE from easy-llm.
Example: python src/original_demo.py PROJECT weights/best.pt --length 64
"""
import argparse,sys
from pathlib import Path
import numpy as np
import torch

def main():
    p=argparse.ArgumentParser()
    p.add_argument('project',type=Path,help='The inner easy-llm directory containing scripts and data')
    p.add_argument('checkpoint',type=Path)
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--length',default=64,type=int)
    p.add_argument('--batch-tokens',default=1024,type=int)
    p.add_argument('--limit',default=0,type=int,help='Optional target count for a quick loading test')
    a=p.parse_args()
    sys.path.insert(0,str(a.project/'scripts'))
    from transformer import TransformerLM
    from training_utils import load_checkpoint,cross_entropy
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_num_threads(4)
    d=torch.device(a.device)
    saved=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    c=saved['config']
    assert 'embed.embed' in saved['model'], 'Use an exported checkpoint'
    assert a.length<=c['length'] and c['vocab']==10000
    del saved
    model=TransformerLM(d_model=c['width'],num_heads=c['heads'],d_ff=c['hidden'],
                vocab_size=c['vocab'],context_length=c['length'],num_layers=c['layers'],
                rope_theta=c['theta'],embed_init_std=c['init'],tie_embedding=c['tie'])
    step=load_checkpoint(a.checkpoint,model)
    model.to(d).eval()
    v=np.load(a.project/'data/TinyStories-sample/TinyStoriesV2-GPT4-valid.sample.npy')
    n=min(len(v)-1,a.limit) if a.limit else len(v)-1
    assert n>0
    t=a.length
    pad=(-n)%t
    series=torch.from_numpy(np.pad(v[:n+1].astype('int64'),(0,pad))).to(d)
    xs,ys=series[:-1].view(-1,t),series[1:].view(-1,t)
    scores=[]
    b=max(1,a.batch_tokens//t)
    with torch.inference_mode():
        for x,y in zip(xs.split(b),ys.split(b)):
            scores.append(cross_entropy(model(x),y).flatten())
    loss=torch.cat(scores)[:n].double().mean().item()
    print(f'original TransformerLM, step={step}, context={t}, targets={n}, val_loss={loss:.8f}, ppl={np.exp(loss):.6f}')
if __name__=='__main__':main()
