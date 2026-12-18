"""Compare the optimized and original Transformer for causal behavior and NLL."""
import argparse,sys,json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from model import load,LanguageModel,Config
from baseline import score

@torch.inference_mode()
def check(project,path,device,out=None,full=False,val_path=None):
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.manual_seed(317)
    sys.path.insert(0,str(project/'scripts'))
    from transformer import TransformerLM
    from training_utils import cross_entropy
    m=load(path,device)
    c=m.c
    original=TransformerLM(d_model=c.width,num_heads=c.heads,d_ff=c.hidden,vocab_size=c.vocab,
        context_length=c.length,num_layers=c.layers,rope_theta=c.theta,embed_init_std=c.init,tie_embedding=c.tie)
    sd=m.original_state()
    original.load_state_dict(sd,strict=True)
    original.to(device).eval()
    data=val_path or project/'data/TinyStories-sample/TinyStoriesV2-GPT4-valid.sample.npy'
    val=torch.tensor(np.load(data,allow_pickle=False).astype('int64'),device=device)
    assert 0<=val.min() and val.max()<c.vocab
    r={}
    for t in sorted(set([13,64,c.length])):
        x=val[:4*t].reshape(4,t).clone()
        y=val[1:4*t+1].reshape(4,t)
        ref=original(x)
        logits=m(x)
        err=(ref-logits).abs()
        loss=cross_entropy(ref,y).mean()
        loss2=F.cross_entropy(logits.flatten(0,1),y.flatten())
        diff=abs(loss.item()-loss2.item())
        x[:,t//2:]=torch.randint(c.vocab,x[:,t//2:].shape,device=device)
        causal=(m(x)[:,:t//2]-logits[:,:t//2]).abs().max().item()
        rec={'max_error':err.max().item(),'mean_error':err.mean().item(),'loss_diff':diff,'future_leak':causal}
        print(t,rec)
        r[t]=rec
        assert diff<.0005 and causal<1e-5 and rec['mean_error']<.001
    if full:
        for t in sorted(set([64,c.length])):
            a=score(original,val,t,batch=max(1,2048//t))
            b=score(m,val,t,batch=max(1,2048//t))
            print('full',t,a.mean(),b.mean())
            r[t]['orig_val']=float(a.mean())
            r[t]['fast_val']=float(b.mean())
            assert abs(a.mean()-b.mean())<1e-4
    if out:
        out.parent.mkdir(exist_ok=True,parents=True)
        ckpt=torch.load(path,map_location='cpu',weights_only=True)
        step=ckpt.get('step',ckpt.get('iter_num'))
        del ckpt
        torch.save({'model':sd,'iter_num':step,'config':vars(c),'run':path.parent.name,'source':path.name,
                    'format':'Easy-LLM TransformerLM, inference weights'},out)
        from training_utils import load_checkpoint
        original.cpu()
        assert load_checkpoint(out,original)==step
        restored=load(out,'cpu')
        for (name,p),(key,w) in zip(m.named_parameters(),restored.named_parameters(),strict=True):
            assert name==key
            if c.emb_scale==1.: assert torch.equal(p.cpu(),w),name
            else: torch.testing.assert_close(p.cpu(),w)
        r['roundtrip']='Original load_checkpoint and optimized loader passed'
        print(r['roundtrip'])
    return r
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('project',type=Path)
    p.add_argument('path',type=Path)
    p.add_argument('--device',default='cuda')
    p.add_argument('--out',type=Path)
    p.add_argument('--full',action='store_true')
    p.add_argument('--val-path',type=Path,help='Explicit matching validation symbols for byte model')
    p.add_argument('--log',type=Path)
    a=p.parse_args()
    log=a.log
    del a.log
    r=check(**vars(a))
    if log: log.write_text(json.dumps(r,indent=2))
