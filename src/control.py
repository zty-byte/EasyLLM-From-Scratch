"""Data-only ablation using the user's actual TransformerLM, optimizer and train_step."""
from pathlib import Path
import argparse, sys, json, time, math
import numpy as np
import torch
from baseline import score

def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('project',type=Path)
    cli.add_argument('--data',default='pool100000000')
    cli.add_argument('--name',default='A1')
    cli.add_argument('--steps',type=int,default=5000)
    cli.add_argument('--peak',type=float,default=.0024)
    cli.add_argument('--warm',type=int,default=60)
    cli.add_argument('--val-interval',type=int,default=25)
    cli.add_argument('--seed',default=42,type=int)
    a=cli.parse_args()
    sys.path.insert(0,str(a.project/'scripts'))
    from train_llm import TransformerLM, AdamW, get_batch, train_step, learning_rate_schedule
    from training_utils import cross_entropy
    out=Path('runs')/a.name
    out.mkdir(parents=True,exist_ok=True)
    (out/'config.json').write_text(json.dumps({k:v for k,v in vars(a).items() if k!='project'},indent=2))
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    torch.manual_seed(a.seed)
    torch.cuda.manual_seed_all(a.seed)
    np.random.seed(a.seed)
    train=np.load(f'data/{a.data}.npy',mmap_mode='r')
    val=np.load('data/valid_sample.npy')
    val_gpu=torch.as_tensor(val.astype('int64'),device='cuda')
    model=TransformerLM(d_model=128,num_heads=4,d_ff=320,vocab_size=10000,context_length=64,num_layers=2,rope_theta=10000,embed_init_std=.02).to('cuda')
    opt=AdamW(model.parameters(),lr=a.peak,betas=(.9,.95),weight_decay=.01)
    t0=time.time()
    best=math.inf
    sums=[]
    with (out/'metrics.jsonl').open('w',encoding='utf-8') as f:
        for i in range(1,a.steps+1):
            model.train()
            x,y=get_batch(train,8,64,'cuda')
            lr=learning_rate_schedule(i,a.peak,a.peak*.1,a.warm,a.steps)
            loss=train_step(model,opt,x.long(),y.long(),lr=lr,max_l2_norm=1.,scaler=None)
            sums.append(loss)
            row=dict(step=i,train_loss=loss,lr=lr)
            if i%a.val_interval==0 or i==a.steps:
                model.eval()
                with torch.inference_mode():
                    vx,vy=get_batch(val,8,64,'cuda')
                    row['single_batch_val']=cross_entropy(model(vx.long()),vy.long()).mean().item()
                    if i%500==0 or i==a.steps:
                        torch.backends.cuda.matmul.allow_tf32=False
                        row['val64']=float(score(model,val_gpu).mean())
                        torch.backends.cuda.matmul.allow_tf32=True
                        row['train_mean500']=float(np.mean(sums))
                        sums.clear()
                        row['seconds']=time.time()-t0
                        if row['val64']<best:
                            best=row['val64']
                            torch.save({'model':model.state_dict(),'iter_num':i},out/'best.pt')
                        print(row)
            f.write(json.dumps(row)+'\n')
            if i%100==0: f.flush()
    print('done',best)
if __name__=='__main__':main()
