"""Replay a recorded run from config.json with a new name. No overwriting.
Use --portable if the optional Windows training kernels aren't available.
"""
import sys,json,argparse
from pathlib import Path
from train import parser,train

def main():
    p=argparse.ArgumentParser()
    p.add_argument('record',type=Path)
    p.add_argument('name')
    p.add_argument('--portable',action='store_true')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--data')
    p.add_argument('--init-from')
    p.add_argument('--teacher')
    p.add_argument('--seed',type=int)
    p.add_argument('--steps',type=int)
    p.add_argument('--micro-batch',type=int)
    p.add_argument('--val-budget',type=int)
    p.add_argument('--memory-fraction',type=float)
    p.add_argument('--out',default='runs')
    p.add_argument('--device',default='cuda')
    cli=p.parse_args()
    rec=json.loads(cli.record.read_text(encoding='utf-8'))
    if 'options' not in rec:
        p.error('For the original model controls use src/control.py')
    opts=parser().parse_args([cli.name])
    vars(opts).update(rec['options'])
    opts.name=cli.name
    opts.out=cli.out
    opts.resume=cli.resume
    if cli.portable or cli.device=='cpu':
        opts.kernels=False
        opts.eager=True
        # Keep fewer activations and logits resident with standard PyTorch.
        target=max(1,2048//opts.length)
        opts.micro_batch=max(i for i in range(1,min(target,opts.batch)+1) if opts.batch%i==0)
        opts.val_budget=max(1024,opts.length)
    if cli.micro_batch: opts.micro_batch=cli.micro_batch
    if cli.val_budget: opts.val_budget=cli.val_budget
    if cli.memory_fraction is not None: opts.memory_fraction=cli.memory_fraction
    opts.device=cli.device
    if cli.init_from: opts.init_from=cli.init_from
    if cli.teacher: opts.teacher=cli.teacher
    elif opts.teacher and not Path(opts.teacher).is_file() and Path('weights/D1.pt').is_file():
        opts.teacher='weights/D1.pt'
    if cli.data: opts.data=cli.data
    if cli.seed is not None: opts.seed=cli.seed
    if cli.steps:
        opts.steps=cli.steps
        opts.warm=min(opts.warm,max(1,cli.steps//10))
    train(opts)
if __name__=='__main__':main()
