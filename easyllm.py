"""Local Easy-LLM entry point. No downloads, tracking services or model uploads."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))


def script(file, *args):
    subprocess.run([sys.executable, str(ROOT / 'src' / file), *map(str, args)],
                   check=True, cwd=ROOT)


def verify(group):
    groups = ('models','data') if group=='all' else (group,)
    rows = []
    for name in groups:
        manifest = ROOT / 'manifests' / (name+'.sha256')
        rows.extend(manifest.read_text(encoding='utf-8').splitlines())
    failed = []
    for line in rows:
        expected, name = line.split('  ', 1)
        path = ROOT / name
        if not path.is_file():
            failed.append(name)
            continue
        with path.open('rb') as f:
            if hashlib.file_digest(f, 'sha256').hexdigest() != expected:
                failed.append(name)
    if failed:
        raise SystemExit('Missing or changed files:\n' + '\n'.join(failed))
    print(f'OK: {len(rows)} release files match SHA-256.')


def main():
    os.chdir(ROOT)
    p = argparse.ArgumentParser(description='Easy-LLM | TinyStories local demo and experiments')
    p.add_argument('command', nargs='?', default='play', choices=['play','eval','train','verify','check'])
    p.add_argument('--model',default='D1')
    p.add_argument('--prompt', help='Generate once. Omit for an interactive session.')
    p.add_argument('--device',choices=['cpu','cuda'])
    p.add_argument('--mode',choices=['auto','full','kv','graph'],default='auto')
    p.add_argument('--max-new',type=int,default=180)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--temperature',type=float,default=.85)
    p.add_argument('--top-p',type=float,default=.95)
    p.add_argument('--split',choices=['valid','dev','test'],default='valid')
    p.add_argument('--length',type=int,default=64)
    p.add_argument('--stride',type=int)
    p.add_argument('--name',help='Fresh run directory, e.g. trial')
    p.add_argument('--steps',type=int)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--native',action='store_true',help='Use recorded accelerator settings instead of portable training')
    p.add_argument('--assets', choices=['models','data','all'], default='all')
    a=p.parse_args()
    if a.command=='verify':
        return verify(a.assets)
    if a.command=='check':
        subprocess.run([sys.executable,str(ROOT/'tests'/'test_protocol.py')],check=True,cwd=ROOT)
        subprocess.run([sys.executable,'-m','unittest','discover','-s','tests','-p','test_core.py','-v'],check=True,cwd=ROOT)
        return
    import torch
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    device=a.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    name=a.model.upper()
    if not name.isalnum():
        p.error('Use a model ID such as D1.')
    if a.command=='train':
        if not a.name or not a.name.replace('_','').replace('-','').isalnum():
            p.error('Set --name with letters, digits, underscore or dash.')
        config=Path('logs')/name/'config.json'
        if name in ('A1','A2') or not config.exists():
            p.error('Choose a recorded training recipe such as S0, S1, D1 or S2.')
        args=['--device',device]
        if not a.native:
            args+=['--portable','--memory-fraction','0.65']
        if a.steps is not None:
            if a.steps<1: p.error('Use a positive step count')
            args+=['--steps',a.steps]
        if a.resume:args+=['--resume']
        if name=='S2':args+=['--teacher','weights/D1.pt']
        return script('replay.py',config,a.name,*args)
    path=Path('weights')/(name+'.pt')
    if not path.is_file():
        found=', '.join(sorted(x.stem for x in Path('weights').glob('*.pt'))) or 'none'
        p.error(f'Model weights not found: {path}. Extract easyllm-models.zip into the repository root. Available: {found}')
    if a.command=='eval':
        if name=='X1' and a.split!='valid':
            p.error('Only the original validation set has matching byte IDs.')
        file=('valid_sample_bytes' if name=='X1' else 'valid_sample') if a.split=='valid' else a.split
        cap=torch.load(path,map_location='cpu',weights_only=True)['config']['length']
        if not 1 <= (a.stride if a.stride is not None else a.length) <= a.length <= cap:
            p.error(f'Require 1 <= stride <= length <= {cap}')
        extra=['--stride',a.stride] if a.stride else []
        return script('evaluate.py',path,'--device',device,'--data',f'data/{file}.npy',
                      '--length',a.length,'--budget',1024,'--top1',*extra)
    from generate import components,codec,sample
    if a.max_new<1 or not 0<a.top_p<=1 or a.temperature<0:
        p.error('Invalid sampling parameters.')
    mode=a.mode
    if mode=='auto':mode='graph' if device=='cuda' else 'kv'
    if mode=='graph' and device!='cuda':p.error('Graph mode needs CUDA')
    ensemble=components(path,device)
    if ensemble[0]!=257 and not (Path('tokenizer/vocab.json').is_file() and Path('tokenizer/merge.txt').is_file()):
        p.error('Tokenizer files not found in tokenizer/. Extract easyllm-models.zip into the repository root.')
    enc,dec=codec(ensemble[0],None)
    print(f'{name} | {device} | {mode} | context {ensemble[1]}')
    seed=a.seed
    while True:
        if a.prompt is None:
            try:
                prompt=input('English story opening (Enter for example, /q to exit)> ').strip()
            except (EOFError,KeyboardInterrupt):
                break
            if prompt=='/q':break
            prompt=prompt or 'Once upon a time, a little fox found a blue key.'
        else:prompt=a.prompt
        out=sample(ensemble,enc(prompt),a.max_new,a.temperature,a.top_p,
                   device,seed,mode!='full',mode=='graph')
        print(dec(out),flush=True)
        if a.prompt is not None:break
        seed+=1


if __name__=='__main__':
    main()
