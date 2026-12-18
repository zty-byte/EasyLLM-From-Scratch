"""Exercise the CUDA graph, checkpoint path and optimizer resume on real train
blocks and a tiny validation slice. Uses only temporary outputs in this folder.
"""
from pathlib import Path
import tempfile,json,shutil,sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
import torch,numpy as np
from train import parser,train

def check():
    with tempfile.TemporaryDirectory(dir='.') as s:
        p=Path(s)
        np.save(p/'small.npy',np.load('data/valid_sample.npy')[:2050])
        arg=['--out',s,'--data','data/train_sample.npy','--val',str(p/'small.npy'),'--width','128','--heads','2',
             '--hidden','320','--layers','2','--length','128','--batch','8','--warm','3','--steps','14','--every','7',
             '--print-every','7','--save-every','7','--tie','--ema','.8','--ema-every','2','--kernels']
        for name in ['graph','eager','resume']:
            if name=='resume':
                (p/name).mkdir()
                shutil.copyfile(p/'graph/resume.pt',p/'resume/resume.pt')
                shutil.copyfile(p/'graph/config.json',p/'resume/config.json')
            opts=parser().parse_args([name]+arg+(['--eager'] if name=='eager' else ['--resume'] if name=='resume' else []))
            train(opts)
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        def read(name):
            return torch.load(p/name/'last.pt',weights_only=True,map_location='cpu')['model']
        a=read('graph')
        out={}
        for name in ['eager','resume']:
            b=read(name)
            dx=max((a[k]-b[k]).abs().max().item() for k in a)
            val=float(json.loads((p/name/'done.json').read_text())['raw_val64'])
            ref=float(json.loads((p/'graph'/'done.json').read_text())['raw_val64'])
            out[name]={'max_abs_weight':dx,'difference_val64':abs(val-ref)}
            print('comparison',name,out[name])
            assert abs(val-ref)<.003
        Path('analysis/resume_test.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':check()
