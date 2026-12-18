"""Check the low-memory gradient accumulation path on identical data and seed."""
import argparse,tempfile,json,sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
import torch,numpy as np
from train import parser,train

def check(device,kernels):
    with tempfile.TemporaryDirectory(dir='.') as s:
        p=Path(s)
        np.save(p/'small.npy',np.load('data/valid_sample.npy')[:2561])
        args=['--out',s,'--data','data/train_sample.npy','--val',str(p/'small.npy'),'--width','128','--heads','2',
             '--hidden','320','--layers','2','--length','128','--batch','8','--warm','3','--steps','10','--every','10',
             '--print-every','10','--tie','--val-budget','512','--device',device,'--memory-fraction','.7']
        if kernels:args+=['--kernels']
        for name in ['batch','micro']:
            opts=parser().parse_args([name]+args+(['--micro-batch','2'] if name=='micro' else []))
            train(opts)
            if device.startswith('cuda'):
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
        def read(name):
            return json.loads((p/name/'done.json').read_text())['raw_val64']
        ref=read('batch')
        low=read('micro')
        out={'batch':ref,'micro':low,'absolute_change':abs(ref-low),'device':device,'kernels':kernels}
        print(out)
        assert abs(ref-low)<(.004 if device.startswith('cuda') else .0001)
        Path('analysis/test_micro_'+device+('_fused' if kernels else '')+'.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--device',default='cpu')
    p.add_argument('--kernels',action='store_true')
    check(**vars(p.parse_args()))
