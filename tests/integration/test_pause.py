"""Verify that cooperative interruption preserves progress, parameters and Adam state."""
from pathlib import Path
import tempfile,json,sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
import numpy as np
import torch
from train import train,parser,Batches

def test():
    with tempfile.TemporaryDirectory(dir='.') as tmp:
        root=Path(tmp)
        np.save(root/'short.npy',np.load('data/valid_sample.npy')[:130])
        args=['--out',tmp,'--data','data/train_sample.npy','--val',str(root/'short.npy'),'--width','64','--hidden','128','--heads','2','--layers','1','--length','64','--batch','2','--warm','3','--steps','25','--every','25','--print-every','10','--ema','.8','--ema-every','2','--tie','--device','cpu']
        def run(name,*extra): train(parser().parse_args([name,*args,*extra]))
        run('base')
        orig=Batches.get
        signal=root/'PAUSE'
        def hooked(self,i):
            if i==12:signal.touch()
            return orig(self,i)
        try:
            Batches.get=hooked
            run('test')
            raise RuntimeError('Pause ignored')
        except SystemExit as e:
            assert e.code==75
        finally:Batches.get=orig
        assert not (root/'test/done.json').exists()
        def load(name,kind):return torch.load(root/name/(kind+'.pt'),weights_only=True,map_location='cpu')
        paused=load('test','resume')
        assert paused['step']==20 and paused['optimizer']['state']
        signal.rename(root/'acknowledged')
        run('test','--resume')
        for kind in ('last','ema'):
            a,b=[load(x,kind)['model'] for x in ('base','test')]
            assert a.keys()==b.keys() and all(torch.equal(v,b[k]) for k,v in a.items())
        print('Cooperative stop after step 20, then resumed through step 25. Both raw and EMA weights exactly equal.')
if __name__=='__main__':test()
