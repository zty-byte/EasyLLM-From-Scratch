"""Check the optional teacher path using the same short batch and held-fixed teacher."""
from pathlib import Path
import tempfile, argparse, json, sys
from dataclasses import asdict
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
import torch, numpy as np
from model import Config,LanguageModel
from train import train,parser

def run(device):
    torch.manual_seed(138)
    torch.set_num_threads(3)
    with tempfile.TemporaryDirectory(dir='.') as folder:
        q=Path(folder)
        c=Config(width=128,layers=3,heads=2,hidden=320,tie=True,length=128)
        teacher=LanguageModel(c)
        torch.save({'config':asdict(c),'model':teacher.state_dict(),'step':1},q/'teacher.pt')
        np.save(q/'small.npy',np.load('data/valid_sample.npy')[:4097])
        args=['--out',folder,'--data','data/train_sample.npy','--val',str(q/'small.npy'),'--width','128','--heads','2',
             '--hidden','320','--layers','2','--length','128','--batch','8','--warm','3','--steps','8','--every','8',
             '--print-every','8','--tie','--val-budget','512','--device',device,'--memory-fraction','.7',
             '--teacher',str(q/'teacher.pt'),'--kd','.55']
        ng=device.startswith('cuda')
        results={}
        for mode in (['whole','micro','fused'] if ng else ['whole','micro']):
            params=args.copy()
            if mode!='whole':params+=['--micro-batch','2']
            if mode=='fused':params+=['--kernels']
            train(parser().parse_args([mode]+params))
            if ng:
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
            results[mode]=json.loads((q/mode/'done.json').read_text())['raw_val64']
        print(results)
        assert abs(results['whole']-results['micro'])<(.005 if ng else .0001)
        if ng:assert abs(results['whole']-results['fused'])<.03
        Path('analysis/student_'+device+'.json').write_text(json.dumps(results,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--device',default='cpu')
    run(p.parse_args().device)
