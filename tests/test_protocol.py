"""Small, CPU-only correctness checks for score alignment/padding and batching."""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

import torch,numpy as np
from torch.nn import functional as F
from model import Config,LanguageModel
from evaluate import chunks,token_losses,mixture
from train import Batches
from story_eval import score_story, iter_groups

def main():
    torch.set_num_threads(2)
    torch.manual_seed(91)
    for n in (1,7,31,32,33,48,63,64,66,321,365,247825):
        x=torch.arange(n+1)
        for t in ([64,256,512] if n>10000 else [1,7,16,32,64]):
            for s in set([1 if n<10000 else 32,max(1,t//2),t]):
                groups=list(chunks(x,t,s,max(128,t*8)))
                idx=torch.cat([b[:,start:].reshape(-1) for _,b,start in groups])[:n]
                assert torch.equal(idx,x[1:])
                for a,b,start in groups:
                    assert torch.equal(a[:,1:],b[:,:-1])
    m=LanguageModel(Config(width=32,layers=2,heads=2,length=64,hidden=96,vocab=83)).eval()
    series=torch.randint(0,83,(102,))
    with torch.inference_mode():
        for s in [1,4,7,32,64]:
            nll,_=token_losses(m,series,64,s,temps=[1.,1.3])
            for pos in (0,8,62,63,64,65,70,81,100):
                beg=max(0,((pos-64+s)//s)*s)
                z=m(series[beg:pos+1].view(1,-1))[0,-1]
                p=F.softmax(z,dim=0)
                q=F.softmax(z/1.3,dim=0)
                y=series[pos+1]
                np.testing.assert_allclose(nll[pos],[-p[y].log(),-q[y].log()],rtol=2e-6)
                np.testing.assert_allclose(mixture(nll[pos],[.3,.7]),-(.3*p+.7*q)[y].log(),rtol=2e-6)
    with TemporaryDirectory(dir='.') as name:
        path=Path(name)/'synthetic.npy'
        np.save(path,np.arange(16125,dtype=np.uint16))
        g=Batches(path,37,8,64)
        epochs=[]
        for epoch in range(2):
            y=torch.cat([g.get(i)[:,1:].reshape(-1) for i in range(epoch*g.n,(epoch+1)*g.n)])
            assert y.unique().numel()==y.numel()
            assert torch.equal(y.sort().values,torch.arange(y.min(),y.max()+1))
            epochs.append(y)
        assert not torch.equal(*epochs)
        assert torch.equal(g.get(0)[:,1:].flatten(),epochs[0][:512])
        del g  # Release the Windows memory map before TemporaryDirectory cleanup.
    book=np.arange(1001,dtype=np.uint16)%75
    book[[0,8,9,73,81,199,500,999,1000]]=256
    for step in (1,8,32,64):
        seen=np.zeros(len(book)-1,dtype=np.int64)
        for idx,mask,k in iter_groups(book,64,step,4096):
            np.add.at(seen,k,1)
            which,col=np.nonzero(mask)
            assert np.array_equal(idx[mask],k)
            for row,offset,gold in zip(which,col,k):
                a=idx[row,0]
                assert np.array_equal(idx[row,:offset+1],np.arange(a,gold+1))
                assert not np.any(book[a+1:gold+1]==256)
                if step==1:
                    assert a==max(gold-63,np.flatnonzero(book[:gold+1]==256)[-1])
        assert np.all(seen==1)
    print('PASS: token coverage, tails, single-step conditionals, mixture, disjoint training stream, reproducible offsets')
if __name__=='__main__':main()
