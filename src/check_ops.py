"""Unit tests for the optional NVRTC training path and gradients."""
from model import Config,LanguageModel,rotate
import torch
import torch.nn.functional as F
from fast_ops import Kernels

def test(width=384,heads=6,hidden=1024):
    torch.manual_seed(91)
    torch.set_num_threads(2)
    c=Config(width=width,heads=heads,hidden=hidden,layers=2)
    m=LanguageModel(c).cuda()
    k=Kernels(c)
    def diff(a,b,tol=2e-4):
        x,y=a.float(),b.float()
        err=(x-y).abs().max().item()
        ratio=(x-y).norm()/y.norm().clamp_min(1e-10)
        print('max abs',err,'rel L2',ratio.item())
        assert ratio<tol
    def compare(x,f,g,params=(),tol=.0002):
        a=f(x)
        b=g(x)
        v=torch.randn_like(a)
        diff(a,b,tol)
        d1=torch.autograd.grad(a,(x,)+params,v)
        d2=torch.autograd.grad(b,(x,)+params,v)
        for d,h in zip(d1,d2):
            diff(d,h,tol*2)
    bf=torch.bfloat16
    print('RMS')
    x=torch.randn((4,97,width),device='cuda',requires_grad=True)
    w=torch.randn(width,device='cuda',requires_grad=True)
    compare(x,lambda x:k.rms(x,w),lambda x:F.rms_norm(x,(width,),w,eps=1e-5).to(bf),(w,))
    print('RoPE')
    x=torch.randn((4,97,3,c.heads,c.dim),device='cuda',dtype=bf,requires_grad=True)
    def ref(x):
        q,qk,v=x.float().unbind(2)
        return torch.stack([rotate(h,m.cos[:97],m.sin[:97]) for h in (q,qk)]+[v],2).to(bf)
    compare(x,lambda x:k.rope(x,(m.cos,m.sin)),ref,tol=.0005)
    print('SwiGLU')
    x=torch.randn((4,97,2*hidden),device='cuda',dtype=bf,requires_grad=True)
    compare(x,k.swiglu,lambda x:(F.silu(x.float()[...,:hidden])*x.float()[...,hidden:]).to(bf),tol=.0005)
    print('CE')
    x=(torch.randn(999,c.vocab,device='cuda',dtype=bf)*3).requires_grad_()
    y=torch.randint(0,c.vocab,(999,),device='cuda')
    y[0]=0
    y[1]=9999
    loss,grad=k.loss_grad(x.detach(),y)
    gold=F.cross_entropy(x.float(),y)
    refgrad=torch.autograd.grad(gold,x)[0]
    diff(loss,gold)
    diff(grad,refgrad,tol=.0005)
    print('Distillation')
    hint=torch.randn_like(x)*2
    tau=.55
    kd,kg=k.loss_grad(x.detach(),y,hint,tau)
    # Keep the two contributions in one FP32 branch. Two casts here
    # would round both gradients to BF16 separately before accumulation.
    z=x.float()
    kgold=(1.-tau)*F.cross_entropy(z,y)+tau*F.cross_entropy(z,F.softmax(hint.float(),dim=-1))
    real_kg=torch.autograd.grad(kgold,x)[0]
    diff(kd,gold)
    diff(kg,real_kg,tol=.0005)
    direct=F.softmax(x.detach().float(),dim=-1)-tau*F.softmax(hint.float(),dim=-1)
    direct[torch.arange(len(y),device=x.device),y]-=(1.-tau)
    diff(kg,(direct/len(y)).to(bf),tol=.0005)
    m.kernels=k
    ids=torch.randint(0,c.vocab,(4,128),device='cuda')
    with torch.autocast('cuda',dtype=bf):
        a=m(ids)
        l,g=k.loss_grad(a.detach().view(-1,c.vocab),ids.flatten())
    a.backward(g.view_as(a))
    print('integrated',l.item(),sum(p.grad.norm().item() for p in m.parameters()))
if __name__=='__main__':test()
