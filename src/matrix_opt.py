"""Batched Muon for hidden matrices. AdamW handles all other parameters.
Layer-wise momentum buffers are packed by equal shapes, then orthogonalized
independently with BF16 Newton-Schulz iterations. FP32 master parameters.
"""
import torch, math

class MatrixOpt:
    def __init__(self,weights,lr,steps=5,momentum=.95,wd=.01):
        self.lr=lr
        self.steps=steps
        self.momentum=momentum
        self.wd=wd
        self.groups={}
        for p in weights:
            self.groups.setdefault(tuple(p.shape),[]).append(p)
        self.buffers={shape:ps[0].new_zeros(len(ps),*shape) for shape,ps in self.groups.items()}
    @torch.no_grad()
    def step(self):
        for (m,n),ps in self.groups.items():
            g=torch.stack([p.grad for p in ps])
            mom=self.buffers[(m,n)]
            mom.lerp_(g,1.-self.momentum)
            g.lerp_(mom,self.momentum)
            u=g.bfloat16()
            if m>n: u=u.transpose(-1,-2)
            u=u/u.norm(dim=(-2,-1),keepdim=True).clamp_min_(1.e-7)
            for _ in range(self.steps):
                a=u@u.transpose(-1,-2)
                b=torch.baddbmm(a,a,a,beta=-4.775,alpha=2.0315)
                u=torch.baddbmm(u,b,u,beta=3.4445)
            if m>n: u=u.transpose(-1,-2)
            step=-self.lr*math.sqrt(max(1.,m/n))
            if self.wd: torch._foreach_mul_(ps,1.-self.lr*self.wd)
            torch._foreach_add_(ps,(u.float()*step).unbind(0))
    def zero_grad(self):
        for ps in self.groups.values():
            for p in ps: p.grad=None
    def state_dict(self):
        return self.buffers
    def load_state_dict(self,state):
        for key,x in state.items(): self.buffers[key].copy_(x)
