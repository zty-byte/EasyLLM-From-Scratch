"""Fast implementation of the local Easy-LLM causal Transformer.

The standard form is convertible to the original TransformerLM (including the
pair ordering of RoPE). The optimized training kernels are optional. Evaluation,
generation and checkpoint conversion only require PyTorch.
"""
from dataclasses import dataclass, asdict
import math
import torch
from torch import nn
import torch.nn.functional as F

@dataclass
class Config:
    width:int=384
    layers:int=8
    heads:int=6
    hidden:int=1024
    vocab:int=10000
    length:int=256
    theta:float=10000.
    tie:bool=False
    qknorm:bool=False
    emb_scale:float=1.
    init:float=.02
    drop:float=0.
    act:str='swiglu'
    residual_init:float=1.
    skip:bool=False
    bigram:int=0
    bigram_dim:int=128
    value_res:bool=False
    @property
    def dim(self):
        assert self.width%self.heads==0
        return self.width//self.heads

def rms(x,w):
    return F.rms_norm(x,(x.shape[-1],),w,eps=1e-5)

def rotate(x,cos,sin):
    a,b=x.chunk(2,dim=-1)
    return torch.cat((a*cos-b*sin,b*cos+a*sin),dim=-1)

class Block(nn.Module):
    def __init__(self,c):
        super().__init__()
        d=c.width
        self.c=c
        self.r1=nn.Parameter(torch.ones(d))
        self.r2=nn.Parameter(torch.ones(d))
        self.qkv=nn.Linear(d,d*3,bias=False)
        self.out=nn.Linear(d,d,bias=False)
        self.up=nn.Linear(d,c.hidden*(2 if c.act=='swiglu' else 1),bias=False)
        self.down=nn.Linear(c.hidden,d,bias=False)
        if c.value_res:
            self.mix=nn.Parameter(torch.tensor([1.,0.]))
    def forward(self,x,tables,kernels=None,v0=None,kv=None):
        c=self.c
        b,t,d=x.shape
        nrm=rms if kernels is None else kernels.rms
        y=nrm(x,self.r1)
        qkv=self.qkv(y).view(b,t,3,c.heads,c.dim)
        if kernels is not None and c.theta>0 and not c.qknorm:
            qkv=kernels.rope(qkv,tables)
            q,k,v=qkv.unbind(2)
        else:
            q,k,v=qkv.unbind(2)
            if c.qknorm:
                q=rms(q,None)
                k=rms(k,None)
            if c.theta>0:
                co,si=tables
                co=co[:t].to(q.dtype)
                si=si[:t].to(q.dtype)
                q,k=rotate(q,co,si),rotate(k,co,si)
        if c.value_res:
            if v0 is None: v0=v
            v=self.mix[0]*v+self.mix[1]*v0
        if kv is None:
            a=F.scaled_dot_product_attention(q.transpose(1,2),k.transpose(1,2),v.transpose(1,2),is_causal=True)
        else:
            a=kv.attend(q,k,v)
        a=a.transpose(1,2).contiguous().view(b,t,d)
        x=x+F.dropout(self.out(a),p=c.drop,training=self.training)
        z=self.up(nrm(x,self.r2))
        if c.act=='swiglu':
            if kernels is not None:
                z=kernels.swiglu(z)
            else:
                h,g=z.chunk(2,dim=-1)
                z=F.silu(h)*g
        elif c.act=='relu2':
            z=F.relu(z).square()
        else: raise ValueError(c.act)
        x=x+F.dropout(self.down(z),p=c.drop,training=self.training)
        return x,v0

class LanguageModel(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.c=c
        assert c.dim%2==0 and c.length>=1
        self.embed=nn.Embedding(c.vocab,c.width)
        self.blocks=nn.ModuleList(Block(c) for _ in range(c.layers))
        self.norm=nn.Parameter(torch.ones(c.width))
        self.head=nn.Linear(c.width,c.vocab,bias=False)
        if c.tie: self.head.weight=self.embed.weight
        if c.skip:
            self.skips=nn.Parameter(torch.zeros(c.layers//2))
        if c.bigram:
            self.big=nn.Embedding(c.bigram,c.bigram_dim)
            self.big_proj=nn.Linear(c.bigram_dim,c.width,bias=False)
        freq=max(c.theta,1.)**(-torch.arange(0,c.dim,2)/c.dim)
        ang=torch.arange(c.length)[:,None,None]*freq
        self.register_buffer('cos',ang.cos(),persistent=False)
        self.register_buffer('sin',ang.sin(),persistent=False)
        self.kernels=None
        self.reset_weights()
    @torch.no_grad()
    def reset_weights(self):
        c=self.c
        for name,w in self.named_parameters():
            if w.ndim==2:
                std=c.init
                if 'down.weight' in name or 'out.weight' in name:
                    std*=c.residual_init/(2*c.layers)**.5
                nn.init.normal_(w,std=std)
        if c.bigram:
            self.big_proj.weight.zero_()
    def features(self,ids,cache=None):
        c=self.c
        assert ids.shape[1]<=c.length
        x=self.embed(ids)
        if c.bigram:
            prev=F.pad(ids[:,:-1],(1,0),value=c.vocab)
            hashed=((ids*17431)^(prev*38249))%c.bigram
            x=x+self.big_proj(self.big(hashed))
        if c.emb_scale!=1.: x=x*c.emb_scale
        stack=[]
        v0=None
        tables=(self.cos,self.sin) if cache is None else cache.tables
        for i,block in enumerate(self.blocks):
            if c.skip and i>=c.layers-c.layers//2:
                x=x+self.skips[i-(c.layers-c.layers//2)]*stack.pop()
            x,v0=block(x,tables,self.kernels,v0,None if cache is None else cache.layers[i])
            if c.skip and i<c.layers//2:
                stack.append(x)
        return rms(x,self.norm) if self.kernels is None else self.kernels.rms(x,self.norm)
    def forward(self,ids):
        return self.head(self.features(ids))

    @torch.no_grad()
    def original_state(self):
        """Translate back to the original project's names and interleaved RoPE."""
        c=self.c
        if c.qknorm or c.bigram or c.skip or c.value_res or c.act!='swiglu' or (c.tie and c.emb_scale!=1.):
            raise ValueError('This variant requires model.py')
        embed=self.embed.weight.detach().cpu()*c.emb_scale
        out={'embed.embed':embed,'final_norm.g':self.norm.detach().cpu(),
             'llm_head.w':embed if c.tie else self.head.weight.detach().cpu()}
        for i,b in enumerate(self.blocks):
            key=f'transformerBlocks.{i}.'
            q,k,v=b.qkv.weight.detach().cpu().chunk(3)
            def perm(p):
                return p.view(c.heads,2,c.dim//2,c.width).transpose(1,2).reshape(c.width,c.width)
            one,three=b.up.weight.detach().cpu().chunk(2)
            params={'pre_norm1.g':b.r1,'pre_norm2.g':b.r2,'mha.w_qkv.w':torch.cat((perm(q),perm(k),v)),
                    'mha.w_output.w':b.out.weight,'ffn.w1.w':one,'ffn.w2.w':b.down.weight,'ffn.w3.w':three}
            if c.theta>0:
                params['mha.rope.cos_table']=self.cos[:,0,:]
                params['mha.rope.sin_table']=self.sin[:,0,:]
            out.update({key+k:w.detach().cpu().contiguous() for k,w in params.items()})
        return out

def native_state(data):
    """Accept either the efficient training state or an exported Easy-LLM checkpoint."""
    s=data['model']
    if 'embed.embed' not in s:
        return s
    c=Config(**data['config'])
    out={'embed.weight':s['embed.embed']/c.emb_scale,'norm':s['final_norm.g'],'head.weight':s['llm_head.w']}
    for i in range(c.layers):
        src=f'transformerBlocks.{i}.'
        dst=f'blocks.{i}.'
        q,k,v=s[src+'mha.w_qkv.w'].chunk(3)
        def split(p):
            return p.view(c.heads,c.dim//2,2,c.width).transpose(1,2).reshape(c.width,c.width)
        out[dst+'qkv.weight']=torch.cat((split(q),split(k),v))
        out[dst+'up.weight']=torch.cat((s[src+'ffn.w1.w'],s[src+'ffn.w3.w']))
        for a,b in [('r1','pre_norm1.g'),('r2','pre_norm2.g'),('out.weight','mha.w_output.w'),('down.weight','ffn.w2.w')]:
            out[dst+a]=s[src+b]
    return out

def load(path,device='cpu'):
    data=torch.load(path,map_location='cpu',weights_only=True)
    model=LanguageModel(Config(**data['config']))
    model.load_state_dict(native_state(data),strict=True)
    return model.to(device).eval()
