"""Optional Windows BF16 training kernels, built with PyTorch's bundled NVRTC.
Inference and exact validation always use the portable PyTorch implementation.
"""
import ctypes as ct
import sys
from pathlib import Path
import torch

VP=ct.c_void_p
P=ct.byref
I=ct.c_int
S=ct.c_size_t

def check(code):
    if code!=0: raise RuntimeError(f'CUDA/NVRTC error {code}')

def compile_ops(c):
    if sys.platform!='win32':
        raise RuntimeError('Remove --kernels on non-Windows platforms')
    lib=Path(torch.__file__).parent/'lib'
    dll=next(d for d in lib.glob('nvrtc64_*.dll') if not d.name.endswith('.alt.dll'))
    nv=ct.CDLL(str(dll))
    driver=ct.WinDLL('nvcuda.dll')
    src=Path(__file__).with_name('ops.cu').read_bytes()
    major,minor=torch.cuda.get_device_capability()
    flags=[f'--gpu-architecture=sm_{major}{minor}','--std=c++17',f'-DWIDTH={c.width}',f'-DHD={c.dim}',f'-DFF={c.hidden}',f'-DVOCAB={c.vocab}']
    args=(ct.c_char_p*len(flags))(*[s.encode() for s in flags])
    program=VP()
    check(nv.nvrtcCreateProgram(P(program),src,b'ops.cu',0,None,None))
    status=nv.nvrtcCompileProgram(program,len(flags),args)
    size=S()
    if status:
        check(nv.nvrtcGetProgramLogSize(program,P(size)))
        buf=ct.create_string_buffer(size.value)
        check(nv.nvrtcGetProgramLog(program,buf))
        raise RuntimeError(buf.value.decode(errors='replace'))
    check(nv.nvrtcGetCUBINSize(program,P(size)))
    code=ct.create_string_buffer(size.value)
    check(nv.nvrtcGetCUBIN(program,code))
    check(nv.nvrtcDestroyProgram(P(program)))
    mod=VP()
    check(driver.cuModuleLoadData(P(mod),code))
    return driver,mod

class Kernels:
    def __init__(self,c):
        assert c.dim%2==0 and c.width%128==0
        self.c=c
        self.dev=torch.cuda.current_device()
        self.driver,self.module=compile_ops(c)
        self.ctx=VP()
        check(self.driver.cuCtxGetCurrent(P(self.ctx)))
        assert self.ctx.value
        self.functions={}
        for name in ['ce','kd','norm_fwd','norm_bwd','rotary','gate_fwd','gate_bwd']:
            ptr=VP()
            check(self.driver.cuModuleGetFunction(P(ptr),self.module,name.encode()))
            self.functions[name]=ptr
    def launch(self,name,rows,threads,*params):
        # A PyTorch autograd worker may not have attached the primary CUDA
        # context yet. Use the same context as the module and tensor allocator.
        here=VP()
        check(self.driver.cuCtxGetCurrent(P(here)))
        if here.value is None: check(self.driver.cuCtxSetCurrent(self.ctx))
        else: assert here.value==self.ctx.value
        raw=[]
        for p in params:
            if isinstance(p,int):
                raw.append(I(p))
            elif isinstance(p,float):
                raw.append(ct.c_float(p))
            else:
                assert p.is_cuda and p.get_device()==self.dev and p.is_contiguous()
                raw.append(VP(p.data_ptr()))
        pointers=(VP*len(params))(*[ct.addressof(x) for x in raw])
        check(self.driver.cuLaunchKernel(self.functions[name],I(rows),1,1,I(threads),1,1,0,
                                         VP(torch.cuda.current_stream().cuda_stream),pointers,None))
    def rms(self,x,w):
        assert x.dtype==w.dtype==torch.float32 and x.size(-1)==w.numel()==self.c.width
        return RMS.apply(x,w,self)
    def rope(self,x,tables):
        assert x.dtype==torch.bfloat16 and x.shape[-3:]==(3,self.c.heads,self.c.dim)
        co,si=tables
        assert co.dtype==si.dtype==torch.float32 and co.shape==si.shape and co.size(-1)==self.c.dim//2 and co.size(0)>=x.size(1)
        return Rotary.apply(x,co,si,self)
    def swiglu(self,x):
        assert x.dtype==torch.bfloat16 and x.size(-1)==self.c.hidden*2
        return Gate.apply(x,self)
    def loss_grad(self,x,y,teacher=None,alpha=0.):
        assert x.dtype==torch.bfloat16 and x.ndim==2 and x.size(1)==self.c.vocab
        assert y.dtype==torch.long and y.numel()==x.size(0)
        gradient=torch.empty_like(x)
        loss=torch.empty(x.size(0),dtype=torch.float32,device=x.device)
        if teacher is not None:
            assert teacher.dtype==x.dtype and teacher.shape==x.shape and 0.<alpha<=1.
            self.launch('kd',x.size(0),512,x,y,teacher,gradient,loss,float(alpha))
        else:
            self.launch('ce',x.size(0),512,x,y,gradient,loss)
        return loss.mean(),gradient

class RMS(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,w,k):
        n=x.numel()//x.size(-1)
        r=x.new_empty(n)
        y=torch.empty_like(x,dtype=torch.bfloat16)
        k.launch('norm_fwd',n,128,x,w,y,r)
        ctx.save_for_backward(x,w,r)
        ctx.k=k
        return y
    @staticmethod
    def backward(ctx,dy):
        x,w,r=ctx.saved_tensors
        dx,dw=torch.empty_like(x),torch.empty_like(x)
        assert dy.dtype==torch.bfloat16
        ctx.k.launch('norm_bwd',r.numel(),128,x,w,dy.contiguous(),r,dx,dw)
        return dx,dw.view(-1,w.numel()).sum(0),None

class Rotary(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,co,si,k):
        y=torch.empty_like(x)
        k.launch('rotary',x.size(0)*x.size(1),256,x,co,si,y,1,x.size(1))
        ctx.save_for_backward(co,si)
        ctx.k=k
        return y
    @staticmethod
    def backward(ctx,dy):
        co,si=ctx.saved_tensors
        dx=torch.empty_like(dy,memory_format=torch.contiguous_format)
        assert dy.dtype==torch.bfloat16
        ctx.k.launch('rotary',dy.size(0)*dy.size(1),256,dy.contiguous(),co,si,dx,-1,dy.size(1))
        return dx,None,None,None

class Gate(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,k):
        y=x.new_empty((*x.shape[:-1],x.size(-1)//2))
        k.launch('gate_fwd',y.numel()//k.c.hidden,256,x,y)
        ctx.save_for_backward(x)
        ctx.k=k
        return y
    @staticmethod
    def backward(ctx,dy):
        x,=ctx.saved_tensors
        dx=torch.empty_like(x)
        assert dy.dtype==torch.bfloat16
        ctx.k.launch('gate_bwd',dy.numel()//ctx.k.c.hidden,256,x,dy.contiguous(),dx)
        return dx,None
