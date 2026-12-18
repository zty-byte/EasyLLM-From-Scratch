// Optional training-only fused operations. BF16 inputs, FP32 reductions.
// Uses built-in NVRTC intrinsics. No CUDA toolkit headers are needed.
typedef unsigned short bf;
__device__ __forceinline__ float fp(bf v) { return __uint_as_float(((unsigned)v)<<16); }
__device__ __forceinline__ bf halfb(float v) {
  bf r;
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(v));
  return r;
}
__device__ __forceinline__ float sumwarp(float v){
  #pragma unroll
  for(int i=16;i>0;i>>=1) v+=__shfl_xor_sync(0xffffffff,v,i);
  return v;
}
__device__ __forceinline__ float maxwarp(float v){
  #pragma unroll
  for(int i=16;i>0;i>>=1) v=fmaxf(v,__shfl_xor_sync(0xffffffff,v,i));
  return v;
}
template<int N> __device__ __forceinline__ float sumblock(float v){
  __shared__ float part[32];
  v=sumwarp(v);
  int lane=threadIdx.x%32;
  if(lane==0)part[threadIdx.x/32]=v;
  __syncthreads();
  v=lane<N/32 ? part[lane] : 0.f;
  return sumwarp(v);
}
template<int N> __device__ __forceinline__ float maxblock(float v){
  __shared__ float part[32];
  v=maxwarp(v);
  int lane=threadIdx.x%32;
  if(lane==0)part[threadIdx.x/32]=v;
  __syncthreads();
  v=lane<N/32 ? part[lane] : -1e30f;
  return maxwarp(v);
}

extern "C" __global__ void ce(const bf* __restrict__ x, const long long* __restrict__ y,
                              bf* __restrict__ g, float* __restrict__ loss){
  const int row=blockIdx.x, tid=threadIdx.x, target=(int)y[row];
  constexpr int N=512,K=(VOCAB+N-1)/N;
  x+=row*VOCAB; g+=row*VOCAB;
  float vals[K],mx=-1.e30f,sm=0.f;
  #pragma unroll
  for(int i=0;i<K;++i){
    int j=i*N+tid;
    vals[i]=j<VOCAB ? fp(x[j]) : -1.e30f;
    mx=fmaxf(vals[i],mx);
  }
  mx=maxblock<N>(mx);
  #pragma unroll
  for(int i=0;i<K;++i){
    vals[i]=__expf(vals[i]-mx);
    sm+=vals[i];
  }
  sm=sumblock<N>(sm);
  if(tid==0) loss[row]=(mx-fp(x[target]))+logf(sm);
  const float inv=1.f/sm, scale=1.f/(float)gridDim.x;
  #pragma unroll
  for(int i=0;i<K;++i){
    int j=i*N+tid;
    if(j<VOCAB) g[j]=halfb((vals[i]*inv-(float)(j==target))*scale);
  }
}

// Report the student's ordinary next-token NLL. Back-propagate the exact
// convex blend of the hard and teacher cross-entropy gradients (tau=1).
extern "C" __global__ void kd(const bf* __restrict__ x, const long long* __restrict__ y,
        const bf* __restrict__ teacher,bf* __restrict__ g,float* __restrict__ loss,float alpha){
  const int row=blockIdx.x, tid=threadIdx.x, target=(int)y[row];
  constexpr int N=512,K=(VOCAB+N-1)/N;
  x+=row*VOCAB; teacher+=row*VOCAB; g+=row*VOCAB;
  float a[K],b[K], ma=-1.e30f, mb=-1.e30f, sa=0.f,sb=0.f;
  #pragma unroll
  for(int i=0;i<K;++i){
    int j=i*N+tid;
    a[i]=j<VOCAB ? fp(x[j]) : -1.e30f;
    b[i]=j<VOCAB ? fp(teacher[j]) : -1.e30f;
    ma=fmaxf(a[i],ma); mb=fmaxf(b[i],mb);
  }
  ma=maxblock<N>(ma);
  __syncthreads();
  mb=maxblock<N>(mb);
  #pragma unroll
  for(int i=0;i<K;++i){
    a[i]=__expf(a[i]-ma);
    b[i]=__expf(b[i]-mb);
    sa+=a[i];sb+=b[i];
  }
  sa=sumblock<N>(sa);
  __syncthreads();
  sb=sumblock<N>(sb);
  if(tid==0) loss[row]=(ma-fp(x[target]))+logf(sa);
  const float ia=1.f/sa, ib=alpha/sb, scale=1.f/(float)gridDim.x;
  #pragma unroll
  for(int i=0;i<K;++i){
    int j=i*N+tid;
    if(j<VOCAB) g[j]=halfb((a[i]*ia-b[i]*ib-(1.f-alpha)*(float)(j==target))*scale);
  }
}

extern "C" __global__ void norm_fwd(const float* __restrict__ x,const float* __restrict__ w,
                                     bf* __restrict__ y,float* __restrict__ r){
  const int row=blockIdx.x, tid=threadIdx.x;
  constexpr int N=128,K=WIDTH/N;
  x+=row*WIDTH; y+=row*WIDTH;
  float u[K],ss=0.f;
  #pragma unroll
  for(int i=0;i<K;++i){
    float v=x[i*N+tid]; u[i]=v; ss+=v*v;
  }
  float a=rsqrtf(sumblock<N>(ss)*(1.f/WIDTH)+1e-5f);
  if(tid==0) r[row]=a;
  #pragma unroll
  for(int i=0;i<K;++i){
    int j=i*N+tid;
    y[j]=halfb(u[i]*a*w[j]);
  }
}
extern "C" __global__ void norm_bwd(const float* __restrict__ x,const float* __restrict__ w,
                                     const bf* __restrict__ dy,const float* __restrict__ r,
                                     float* __restrict__ dx,float* __restrict__ dw){
  const int row=blockIdx.x,tid=threadIdx.x;
  constexpr int N=128,K=WIDTH/N;
  x+=row*WIDTH; dy+=row*WIDTH; dx+=row*WIDTH; dw+=row*WIDTH;
  float u[K],du[K],ss=0.f,a=r[row];
  #pragma unroll
  for(int i=0;i<K;++i){
    int j=i*N+tid;
    float g=fp(dy[j]);
    u[i]=x[j]*a; du[i]=g*w[j]; ss+=u[i]*du[i];
    dw[j]=u[i]*g;
  }
  float z=sumblock<N>(ss)*(1.f/WIDTH);
  #pragma unroll
  for(int i=0;i<K;++i) dx[i*N+tid]=a*(du[i]-z*u[i]);
}
extern "C" __global__ void rotary(const bf* __restrict__ x, const float* __restrict__ co,
                                   const float* __restrict__ si, bf* __restrict__ y,int sign,int time){
  // Per-token half-split rotation with head dimension HD and fused QKV layout.
  const int row=blockIdx.x;
  const int base=row*3*WIDTH;
  const int tcbase=(row%time)*(HD/2);
  for(int i=threadIdx.x;i<WIDTH;i+=blockDim.x){
    const int j=base+(i/(HD/2))*HD+i%(HD/2), col=tcbase+i%(HD/2);
    float a=fp(x[j]),b=fp(x[j+HD/2]),c=co[col],s=si[col]*sign;
    y[j]=halfb(a*c-b*s);
    y[j+HD/2]=halfb(b*c+a*s);
    y[base+2*WIDTH+i]=x[base+2*WIDTH+i];
  }
}
extern "C" __global__ void gate_fwd(const bf* __restrict__ x,bf* __restrict__ y){
  const int row=blockIdx.x;
  x+=row*FF*2; y+=row*FF;
  for(int i=threadIdx.x;i<FF;i+=blockDim.x){
    float u=fp(x[i]),v=fp(x[i+FF]);
    y[i]=halfb((u*v)/(1.f+__expf(-u)));
  }
}
extern "C" __global__ void gate_bwd(const bf* __restrict__ x,const bf* __restrict__ dy,bf* __restrict__ dx){
  const int row=blockIdx.x;
  x+=row*FF*2; dy+=row*FF; dx+=row*FF*2;
  for(int i=threadIdx.x;i<FF;i+=blockDim.x){
    float u=fp(x[i]),v=fp(x[i+FF]),s=1.f/(1.f+__expf(-u)),g=fp(dy[i])*s;
    dx[i]=halfb(g*v*(1.f+u*(1.f-s)));
    dx[i+FF]=halfb(g*u);
  }
}
