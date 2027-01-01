// Inference-only GroupNorm + SiLU, with the PyTorch 2.8 block reduction order.
// 16 warps per group, distributed over several blocks, then a per-group merge.
// BF16 values are converted losslessly to float for all reductions.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
using BF = __nv_bfloat16;
struct Moment {float mean, sq, count;};

__device__ __forceinline__ Moment merge(Moment a, Moment b) {
    if (b.count == 0.f) return a;
    if (a.count == 0.f) return b;
    float n=a.count+b.count, r=__fdiv_rn(b.count,n);
    float diff=b.mean-a.mean;
    float w=diff*diff*a.count;
    return {fmaf(diff,r,a.mean), fmaf(w,r,a.sq+b.sq), n};
}
__device__ __forceinline__ Moment tree(Moment a) {
    #pragma unroll
    for(int offset=16;offset;offset/=2) {
        Moment b={__shfl_down_sync(0xffffffffu,a.mean,offset),
                  __shfl_down_sync(0xffffffffu,a.sq,offset),
                  __shfl_down_sync(0xffffffffu,a.count,offset)};
        a=merge(a,b);
    }
    return a;
}
__global__ void normalize_params(const Moment* __restrict__ parts, const float* weight, const float* bias,
                                  float2* ab, int c, int channels_per_group, float eps, float2* stats) {
    int lane=threadIdx.x, g=blockIdx.x;
    Moment p=lane<16?parts[g*16+lane]:Moment{0.f,0.f,0.f};
    p=tree(p);
    float m=__shfl_sync(0xffffffffu,p.mean,0);
    float var=__shfl_sync(0xffffffffu,__fdiv_rn(p.sq,p.count),0);
    float inv=rsqrtf(var+eps);
    if (lane==0) stats[g]=make_float2(m,inv);
    if(lane<channels_per_group) {
        int idx=g*channels_per_group+lane;
        float a=inv*weight[idx%c];
        // Match the native implementation on this device. Selected by exact local probe.
#if AFFINE_CONTRACT
        ab[idx]=make_float2(a,fmaf(-a,m,bias[idx%c]));
#else
        ab[idx]=make_float2(a,bias[idx%c]-__fmul_rn(a,m));
#endif
    }
}
__global__ void transform(const BF* __restrict__ x, const float2* __restrict__ ab,
                           BF* __restrict__ y, int count, int spatial) {
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=count)return;
    float2 p=ab[j/spatial];
    float z=fmaf(p.x,__bfloat162float(x[j]),p.y);
    float u=__fdiv_rn(z,1.f+expf(-z));
    y[j]=__float2bfloat16_rn(u);
}
constexpr int U=32;
__global__ void grouped(const BF* __restrict__ x,int size,Moment* __restrict__ parts) {
    const int t=(blockIdx.x%32)*512+(blockIdx.x/32)*blockDim.x+threadIdx.x;
    const int initial=t%512;
    const BF* data=x+size*(t/512)+initial;
    int count=(size+511-initial)/512;
    float m=0.f, s=0.f;
    int k=0;
    BF batch[U],ahead[U];
     {
        if(count>=U) {
            #pragma unroll
            for (int i=0;i<U;i++)batch[i]=data[512*i];
        }
    }
    for(; k+U<=count;k+=U) {
        {
            #pragma unroll
            for(int i=0;i<U;i++)ahead[i]=data[512*(k+(k+2*U<=count?U:0)+i)];
        }
        #pragma unroll
        for(int i=0;i<U;i++){
            float u=__bfloat162float(batch[i]);
            float d=u-m;
            m+=__fdiv_rn(d,float(k+i+1));
            s=fmaf(d,u-m,s);
        }
        {
            #pragma unroll
            for(int i=0;i<U;i++)batch[i]=ahead[i];
        }
    }
    #pragma unroll 1
    for (;k<count;k++) {
        float u=__bfloat162float(data[512*k]);
        float d=u-m;
        m+=__fdiv_rn(d,float(k+1));
        s=fmaf(d,u-m,s);
    }
    Moment part=tree({m,s,float(k)});
    if (!(t&31))parts[t/32]=part;
}
__global__ void fp32_silu(const BF* __restrict__ x,const float2* __restrict__ ab,
                           float* __restrict__ y,int count,int spatial) {
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=count)return;
    float2 p=ab[j/spatial];
    float z=fmaf(p.x,__bfloat162float(x[j]),p.y);
    y[j]=__fdiv_rn(z,1.f+expf(-z));
}

extern "C" int norm_silu(const BF* x,const float* w,const float* b,void* out,Moment* parts,
                     float2* ab,float2* stats,int c,int spatial,float eps,int fp32,cudaStream_t stream) {
    grouped<<<256,64,0,stream>>>(x,spatial*(c/32),parts);
    normalize_params<<<32,32,0,stream>>>(parts,w,b,ab,c,c/32,eps,stats);
    int n=c*spatial;
    if(fp32) fp32_silu<<<(n+255)/256,256,0,stream>>>(x,ab,(float*)out,n,spatial);
    else transform<<<(n+255)/256,256,0,stream>>>(x,ab,(BF*)out,n,spatial);
    return int(cudaGetLastError());
}
