"""在 CUDA 上处理信道编码数据，各 CB 由独立 CTA 译码；主机端不做载荷比特运算。"""

from functools import lru_cache
from ...common.backend import xp as cp

SOURCE = r'''
extern "C" __global__ void recover(const signed char* x, const int* idx,
 float* y, int unique, int E, int z) {
 int t=blockIdx.x*blockDim.x+threadIdx.x;
 if(t>=unique) return;
 int v=0;
 for(int j=t;j<E;j+=unique) {
  int a=x[j];
  if(v==-a) v=0;
  else if(v==127 || v==-127) {}
  else if(a==127 || a==-127) v=a;
  else {v+=a;v=v>120?120:v<-120?-120:v;}
 }
 y[idx[t]+2*z]=v;
}
extern "C" __global__ void crc(const unsigned char* x, unsigned char* y,
 int n, int width, unsigned int poly) {
 if(threadIdx.x || blockIdx.x) return;
 unsigned int reg=0, mask=(1u<<width)-1;
 for(int i=0;i<n;i++) {
   unsigned int top=((reg>>(width-1))&1)^x[i];
   reg=(reg<<1)&mask; if(top) reg^=poly;
 }
 for(int i=0;i<width;i++) y[i]=(reg>>(width-1-i))&1;
}
extern "C" __global__ void encode(const unsigned char* msg, const int* h,
 unsigned char* cw, unsigned char* tmp, int z, int m, int n) {
 int t=threadIdx.x, k=n-m;
 if(t<z) {
  for(int j=0;j<k;j++) cw[j*z+t]=msg[j*z+t];
  unsigned char v=0;
  for(int r=0;r<4;r++) for(int j=0;j<k;j++) {
    int s=h[r*n+j]; if(s>=0) v^=msg[j*z+(t+s)%z];
  }
  tmp[t]=v;
 }
 __syncthreads();
 if(t<z) {
  int shift=h[2*n+k]<0?h[n+k]:h[2*n+k];
  cw[k*z+t]=tmp[(t+z-shift%z)%z];
 }
 __syncthreads();
 for(int r=0;r<3;r++) {
  if(t<z) {
   unsigned char v=0;
   for(int j=0;j<k+r+1;j++) {
    int s=h[r*n+j]; if(s>=0) v^=cw[j*z+(t+s)%z];
   }
   cw[(k+r+1)*z+t]=v;
  }
  __syncthreads();
 }
 for(int r=4;r<m;r++) {
  if(t<z) {
   unsigned char v=0;
   for(int j=0;j<k+4;j++) {
    int s=h[r*n+j]; if(s>=0) v^=cw[j*z+(t+s)%z];
   }
   cw[(k+r)*z+t]=v;
  }
  __syncthreads();
 }
}
extern "C" __global__ void decode(double* L, const signed char* fixed, float* R, const int* h,
 unsigned char* out, int* info, int z, int m, int n, int k_valid,
 int maxiter, int early, float alpha) {
 int t=threadIdx.x, k=(n-m)*z;
 __shared__ int bad;
 for(int it=0;it<maxiter;it++) {
  for(int r=0;r<m;r++) {
   if(t<z) {
    float min1=1e20f,min2=1e20f; int arg=-1, sign=0;
    for(int j=0;j<n;j++) {
     int s=h[r*n+j]; if(s<0) continue;
     int idx=j*z+(t+s)%z, ri=(r*n+j)*z+t;
     double q=fixed[idx]?fixed[idx]*1e6:L[idx]-R[ri];
     float a=fabs(q);
     sign^=(q<0); if(a<min1){min2=min1;min1=a;arg=j;}
     else if(a<min2) min2=a;
    }
    for(int j=0;j<n;j++) {
     int s=h[r*n+j]; if(s<0) continue;
     int idx=j*z+(t+s)%z, ri=(r*n+j)*z+t;
     double q=fixed[idx]?fixed[idx]*1e6:L[idx]-R[ri];
     // Bound messages, not their sum: clipping L destroys L-R extrinsics.
     // Keep the previous 1e6 scale, well above the finite channel range.
     float v=fminf(1e6f,alpha*(j==arg?min2:min1));
     if(sign^(q<0)) v=-v;
     R[ri]=v;
     L[idx]=fixed[idx]?fixed[idx]*1e6:q+v;
    }
   }
   __syncthreads();
  }
  if(t==0) bad=0;
  __syncthreads();
  if(t<z) {
   int count=0;
   for(int r=0;r<m;r++) {
    int parity=0;
    for(int j=0;j<n;j++) {
     int s=h[r*n+j]; if(s>=0) parity^=(L[j*z+(t+s)%z]<=0);
    }
    count+=parity;
   }
   if(count) atomicAdd(&bad,count);
  }
  __syncthreads();
  if(t==0){info[0]=it+1;info[1]=bad;}
  if(early && bad==0) break;
 }
 if(t<z) for(int j=0;j<n-m;j++) out[j*z+t]=(L[j*z+t]<=0);
}
// Keep decode above as a frozen dense reference with its original signature.
// Edge order within each row is ascending column, exactly as in decode.
extern "C" __global__ void decode_sparse(double* L, const signed char* fixed,
 float* R, const int* rows, const int* cols, const int* shifts,
 unsigned char* out, int* info, int z, int m, int n, int edges,
 int maxiter, int early, float alpha) {
 int t=threadIdx.x, k=(n-m)*z, cb=blockIdx.x;
 L+=cb*n*z; fixed+=cb*n*z; R+=cb*edges*z;
 out+=cb*k; info+=cb*2;
 __shared__ int bad;
 for(int it=0;it<maxiter;it++) {
  for(int r=0;r<m;r++) {
   if(t<z) {
    float min1=1e20f,min2=1e20f; int arg=-1, sign=0;
    for(int e=rows[r];e<rows[r+1];e++) {
     int idx=cols[e]*z+(t+shifts[e])%z, ri=e*z+t;
     double q=fixed[idx]?fixed[idx]*1e6:L[idx]-R[ri];
     float a=fabs(q);
     sign^=(q<0); if(a<min1){min2=min1;min1=a;arg=e;}
     else if(a<min2) min2=a;
    }
    for(int e=rows[r];e<rows[r+1];e++) {
     int idx=cols[e]*z+(t+shifts[e])%z, ri=e*z+t;
     double q=fixed[idx]?fixed[idx]*1e6:L[idx]-R[ri];
     float v=fminf(1e6f,alpha*(e==arg?min2:min1));
     if(sign^(q<0)) v=-v;
     R[ri]=v;
     L[idx]=fixed[idx]?fixed[idx]*1e6:q+v;
    }
   }
   __syncthreads();
  }
  if(t==0) bad=0;
  __syncthreads();
  if(t<z) {
   int count=0;
   for(int r=0;r<m;r++) {
    int parity=0;
    for(int e=rows[r];e<rows[r+1];e++)
     parity^=(L[cols[e]*z+(t+shifts[e])%z]<=0);
    count+=parity;
   }
   if(count) atomicAdd(&bad,count);
  }
  __syncthreads();
  if(t==0){info[0]=it+1;info[1]=bad;}
  if(early && bad==0) break;
 }
 if(t<z) for(int j=0;j<n-m;j++) out[j*z+t]=(L[j*z+t]<=0);
}
extern "C" __global__ void prepare_decode(const float* input, double* L,
 signed char* fixed, int total, int nz, int k, int kp) {
 int t=blockIdx.x*blockDim.x+threadIdx.x;
 if(t>=total) return;
 float a=input[t]; int j=t%nz;
 int f=(j>=kp && j<k)?1:(a==127?1:a==-127?-1:0);
 fixed[t]=f; L[t]=f?f*1e6:(double)a;
}
// All CBs of a TB share the circular buffer; only E and offset vary.
// Deinterleave on read, then reproduce recover's ordered saturated sum.
extern "C" __global__ void recover_batch(const signed char* x, float* y,
 int unique, int first, int lo, int gap, int z, int nz,
 int q, int ebase, int extra, int short_cbs) {
 int t=blockIdx.x*blockDim.x+threadIdx.x, cb=blockIdx.y;
 if(t>=unique) return;
 int E=ebase+(cb>=short_cbs?extra:0);
 int offset=cb*ebase+(cb>short_cbs?(cb-short_cbs)*extra:0);
 int v=0;
 for(int j=t;j<E;j+=unique) {
  int a=x[offset+(j%(E/q))*q+j/(E/q)];
  if(v==-a) v=0;
  else if(v==127 || v==-127) {}
  else if(a==127 || a==-127) v=a;
  else {v+=a;v=v>120?120:v<-120?-120:v;}
 }
 int rank=(first+t)%unique;
 int idx=rank<lo?rank:rank+gap;
 y[cb*nz+idx+2*z]=v;
}
extern "C" __global__ void fill_recovered(float* y, int total, int nz,
 int kp, int k) {
 int t=blockIdx.x*blockDim.x+threadIdx.x;
 if(t<total) {int j=t%nz; if(j>=kp && j<k) y[t]=127;}
}
extern "C" __global__ void crc_check_blocks(const unsigned char* x,
 int* ok, int stride, int length, int width, unsigned int poly) {
 if(threadIdx.x) return;
 x+=blockIdx.x*stride;
 unsigned int reg=0, mask=(1u<<width)-1;
 for(int i=0;i<length;i++) {
  unsigned int top=((reg>>(width-1))&1)^x[i];
  reg=(reg<<1)&mask; if(top) reg^=poly;
 }
 ok[blockIdx.x]=(reg==0);
}
extern "C" __global__ void llr_stats(const signed char* x, int* stats, int n) {
 int nonzero=0, fixed=0, invalid=0;
 for(int t=blockIdx.x*blockDim.x+threadIdx.x;t<n;t+=gridDim.x*blockDim.x) {
  int a=x[t], mag=a<0?-a:a;
  nonzero+=(a!=0); fixed+=(mag==127); invalid+=(mag>120 && mag!=127);
 }
 for(int d=16;d;d/=2) {
  nonzero+=__shfl_down_sync(0xffffffff,nonzero,d);
  fixed+=__shfl_down_sync(0xffffffff,fixed,d);
  invalid+=__shfl_down_sync(0xffffffff,invalid,d);
 }
 if((threadIdx.x&31)==0) {
  atomicAdd(stats,nonzero); atomicAdd(stats+1,fixed); atomicAdd(stats+2,invalid);
 }
}
'''
@lru_cache(maxsize=32)
def kernel(name):
    return cp.RawKernel(SOURCE, name, options=('--std=c++11',))
