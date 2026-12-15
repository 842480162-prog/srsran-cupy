"""双后端 NR 短块 ML 译码器，基于 srsRAN release_24_10（AGPL-3.0+）。

静态基序列来自 TS 38.212 table 5.3.3.3-1，取自随附的
short_block_encoder_impl.cpp。运行时不读取上游源码或参考数据。
GPU 使用原饱和累加 kernel，CPU 按相同顺序逐周期累加。
"""

from functools import lru_cache
from ..common.backend import xp as cp, GPU, to_host

_BASIS = [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1], [1, 1, 0, 0, 1, 1, 0, 0, 1, 0, 0, 1, 0, 1, 0, 1, 1, 0, 1, 0, 0, 1, 0, 1, 1, 1, 0, 1, 0, 0, 1, 0], [0, 1, 0, 1, 1, 0, 1, 0, 0, 1, 1, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 1, 1, 1, 1, 1, 0], [0, 0, 1, 1, 1, 0, 0, 1, 1, 1, 0, 0, 1, 1, 0, 0, 0, 1, 1, 0, 0, 1, 0, 0, 1, 0, 1, 1, 0, 1, 1, 0], [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0], [0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 0, 1, 1, 1, 0, 0, 0, 1, 1, 0, 0, 1, 1, 1, 0], [0, 0, 0, 0, 1, 1, 0, 1, 1, 0, 1, 0, 1, 1, 1, 1, 0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 0, 1, 0, 1, 1, 0], [0, 0, 1, 1, 0, 1, 1, 1, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 1, 1, 0, 1, 1, 1, 1, 1, 0], [0, 1, 1, 0, 0, 0, 1, 0, 1, 1, 1, 0, 1, 1, 0, 1, 1, 0, 0, 0, 0, 1, 0, 1, 1, 0, 1, 1, 0, 0, 1, 0], [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 0, 1, 0, 0, 0, 0, 1, 0]]

if GPU:
    _DEMATCH = cp.RawKernel(r'''
    extern "C" __global__ void dematch(const signed char* in, float* out, int e, int n) {
        int j=threadIdx.x;
        if(j>=n) return;
        int v=0;
        for(int i=j;i<e;i+=n) {
            v += (int)in[i];
            v = max(-120,min(120,v));
        }
        out[j]=(float)v;
    }
    ''', 'dematch')
else:
    _DEMATCH = None


@lru_cache(maxsize=100)
def _table(n,device):
    # 沿用上游的 bit reverse 顺序，消息第 0 位对应最低有效位。
    bits=((cp.arange(1<<n,dtype=cp.int32)[:,None] >> cp.arange(n,dtype=cp.int32))&1).astype(cp.float32)
    basis=cp.asarray(_BASIS[:n],dtype=cp.float32)
    # Orin 上的短块路径不依赖 cuBLAS 句柄。每项最多累加 11 个 0/1。
    products = cp.sum(bits[:, :, None] * basis, axis=1) if GPU else bits @ basis
    return bits.astype(cp.uint8), (1-2*(products.astype(cp.int32)&1)).astype(cp.float32)


def _scores(table, values):
    # 至多 32 项，码字为 ±1，饱和后的整数 LLR 可用 float32 精确求和。
    return cp.sum(table * values, axis=1) if GPU else table @ values


def decode_short(llr,n,q):
    """对 1..11 bit UCI 撤销速率匹配并译码，返回后端比特数组、有效标志和检测度量。"""
    if not 1<=n<=11: raise ValueError('short-block length must be 1..11')
    if llr.size < q or (n>2 and llr.size<=n):
        raise ValueError('insufficient encoded short-block bits')
    period=q if n==1 else 3*q if n==2 else 32
    tmp=cp.empty(period,dtype=cp.float32)
    if GPU:
        _DEMATCH((1,),(32,),(llr,tmp,int(llr.size),period))
    else:
        # 按周期依次饱和相加；一次总和后裁剪会改变混合正负 LLR 的判决。
        acc = cp.zeros(period, dtype=cp.int32)
        for offset in range(0, int(llr.size), period):
            part = llr[offset:offset + period]
            acc[:part.size] = cp.clip(acc[:part.size] + part.astype(cp.int32), -120, 120)
        tmp[:] = acc
    nonzero=bool(cp.any(llr).item())
    if not nonzero:
        return cp.ones(n,dtype=cp.uint8),False,0.0
    if n==1:
        # 解复用器已修正 y 占位位；沿用上游检测方式，
        # 只用每个 Qm 宽速率匹配周期的首位作单比特判决。
        return (tmp[:1]<=0).astype(cp.uint8),True,1.0
    if n==2:
        sums=cp.stack((tmp[0]+tmp[q+1],tmp[1]+tmp[2*q],tmp[q]+tmp[2*q+1]))
        table=cp.asarray([[1,1,1],[-1,1,-1],[1,-1,-1],[-1,-1,1]],dtype=cp.float32)
        scores=_scores(table, sums)
        best=cp.argmax(scores)
        bits=((best>>cp.arange(2,dtype=cp.int32))&1).astype(cp.uint8)
        peak=cp.max(scores)**2
        den=3*cp.sum(sums*sums)-peak
        metric=float(cp.where(den==0,cp.inf,2*peak/cp.where(den==0,1,den)).item())
    else:
        bits_table,table=_table(n,int(llr.device.id) if GPU else -1)
        scores=_scores(table, tmp)
        best=cp.argmax(scores)
        bits=bits_table[best].copy()
        peak=cp.max(scores)**2
        den=32*cp.sum(tmp*tmp)-peak
        metric=float(cp.where(den==0,cp.inf,31*peak/cp.where(den==0,1,den)).item())
    threshold=(0,0,12,14,16,18,20,22,24,26,29)[n-1]
    # 完全匹配时度量可能为无穷；导出为有限值，以便写入合法 JSON。
    finite_metric=metric if metric!=float('inf') else 1.0e30
    return cp.ascontiguousarray(bits),bool(metric>threshold),finite_metric
