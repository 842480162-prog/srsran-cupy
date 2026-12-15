"""旧交付 CUDA 核的 NumPy 实现，保持运算顺序、精度和固定 LLR 语义。

LDPC 基图与编码步骤沿用 srsRAN release_24_10；来源及许可证见 NOTICE.md。
此模块不读取测试向量或参考输出。
"""

import numpy as np


def _crc_value(x, width, poly):
    reg = 0
    mask = (1 << width) - 1
    for bit in x:
        top = ((reg >> (width - 1)) & 1) ^ int(bit)
        reg = (reg << 1) & mask
        if top:
            reg ^= poly
    return reg


def _crc(x, y, n, width, poly):
    reg = _crc_value(x[:n], width, poly)
    y[:] = [(reg >> (width - 1 - i)) & 1 for i in range(width)]


def _crc_check_blocks(x, ok, stride, length, width, poly):
    for cb in range(ok.size):
        ok[cb] = _crc_value(x.ravel()[cb*stride:cb*stride+length], width, poly) == 0


def _encode(msg, h, cw, tmp, z, m, n):
    k = n - m
    full = cw.reshape(n, z)
    full[:k] = msg.reshape(k, z)
    tmp.fill(0)
    for r in range(4):
        for j in range(k):
            if h[r, j] >= 0:
                tmp ^= np.roll(full[j], -int(h[r, j]))
    shift = h[1, k] if h[2, k] < 0 else h[2, k]
    full[k] = np.roll(tmp, int(shift))
    for r in list(range(3)) + list(range(4, m)):
        v = np.zeros(z, np.uint8)
        for j in range(k+r+1 if r < 3 else k+4):
            if h[r, j] >= 0:
                v ^= np.roll(full[j], -int(h[r, j]))
        full[k+r+1 if r < 3 else k+r] = v


def _ordered_sum(x, unique):
    # 每轮同时处理不同循环位置；同一位置的观测仍按原始顺序合并。
    v = np.zeros(unique, np.int32)
    for start in range(0, x.size, unique):
        a = x[start:start+unique].astype(np.int32)
        old = v[:a.size]
        cancel = old == -a
        fixed = np.abs(old) == 127
        incoming = np.abs(a) == 127
        old[:] = np.where(cancel, 0, np.where(fixed, old,
                            np.where(incoming, a, np.clip(old+a, -120, 120))))
    return v


def _recover(x, idx, y, unique, e, z):
    y[idx+2*z] = _ordered_sum(x[:e], unique)


def _recover_batch(x, y, unique, first, lo, gap, z, nz, q, ebase, extra, short):
    rank = (first + np.arange(unique)) % unique
    idx = np.where(rank < lo, rank, rank+gap) + 2*z
    for cb in range(y.shape[0]):
        e = ebase + (extra if cb >= short else 0)
        offset = cb*ebase + max(0, cb-short)*extra
        deinterleaved = x[offset:offset+e].reshape(-1, q).T.ravel()
        y[cb, idx] = _ordered_sum(deinterleaved, unique)


def _fill_recovered(y, total, nz, kp, k):
    y.reshape(-1, nz)[:, kp:k] = 127


def _prepare_decode(x, L, fixed, total, nz, k, kp):
    f = fixed.reshape(-1, nz)
    a = x.reshape(-1, nz)
    f[:] = np.where(a == 127, 1, np.where(a == -127, -1, 0))
    f[:, kp:k] = 1
    L[:] = np.where(f.ravel() != 0, f.ravel().astype(np.float64)*1e6, a.ravel())


def _decode_sparse(L, fixed, R, rows, cols, shifts, out, info,
                   z, m, n, edges, maxiter, early, alpha):
    t = np.arange(z)
    # 行内每条边在 z 个提升位置上独立，按原核的列顺序选第一个最小值。
    indices = [cols[rows[r]:rows[r+1], None]*z +
               (t+shifts[rows[r]:rows[r+1], None]) % z for r in range(m)]
    for cb in range(out.shape[0]):
        l = L.reshape(-1, n*z)[cb]
        f = fixed.reshape(-1, n*z)[cb]
        messages = R.reshape(-1, edges, z)[cb]
        for it in range(maxiter):
            for r, idx in enumerate(indices):
                old = messages[rows[r]:rows[r+1]]
                q = np.where(f[idx] != 0, f[idx].astype(np.float64)*1e6, l[idx]-old)
                a = np.abs(q).astype(np.float32)
                arg = np.argmin(a, axis=0)
                min1 = a[arg, t].copy()
                a[arg, t] = np.float32(1e20)
                min2 = a.min(axis=0)
                sign = np.logical_xor.reduce(q < 0, axis=0)
                v = np.minimum(np.float32(1e6), alpha*np.where(
                    np.arange(idx.shape[0])[:, None] == arg, min2, min1))
                v = np.where(sign ^ (q < 0), -v, v).astype(np.float32)
                old[:] = v
                l[idx] = np.where(f[idx] != 0, f[idx].astype(np.float64)*1e6, q+v)
            bad = sum(int(np.count_nonzero(np.logical_xor.reduce(l[idx] <= 0, axis=0)))
                      for idx in indices)
            info[cb*2:cb*2+2] = (it+1, bad)
            if early and bad == 0:
                break
        out[cb] = l[:(n-m)*z] <= 0


def _llr_stats(x, stats, n):
    mag = np.abs(x[:n].astype(np.int16))
    stats[:] = (np.count_nonzero(mag), np.count_nonzero(mag == 127),
                np.count_nonzero((mag > 120) & (mag != 127)))


_KERNELS = dict(crc=_crc, crc_check_blocks=_crc_check_blocks, encode=_encode,
                recover=_recover, recover_batch=_recover_batch,
                fill_recovered=_fill_recovered, prepare_decode=_prepare_decode,
                decode_sparse=_decode_sparse, llr_stats=_llr_stats)


def kernel(name):
    """复用流水线的 launch 形式；NumPy 路径不创建 CUDA 对象。"""
    fn = _KERNELS[name]
    def launch(grid, block, args):
        return fn(*args)
    return launch
