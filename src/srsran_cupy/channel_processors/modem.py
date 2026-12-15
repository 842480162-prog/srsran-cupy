"""用选定的 NumPy/CuPy 后端完成加扰、QAM、LLR 量化和 BF16 舍入。

迁移自本地 channel_processors_交付/src/rfai_sch/modem.py，沿用项目 AGPL-3.0 许可。
GPU 保留 GF(2) 跳转与 warp 并行递推，CPU 使用同一 Gold 递推关系。"""

import math
from importlib import import_module

from ..common.backend import GPU, xp as cp

try:
    _sequences = import_module("srsran_cupy.sequences")
except ModuleNotFoundError as exc:
    if exc.name != "srsran_cupy.sequences":
        raise
    _public_gold_bits = None
else:
    # 模块已合入却缺少约定接口时直接报错，不能静默换回私有实现。
    _public_gold_bits = _sequences.gold_bits

_QM = {'QPSK': 2, '16QAM': 4, '64QAM': 6, '256QAM': 8}


def _gold_jump_source():
    """生成 GF(2) 状态跳转矩阵，与序列初值和输出长度无关。

    每个行掩码通过 parity(mask & s) 给出 T*s 的一位，矩阵平方用于合成跳转。
    CUDA 常量只保存这些固定算子，不保存信号样本或序列；不依赖 stream 初始化。
    """
    def compose(left, right):
        rows = []
        for mask in left:
            row = 0
            while mask:
                bit = mask & -mask
                row ^= right[bit.bit_length()-1]
                mask ^= bit
            rows.append(row)
        return rows

    tables = []
    for taps in (0b1001, 0b1111):
        powers = [[1 << (i+1) for i in range(30)] + [taps]]
        for _ in range(29):
            powers.append(compose(powers[-1], powers[-1]))
        skip = [1 << i for i in range(31)]
        for bit in range(11):
            if 1600 & (1 << bit):
                skip = compose(powers[bit], skip)
        tables.append([skip] + powers[10:30])
    entries = []
    for jump in range(21):
        entries.append('{' + ','.join(
            '{' + ','.join(f'{x}u' for x in tables[seq][jump]) + '}'
            for seq in range(2)) + '}')
    return '__constant__ unsigned int jumps[21][2][31] = {' + ','.join(entries) + '};\n'


if GPU:
    _GOLD = cp.RawKernel(_gold_jump_source() + r'''
    __device__ __forceinline__ unsigned int step_a(unsigned int s) {
        return (s >> 1) | (((s ^ (s >> 3)) & 1u) << 30);
    }
    __device__ __forceinline__ unsigned int step_b(unsigned int s) {
        return (s >> 1) | (((s ^ (s >> 1) ^ (s >> 2) ^ (s >> 3)) & 1u) << 30);
    }
    __device__ void jump(unsigned int &a, unsigned int &b, int power) {
        unsigned int aa = 0, bb = 0;
        for (int i = 0; i < 31; ++i) {
            aa |= (__popc(jumps[power][0][i] & a) & 1u) << i;
            bb |= (__popc(jumps[power][1][i] & b) & 1u) << i;
        }
        a = aa; b = bb;
    }
    extern "C" __global__ void gold(unsigned int init, int length, unsigned char* out) {
        // One warp owns 1024 bits. Only its first lane computes the block jump.
        unsigned int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
        int start = warp * 1024u;
        if (start >= length) return;
        int lane = threadIdx.x & 31;
        unsigned int a = 1, b = init;
        if (lane == 0) {
            jump(a, b, 0); // T^1600
            for (int p = 1; warp; ++p, warp >>= 1)
                if (warp & 1u) jump(a, b, p); // T^(1024 * original warp)
        }
        a = __shfl_sync(0xffffffffu, a, 0);
        b = __shfl_sync(0xffffffffu, b, 0);
        if (length <= 32) {
            unsigned int word = (a ^ b) | (((a ^ (a >> 3) ^ b ^ (b >> 1)
                                                 ^ (b >> 2) ^ (b >> 3)) & 1u) << 31);
            if (lane < length) out[lane] = (word >> lane) & 1u;
            return;
        }
        // T_a^31 = I + T_a^3; T_b^31 = I + T_b + T_b^2 + T_b^3.
        // Concatenate the current/next 31 bits to advance by lane (0..31).
        unsigned int b1 = step_b(b), b2 = step_b(b1), b3 = step_b(b2);
        unsigned int a31 = a ^ step_a(step_a(step_a(a)));
        unsigned int b31 = b ^ b1 ^ b2 ^ b3;
        a = ((a >> lane) | (a31 << (31-lane))) & 0x7fffffffu;
        b = ((b >> lane) | (b31 << (31-lane))) & 0x7fffffffu;
        for (int n = start + lane; n < length && n < start + 1024; n += 32) {
            out[n] = (a ^ b) & 1u; // Adjacent lanes write adjacent bytes.
            // T_a^32 = T_a + T_a^4; T_b^32 = T_b + T_b^2 + T_b^3 + T_b^4.
            unsigned int a1 = step_a(a);
            b1 = step_b(b); b2 = step_b(b1); b3 = step_b(b2);
            a = a1 ^ step_a(step_a(step_a(a1)));
            b = b1 ^ b2 ^ b3 ^ step_b(b3);
        }
    }
    ''', 'gold')



def require_array(value, dtype, ndim=1, name='array'):
    if not isinstance(value, cp.ndarray) or value.dtype != cp.dtype(dtype) or value.ndim != ndim:
        raise TypeError(f'{name} must be selected-backend {cp.dtype(dtype)} with ndim={ndim}')
    return value


def gold_bits(c_init, length):
    """生成 TS 38.211 Gold 序列，Nc=1600；用 GF(2) 跳转和 warp 并行递推。

    每次调用在当前设备和 stream 上分配新的 uint8 输出，不缓存序列样本。
    c_init 范围为 [0, 2**31)，length 范围为 [0, 2**30]，允许空序列。
    """
    if type(c_init) is not int or not 0 <= c_init < 2**31 or type(length) is not int or not 0 <= length <= 2**30:
        raise ValueError('invalid Gold initialization/length')
    if _public_gold_bits is not None:
        out = _public_gold_bits(c_init, length)
        require_array(out, cp.uint8, name='public Gold output')
        if out.size != length:
            raise ValueError('public Gold output has wrong length')
        return out
    out = cp.empty(length, dtype=cp.uint8)
    if GPU:
        if length:
            _GOLD(((length + 4095)//4096,), (128,), (cp.uint32(c_init), cp.int32(length), out))
        return out
    a, b = 1, c_init
    for i in range(1600 + length):
        if i >= 1600:
            out[i - 1600] = (a ^ b) & 1
        a = (a >> 1) | (((a ^ (a >> 3)) & 1) << 30)
        b = (b >> 1) | (((b ^ (b >> 1) ^ (b >> 2) ^ (b >> 3)) & 1) << 30)
    return out


def modulate(bits, modulation):
    require_array(bits, cp.uint8, name='bits')
    if modulation not in _QM:
        raise NotImplementedError('unsupported modulation')
    qm = _QM[modulation]
    if bits.size % qm or bool(cp.any(bits > 1)):
        raise ValueError('bits must be 0/1 and divisible by Qm')
    signs = 1 - 2 * bits.reshape(-1, qm).astype(cp.float32)
    # I/Q 比特交替排列，按 TS 38.211 5.1 的嵌套 Gray 幅度构造星座。
    amp = cp.ones((signs.shape[0], 2), cp.float32)
    for level in range(qm//2-1, 0, -1):
        amp = cp.float32(2**(qm//2-level)) - signs[:, 2*level:2*level+2] * amp
    amp *= signs[:, :2] * cp.float32(1/math.sqrt({2:2, 4:10, 6:42, 8:170}[qm]))
    return (amp[:,0] + cp.complex64(1j)*amp[:,1]).astype(cp.complex64)


def demap(symbols, noise_var, modulation):
    """QPSK 软解调，返回 float32 LLR；正值表示比特 0，当前不支持更高阶 QAM。"""
    require_array(symbols, cp.complex64, name='symbols')
    if modulation != 'QPSK':
        raise NotImplementedError('reference demapper currently supports QPSK only')
    if isinstance(noise_var, cp.ndarray):
        if noise_var.dtype != cp.float32 or noise_var.shape not in ((), symbols.shape):
            raise TypeError('noise_var must be float32 scalar or per-symbol selected-backend array')
        var = noise_var
    elif isinstance(noise_var, (int, float)):
        var = cp.asarray(noise_var, dtype=cp.float32)
    else:
        raise TypeError('invalid noise_var')
    if bool(cp.any(cp.isnan(var))) or bool(cp.any(var < 0)) or not bool(cp.all(cp.isfinite(symbols))):
        raise ValueError('invalid symbols or noise variance')
    inv = cp.where(var > 0, 1/cp.where(var > 0, var, cp.float32(1)), cp.float32(0))
    out = cp.empty((symbols.size, 2), cp.float32)
    gain = cp.float32(2*math.sqrt(2))
    out[:,0] = gain * symbols.real * inv
    out[:,1] = gain * symbols.imag * inv
    return out.ravel()


def quantize_reference_llr(llr_float, modulation):
    """按参考 QPSK 范围 +/-24 缩放到 int8 的 +/-120，半整数向远离零的方向舍入。"""
    require_array(llr_float, cp.float32, name='llr_float')
    if modulation != 'QPSK':
        raise NotImplementedError('reference LLR scaling is frozen for QPSK only')
    if bool(cp.any(cp.isnan(llr_float))):
        raise ValueError('NaN LLR')
    scaled = cp.clip(llr_float, -24, 24) * cp.float32(120/24)
    return (cp.sign(scaled)*cp.floor(cp.abs(scaled)+cp.float32(0.5))).astype(cp.int8)


def hard_bits(llr):
    """按 LLR 判决 uint8 比特；沿用参考约定，LLR 为零时判为 1。"""
    if not isinstance(llr, cp.ndarray) or llr.dtype not in (cp.float32, cp.int8):
        raise TypeError('LLR must be selected-backend float32 or int8')
    return (llr <= 0).astype(cp.uint8)


def bf16_compatible(values):
    """将各 float32 分量按 nearest even 舍入到 BF16 精度，返回时保持原存储 dtype。"""
    if not isinstance(values, cp.ndarray) or values.dtype not in (cp.float32, cp.complex64):
        raise TypeError('BF16 adapter requires selected-backend float32/complex64')
    contiguous = cp.ascontiguousarray(values)
    raw = contiguous.view(cp.float32).view(cp.uint32)
    rounded = (raw + cp.uint32(0x7fff) + ((raw >> 16) & 1)) & cp.uint32(0xffff0000)
    return rounded.view(cp.float32).view(values.dtype).reshape(values.shape)
