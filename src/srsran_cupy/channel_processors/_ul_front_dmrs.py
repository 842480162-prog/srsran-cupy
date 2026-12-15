"""为开启 transform precoding 的 PUSCH 生成 TS 38.211 low-PAPR 分组序列。

短序列相位表取自 srsRAN release_24_10 的
low_papr_sequence_generator_impl.cpp，Copyright 2021-2024 Software Radio
Systems Limited, AGPL-3.0-or-later。这里只加载标准表。
"""

import json
import math
from pathlib import Path
from functools import lru_cache
from ..common.backend import xp as cp, GPU, to_host


@lru_cache(maxsize=1)
def _tables():
    return json.loads(Path(__file__).with_name('_ul_low_papr.json').read_text(encoding='utf-8'))


def low_papr(length, group):
    """沿用上游设置：不做 group/sequence hopping，v=0，循环移位为零。"""
    if not 0 <= group < 30:
        raise ValueError('invalid low-PAPR group')
    if length in (6, 12, 18, 24):
        arg = cp.asarray(_tables()[str(length)][group], cp.float32)
        return cp.exp(cp.complex64(1j * math.pi / 4) * arg).astype(cp.complex64)
    if length == 30:
        n = cp.arange(length, dtype=cp.int64)
        arg = -((group + 1) * (n + 1) * (n + 2) % 62)
        return cp.exp(cp.complex64(1j * math.pi / 31) * arg.astype(cp.float32)).astype(cp.complex64)
    if length < 36:
        raise ValueError('unsupported low-PAPR sequence size')
    # 主机端只按序列长度选择素数；相位和复数样本由所选数组后端生成。
    prime = next(n for n in range(length - 1, 1, -1) if all(n % d for d in range(2, math.isqrt(n) + 1)))
    q = int(prime * (group + 1) / 31 + .5)
    # 先用 int64 完成整数乘积及取模，再转 float32 求相位，避免丢失整数余数。
    n = cp.arange(length, dtype=cp.int64) % prime
    arg = -(q * n * (n + 1) % (2 * prime))
    return cp.exp(cp.complex64(1j * math.pi / prime) * arg.astype(cp.float32)).astype(cp.complex64)
