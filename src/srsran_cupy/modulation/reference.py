from __future__ import annotations

import numpy as np


def gold_sequence_reference(
    c_init: int,
    length: int,
    offset: int = 0,
    nc_skip: int = 1600,
) -> np.ndarray:
    if length < 0:
        raise ValueError(f"length must be non-negative, got {length}")
    if offset < 0:
        raise ValueError(f"offset must be non-negative, got {offset}")
    if nc_skip < 0:
        raise ValueError(f"nc_skip must be non-negative, got {nc_skip}")
    if length == 0:
        return np.empty(0, dtype=np.uint8)
    total = nc_skip + offset + length
    buf_len = max(total, 31)
    x1 = bytearray(buf_len)
    x2 = bytearray(buf_len)
    x1[0] = 1
    masked = int(c_init) & 0x7FFFFFFF
    for idx in range(31):
        x2[idx] = (masked >> idx) & 1
    for n in range(total - 31):
        x1[n + 31] = x1[n + 3] ^ x1[n]
        x2[n + 31] = x2[n + 3] ^ x2[n + 2] ^ x2[n + 1] ^ x2[n]
    start = nc_skip + offset
    x1_view = np.frombuffer(x1, dtype=np.uint8, count=length, offset=start)
    x2_view = np.frombuffer(x2, dtype=np.uint8, count=length, offset=start)
    return np.bitwise_xor(x1_view, x2_view).astype(np.uint8)


def pi_2_bpsk_reference(bits: np.ndarray) -> np.ndarray:
    arr = np.asarray(bits, dtype=np.uint8).ravel() & np.uint8(1)
    if arr.size == 0:
        return np.empty(0, dtype=np.complex64)
    indices = np.arange(arr.size, dtype=np.int64)
    signed = 1.0 - 2.0 * arr.astype(np.float64)
    base = (signed + 1j * signed) / np.sqrt(2.0)
    phase = np.where((indices % 2) == 0, 1.0 + 0.0j, 0.0 + 1.0j)
    return (base * phase).astype(np.complex64)


def scramble_reference(bits: np.ndarray, c_init: int, offset: int = 0) -> np.ndarray:
    arr = np.asarray(bits, dtype=np.uint8).ravel() & np.uint8(1)
    seq = gold_sequence_reference(c_init, int(arr.size), offset=offset)
    return np.bitwise_xor(arr, seq).astype(np.uint8)


def descramble_soft_reference(soft_bits: np.ndarray, c_init: int, offset: int = 0) -> np.ndarray:
    arr = np.asarray(soft_bits, dtype=np.int8).ravel()
    seq = gold_sequence_reference(c_init, int(arr.size), offset=offset)
    safe = np.maximum(arr, np.int8(-127))
    return np.where(seq != 0, -safe, safe).astype(np.int8)
