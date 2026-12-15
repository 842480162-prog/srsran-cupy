# Copyright 2021-2025 Software Radio Systems Limited (upstream reference and basis table).
# SPDX-License-Identifier: AGPL-3.0-or-later
"""NR short-block coding and srsRAN correlation detection."""

from functools import lru_cache

from ._arrays import array_module, llr_add, rows, xor_reduce


PLACEHOLDER_REPEAT = 254
PLACEHOLDER_ONE = 255
_MIN_LLR = (2, 3, 9, 10, 11, 12, 13, 14, 14, 15, 17)
_THRESHOLD = (0, 0, 12, 14, 16, 18, 20, 22, 24, 26, 29)
_BASIS = tuple(
    tuple(int(bit) for bit in row)
    for row in (
        "11111111111111111111111111111111",
        "11001100100101011010010111010010",
        "01011010011100001000100110111110",
        "00111001110011000110010010110110",
        "00000111110000111110001110001110",
        "00000000001111111111000001111110",
        "00100110011100011011100011001110",
        "00001101101011110010001011010110",
        "00110111000110000100001110111110",
        "01100010111011011000010110110010",
        "11111111111111110000111101000010",
    )
)


def _symbol_order(qm):
    if qm not in (1, 2, 4, 6, 8):
        raise ValueError("Expected 1, 2, 4, 6, or 8 bits per modulation symbol")


def short_block_encode(bits, output_length, qm=1, *, xp=None):
    """Encode one or a batch of 1-11-bit words. Preserve modulation placeholders."""
    _symbol_order(qm)
    xp = array_module(xp)
    bits, single = rows(bits, xp, xp.uint8)
    size = bits.shape[-1]
    minimum = qm if size <= 2 else size + 1
    if not 1 <= size <= 11 or output_length < minimum:
        raise ValueError("Invalid input or rate-matched short-block length")
    if size == 1:
        block = xp.full((bits.shape[0], qm), PLACEHOLDER_ONE, dtype=xp.uint8)
        block[:, 0] = bits[:, 0]
        if qm > 1:
            block[:, 1] = PLACEHOLDER_REPEAT
    elif size == 2:
        c0, c1 = bits[:, 0], bits[:, 1]
        c2 = c0 ^ c1
        block = xp.full((bits.shape[0], 3 * qm), PLACEHOLDER_ONE, dtype=xp.uint8)
        block[:, 0] = c0
        block[:, 1] = c1
        if qm == 1:
            block[:, 2] = c2
        else:
            block[:, qm] = c2
            block[:, qm + 1] = c0
            block[:, 2 * qm] = c1
            block[:, 2 * qm + 1] = c2
    else:
        basis = xp.asarray(_BASIS[:size], dtype=xp.uint8)
        block = xor_reduce(bits[..., None] & basis, 1, xp)
    result = block[:, xp.arange(output_length) % block.shape[-1]]
    return result[0] if single else result


@lru_cache(maxsize=9)
def _even_codebook(size):
    table = []
    for index in range(1 << (size - 1)):
        row = [0] * 32
        for bit in range(1, size):
            if index & (1 << (bit - 1)):
                row = [a ^ b for a, b in zip(row, _BASIS[bit])]
        table.append(tuple(1 - 2 * bit for bit in row))
    return tuple(table)


def _recover(soft, width, xp):
    block = xp.zeros((soft.shape[0], width), dtype=xp.int8)
    first = min(width, soft.shape[-1])
    block[:, :first] = soft[:, :first]
    for start in range(width, soft.shape[-1], width):
        part = soft[:, start : start + width]
        prefix = block[:, : part.shape[-1]]
        prefix[...] = llr_add(prefix, part, xp)
    return block.astype(xp.int32)


def short_block_detect(llr, message_length, qm=1, *, xp=None):
    """Return (bits, valid) from signed int8 LLRs, preserving batch shape."""
    _symbol_order(qm)
    if not 1 <= message_length <= 11:
        raise ValueError("Short-block message length must be between 1 and 11")
    xp = array_module(xp)
    soft, single = rows(llr, xp, xp.int8)
    size = message_length
    enough = xp.count_nonzero(soft, axis=-1) >= _MIN_LLR[size - 1]
    if size <= 2 and soft.shape[-1] < qm:
        enough = xp.zeros_like(enough)
    width = (qm if size == 1 else 3 * qm) if size <= 2 else 32
    block = _recover(soft, width, xp)
    if size == 1:
        bits = (block[:, :1] <= 0).astype(xp.uint8)
        valid = enough
    else:
        if size == 2:
            if qm > 1:
                block = block[:, [0, 1, qm]] + block[:, [qm + 1, 2 * qm, 2 * qm + 1]]
            table = ((1, 1, 1), (-1, 1, -1), (1, -1, -1), (-1, -1, 1))
        else:
            table = _even_codebook(size)
        signs = xp.asarray(table, dtype=xp.int8)
        # Accumulate across codeword positions in int32, including on the GPU.
        correlations = xp.sum(block[:, None, :] * signs, axis=-1, dtype=xp.int32)
        score = correlations if size == 2 else xp.abs(correlations)
        index = xp.argmax(score, axis=-1)
        selected = correlations[xp.arange(block.shape[0]), index]
        word = index if size == 2 else 2 * index + (selected < 0)
        bits = ((word[:, None] >> xp.arange(size)) & 1).astype(xp.uint8)
        peak_squared = selected * selected
        norm_squared = xp.sum(block * block, axis=-1, dtype=xp.int32)
        numerator = (block.shape[-1] - 1) * peak_squared
        denominator = block.shape[-1] * norm_squared - peak_squared
        # A perfect nonzero correlation gives +inf. A zero-energy block is invalid.
        valid = enough & (numerator > _THRESHOLD[size - 1] * denominator)
    bits = xp.where(enough[:, None], bits, xp.uint8(1))
    return (bits[0], valid[0]) if single else (bits, valid)
