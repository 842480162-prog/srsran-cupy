# Copyright 2021-2025 Software Radio Systems Limited.
# SPDX-License-Identifier: AGPL-3.0-or-later
"""UCI coding and decoding built from the CRC, short-block and Polar modules."""

from ._arrays import array_module, rows
from .crc import crc_append, crc_check
from .polar import polar_allocate, polar_decode, polar_encode_allocated, polar_rate_match
from .short_block import short_block_detect, short_block_encode


def _crc_name(length):
    if length < 12:
        return None
    if length < 20:
        return "CRC6"
    return "CRC11"


def _codeblocks(payload_length, rate_length):
    return int((payload_length >= 360 and rate_length >= 1088) or payload_length >= 1013) + 1


def uci_encode(bits, rate_length, qm=1, *, xp=None):
    """Encode one UCI payload and return rate-matched bits/placeholders."""
    xp = array_module(xp)
    values, single = rows(bits, xp, xp.uint8)
    payload_length = values.shape[-1]
    if not 1 <= payload_length <= 1706 or not 0 < rate_length <= 16384:
        raise ValueError("UCI payload must have 1-1706 bits and encoded length 1-16384")
    if payload_length <= 11:
        if single:
            return short_block_encode(values[0], rate_length, qm, xp=xp)
        return short_block_encode(values, rate_length, qm, xp=xp)
    crc_kind = _crc_name(payload_length)
    block_count = _codeblocks(payload_length, rate_length)
    payload_per_block = payload_length // block_count
    rate_per_block = rate_length // block_count
    outputs = []
    for block_index in range(block_count):
        if block_index == 0:
            filler = payload_length % block_count
            start = 0
            stop = payload_per_block
        else:
            filler = 0
            start = payload_per_block
            stop = payload_length
        prefix = xp.zeros((values.shape[0], filler), dtype=xp.uint8)
        block = xp.concatenate((prefix, values[:, start:stop]), axis=-1)
        protected = crc_append(block, crc_kind, xp=xp)
        allocated = polar_allocate(
            protected, protected.shape[-1], rate_per_block, n_max=10, xp=xp
        )
        encoded = polar_encode_allocated(allocated, xp=xp)
        outputs.append(polar_rate_match(encoded, protected.shape[-1], rate_per_block, ibil=True, xp=xp))
    if rate_length % block_count:
        # TS 38.212 §6.3.1.5 fills the residual transmission positions with zero.
        outputs.append(xp.zeros((values.shape[0], rate_length % block_count), dtype=xp.uint8))
    result = xp.concatenate(outputs, axis=-1)
    return result[0] if single else result


def uci_decode(llr, payload_length, qm=1, *, xp=None):
    """Return (payload, valid), preserving batch shape."""
    xp = array_module(xp)
    soft, single = rows(llr, xp, xp.int8)
    rate_length = soft.shape[-1]
    if not 1 <= payload_length <= 1706 or not 0 < rate_length <= 16384:
        raise ValueError("UCI payload must have 1-1706 bits and encoded length 1-16384")
    if payload_length <= 11:
        decoded, valid = short_block_detect(soft, payload_length, qm, xp=xp)
        return (decoded[0], valid[0]) if single else (decoded, valid)

    crc_kind = _crc_name(payload_length)
    block_count = _codeblocks(payload_length, rate_length)
    payload_per_block = payload_length // block_count
    rate_per_block = rate_length // block_count
    messages = []
    valid = xp.ones(soft.shape[0], dtype=xp.bool_)
    for block_index in range(block_count):
        if block_index == 0:
            filler = payload_length % block_count
            block_payload = payload_per_block
        else:
            filler = 0
            block_payload = payload_length - payload_per_block
        protected_length = filler + block_payload + (6 if crc_kind == "CRC6" else 11)
        decoded = polar_decode(
            soft[:, block_index * rate_per_block : (block_index + 1) * rate_per_block],
            protected_length,
            rate_per_block,
            n_max=10,
            ibil=True,
            xp=xp,
        )
        valid &= crc_check(decoded, crc_kind, xp=xp)
        messages.append(decoded[:, filler : filler + block_payload])
    result = xp.concatenate(messages, axis=-1)
    return (result[0], valid[0]) if single else (result, valid)
