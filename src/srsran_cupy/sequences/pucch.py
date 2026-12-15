"""PUCCH DM-RS for formats 2, 3 and 4, ordered by OFDM symbol and subcarrier.

Derived from srsRAN Project release_25_10, AGPL-3.0-or-later:
dmrs_pucch_estimator_format2.cpp, dmrs_pucch_estimator_formats3_4.cpp,
pucch_helper.h and pucch_formats3_4_helpers.h. Group and sequence hopping
are disabled (NEITHER). Intra-slot frequency hopping is supported.
"""

from __future__ import annotations

import numpy as np

from .gold import _require_cupy, gold_bits_cpu, gold_bits_gpu, gold_complex_cpu, gold_complex_gpu
from .grid import ReferenceSignals
from .low_papr import low_papr_generate_cpu, low_papr_generate_gpu


# TS 38.211 Table 6.4.1.3.3.2-1, relative to the PUCCH allocation.
_NORMAL = {
    4: (1,), 5: (0, 3), 6: (1, 4), 7: (1, 4), 8: (1, 5), 9: (1, 6),
    10: (2, 7), 11: (2, 7), 12: (2, 8), 13: (2, 9), 14: (3, 10),
}
_ADDITIONAL = {
    10: (1, 3, 6, 8), 11: (1, 3, 6, 9), 12: (1, 4, 7, 10),
    13: (1, 4, 7, 11), 14: (1, 5, 8, 12),
}


def _integer(name, value, low, high):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer")
    if not low <= int(value) <= high:
        raise ValueError(f"{name} must be in [{low}, {high}]")
    return int(value)


def _pucch(
    xp, *, pucch_format: int, slot: int, n_id: int, start_symbol: int, duration: int,
    start_rb: int, n_rbs: int = 1, second_hop_rb: int | None = None,
    additional_dmrs: bool = False, occ_index: int = 0, port: int = 0, symbols_per_slot: int = 14,
) -> ReferenceSignals:
    fmt = _integer("pucch_format", pucch_format, 2, 4)
    ns = _integer("symbols_per_slot", symbols_per_slot, 12, 14)
    if ns not in (12, 14):
        raise ValueError("symbols_per_slot must be 12 or 14")
    slot = _integer("slot", slot, 0, 39 if ns == 12 else 159)
    n_id = _integer("n_id", n_id, 0, 65535 if fmt == 2 else 1023)
    duration = _integer("duration", duration, 1 if fmt == 2 else 4, 2 if fmt == 2 else ns)
    start_symbol = _integer("start_symbol", start_symbol, 0, ns - duration)
    n_rbs = _integer("n_rbs", n_rbs, 1, 1 if fmt == 4 else 16)
    start_rb = _integer("start_rb", start_rb, 0, 275 - n_rbs)
    port = _integer("port", port, 0, 255)
    occ_index = _integer("occ_index", occ_index, 0, 3 if fmt == 4 else 0)
    if not isinstance(additional_dmrs, (bool, np.bool_)):
        raise TypeError("additional_dmrs must be a boolean")
    if fmt == 2 and additional_dmrs:
        raise ValueError("additional_dmrs requires format 3 or 4")
    if second_hop_rb is not None:
        second_hop_rb = _integer("second_hop_rb", second_hop_rb, 0, 275 - n_rbs)
        if duration == 1:
            raise ValueError("second_hop_rb requires at least two OFDM symbols")

    if fmt == 2:
        relative = tuple(range(duration))
    elif duration == 4 and second_hop_rb is not None:
        relative = (0, 2)
    elif additional_dmrs and duration >= 10:
        relative = _ADDITIONAL[duration]
    else:
        relative = _NORMAL[duration]
    symbols = xp.asarray(relative, dtype=xp.int32) + start_symbol
    starts = [
        second_hop_rb if second_hop_rb is not None and i >= duration // 2 else start_rb
        for i in relative
    ]
    rb = xp.asarray(starts, dtype=xp.int32)[:, None]

    if fmt == 2:
        # One seed per symbol. Skip four QPSK samples per unused RB, including
        # after the hop. The Gold offset is expressed in bits.
        seeds = [((ns * slot + start_symbol + l + 1) * (2 * n_id + 1) * (1 << 17)
                  + 2 * n_id) % (1 << 31) for l in relative]
        generate = gold_complex_cpu if xp is np else gold_complex_gpu
        width = n_rbs * 4
        first = min(starts)
        seq = generate(seeds, width + 4 * (max(starts) - first), offset=8 * first,
                       amplitude=2 ** -0.5)
        i = xp.arange(width, dtype=xp.int32)
        values = seq[xp.arange(len(starts))[:, None], 4 * (rb - first) + i]
        carriers = 12 * rb + 1 + 3 * i
    else:
        # The earliest of each group of eight Gold bits is the LSB of n_cs.
        gold = gold_bits_cpu if xp is np else gold_bits_gpu
        bits = gold(n_id, 8 * duration, offset=8 * (ns * slot + start_symbol)).reshape(-1, 8)
        selected = bits[xp.asarray(relative, dtype=xp.int32)]
        n_cs = (selected << xp.arange(8, dtype=xp.int32)).sum(axis=1)
        alpha = (n_cs + (0, 6, 3, 9)[occ_index]) % 12
        # Select a cyclic shift on the device. The twelve possible shifts use
        # the existing Low-PAPR backend without copying n_cs back to the host.
        generate = low_papr_generate_cpu if xp is np else low_papr_generate_gpu
        width = n_rbs * 12
        values = generate(n_id % 30, 0, range(12), 12, width)[alpha]
        carriers = 12 * rb + xp.arange(width, dtype=xp.int32)

    return ReferenceSignals(
        xp.full(values.size, port, dtype=xp.int32), xp.repeat(symbols, width),
        carriers.reshape(-1), values.reshape(-1),
    )


def pucch_dmrs_cpu(**kwargs) -> ReferenceSignals:
    """Generate unit-power PUCCH DM-RS for a single grid port using NumPy.

    Required keywords: pucch_format (2/3/4), slot (in frame), n_id, start_symbol,
    duration, start_rb. Optional: n_rbs=1, second_hop_rb=None, additional_dmrs=False,
    occ_index=0 (format 4), port=0, symbols_per_slot=14. All indices are zero-based.
    The identity is scramblingID0 for format 2 and hoppingID for formats 3/4.
    """
    return _pucch(np, **kwargs)


def pucch_dmrs_gpu(**kwargs) -> ReferenceSignals:
    """CuPy variant of pucch_dmrs_cpu. All result arrays stay on the GPU."""
    return _pucch(_require_cupy(), **kwargs)
