# -*- coding: utf-8 -*-
"""
3GPP & srsRAN Selected Precoding Codebooks + TPMI Selection (NumPy / CuPy).

Reference C++ sources (srsRAN_Project release_25_10, AGPL-3.0-or-later):
- include/srsran/ran/precoding/precoding_codebooks.h
- lib/ran/precoding/precoding_codebooks.cpp
- include/srsran/ran/pusch/pusch_tpmi_select.h
- lib/ran/pusch/pusch_tpmi_select.cpp
- include/srsran/ran/pusch/tx_scheme_configuration.h

Covers BOTH:
1) Generic / DL Type-I SP & Identity codebooks (`precoding_codebooks.cpp`, TS 38.214 Tables 5.2.2.2.1-1,5..8)
   - Positive phase convention (`std::polar(scaling, rad)` -> cos(rad) + 1j * sin(rad))
   - Total matrix power = 1.0 across all generic/Type-I SP codebooks
2) UL PUSCH codebooks (`pusch_tpmi_select.cpp`, TS 38.211 Tables 6.3.1.5-1,3,4,5,6,7)
   - Stacked codebook tensors + batched MMSE SINR evaluation using cuBLAS-free elementwise reductions
"""

from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from srsran_cupy.common.backend import to_host, xp

from .precoding_constants import MAX_NOF_LAYERS, MAX_NOF_PORTS
from .precoding_weight_matrix import PrecodingWeightMatrix


# =============================================================================
# 1. Generic / Downlink Codebooks (srsran::precoding_codebooks)
# =============================================================================

def _create_horizontal_beam(
    nof_elements: int,
    phase_increment_rad: float,
    initial_phase_rad: float,
    scaling: float,
) -> Any:
    """Create horizontal beam coefficients matching srsran::create_horizontal_beam."""
    idx = xp.arange(nof_elements, dtype=xp.float32)
    phases = xp.float32(initial_phase_rad) + idx * xp.float32(phase_increment_rad)
    real = xp.float32(scaling) * xp.cos(phases)
    imag = xp.float32(scaling) * xp.sin(phases)
    return (real + xp.complex64(1j) * imag).astype(xp.complex64)


def make_single_port() -> PrecodingWeightMatrix:
    """Construct precoder for a single transmit port (1 layer, 1 port)."""
    return make_one_layer_one_port(1, 0)


def make_one_layer_one_port(nof_ports: int, i_port: int) -> PrecodingWeightMatrix:
    """Construct precoder mapping 1 layer onto a single selected port among `nof_ports`."""
    if not (1 <= nof_ports <= MAX_NOF_PORTS):
        raise ValueError("nof_ports {} out of range [1, {}]".format(nof_ports, MAX_NOF_PORTS))
    if not (0 <= i_port < nof_ports):
        raise ValueError("i_port {} out of range [0, {})".format(i_port, nof_ports))

    w = xp.zeros((1, nof_ports), dtype=xp.complex64)
    w[0, i_port] = np.complex64(1.0 + 0.0j)
    return PrecodingWeightMatrix(1, nof_ports, w)


def make_one_layer_all_ports(nof_ports: int) -> PrecodingWeightMatrix:
    """Construct precoder mapping 1 layer equally across all `nof_ports` (1/sqrt(nof_ports))."""
    if not (1 <= nof_ports <= MAX_NOF_PORTS):
        raise ValueError("nof_ports {} out of range [1, {}]".format(nof_ports, MAX_NOF_PORTS))

    weight = np.float32(1.0 / math.sqrt(float(nof_ports)))
    w = xp.full((1, nof_ports), weight, dtype=xp.complex64)
    return PrecodingWeightMatrix(1, nof_ports, w)


def make_identity(nof_streams: int) -> PrecodingWeightMatrix:
    """Construct scaled identity precoder `(nof_streams, nof_streams)` with `1/sqrt(nof_streams)` diagonal.

    Total matrix power = `1.0` (`1/nof_streams` per layer), matching srsran::make_identity.
    """
    if not (1 <= nof_streams <= MAX_NOF_LAYERS):
        raise ValueError("nof_streams {} out of range [1, {}]".format(nof_streams, MAX_NOF_LAYERS))

    scale = np.float32(1.0 / math.sqrt(float(nof_streams)))
    w = xp.eye(nof_streams, dtype=xp.complex64) * scale
    return PrecodingWeightMatrix(nof_streams, nof_streams, w)


def make_one_layer_two_ports(i_codebook: int) -> PrecodingWeightMatrix:
    """TS 38.214 Table 5.2.2.2.1-1 for 1 layer, 2 ports (`i_codebook` in {0, 1, 2, 3})."""
    if not (0 <= i_codebook <= 3):
        raise ValueError("i_codebook {} out of range [0, 3]".format(i_codebook))

    s = 1.0 / math.sqrt(2.0)
    table = (
        (s, s),
        (s, 1j * s),
        (s, -s),
        (s, -1j * s),
    )
    w = xp.asarray([table[i_codebook]], dtype=xp.complex64)
    return PrecodingWeightMatrix(1, 2, w)


def make_two_layer_two_ports(i_codebook: int) -> PrecodingWeightMatrix:
    """TS 38.214 Table 5.2.2.2.1-1 for 2 layers, 2 ports (`i_codebook` in {0, 1}).

    Total matrix power = 1.0 (0.5 per layer), matching srsran::make_two_layer_two_ports.
    """
    if not (0 <= i_codebook <= 1):
        raise ValueError("i_codebook {} out of range [0, 1]".format(i_codebook))

    if i_codebook == 0:
        mat = ((0.5, 0.5), (0.5, -0.5))
    else:
        mat = ((0.5, 0.5), (0.5j, -0.5j))
    w = xp.asarray(mat, dtype=xp.complex64)
    return PrecodingWeightMatrix(2, 2, w)


def make_one_layer_four_ports_type1_sp_mode1(
    beam_azimuth_id: int,
    pol_shift_id: int,
) -> PrecodingWeightMatrix:
    """TS 38.214 Table 5.2.2.2.1-5: 1 layer, 4 ports Type-I single panel mode 1."""
    O_1 = 4
    N_1 = 2
    nof_beams = O_1 * N_1
    nof_pol_shifts = 4

    if not (0 <= beam_azimuth_id < nof_beams):
        raise ValueError("beam_azimuth_id {} out of range [0, {})".format(beam_azimuth_id, nof_beams))
    if not (0 <= pol_shift_id < nof_pol_shifts):
        raise ValueError("pol_shift_id {} out of range [0, {})".format(pol_shift_id, nof_pol_shifts))

    scaling = 0.5
    phase_increment_rad = 2.0 * math.pi * float(beam_azimuth_id) / float(nof_beams)
    pol_phase_shift_rad = (math.pi / 2.0) * float(pol_shift_id)

    w = xp.zeros((1, 4), dtype=xp.complex64)
    w[0, 0:2] = _create_horizontal_beam(N_1, phase_increment_rad, 0.0, scaling)
    w[0, 2:4] = _create_horizontal_beam(N_1, phase_increment_rad, pol_phase_shift_rad, scaling)
    return PrecodingWeightMatrix(1, 4, w)


def make_two_layer_four_ports_type1_sp_mode1(
    beam_azimuth_id: int,
    beam_offset_id: int,
    pol_shift_id: int,
) -> PrecodingWeightMatrix:
    """TS 38.214 Table 5.2.2.2.1-6: 2 layers, 4 ports Type-I single panel mode 1."""
    O_1 = 4
    N_1 = 2
    nof_beams = O_1 * N_1
    nof_pol_shifts = 2

    if not (0 <= beam_azimuth_id < nof_beams):
        raise ValueError("beam_azimuth_id {} out of range [0, {})".format(beam_azimuth_id, nof_beams))
    if not (0 <= beam_offset_id <= 1):
        raise ValueError("beam_offset_id {} out of range [0, 1]".format(beam_offset_id))
    if not (0 <= pol_shift_id < nof_pol_shifts):
        raise ValueError("pol_shift_id {} out of range [0, {})".format(pol_shift_id, nof_pol_shifts))

    scaling = 0.5 / math.sqrt(2.0)
    k1 = 0 if beam_offset_id == 0 else O_1
    phase_inc_l0 = 2.0 * math.pi * float(beam_azimuth_id) / float(nof_beams)
    phase_inc_l1 = 2.0 * math.pi * float(beam_azimuth_id + k1) / float(nof_beams)
    pol_phase_shift_rad = (math.pi / 2.0) * float(pol_shift_id)

    w = xp.zeros((2, 4), dtype=xp.complex64)
    w[0, 0:2] = _create_horizontal_beam(N_1, phase_inc_l0, 0.0, scaling)
    w[0, 2:4] = _create_horizontal_beam(N_1, phase_inc_l0, pol_phase_shift_rad, scaling)
    w[1, 0:2] = _create_horizontal_beam(N_1, phase_inc_l1, 0.0, scaling)
    w[1, 2:4] = _create_horizontal_beam(N_1, phase_inc_l1, pol_phase_shift_rad + math.pi, scaling)
    return PrecodingWeightMatrix(2, 4, w)


def make_three_layer_four_ports_type1_sp(
    beam_azimuth_id: int,
    pol_shift_id: int,
) -> PrecodingWeightMatrix:
    """TS 38.214 Table 5.2.2.2.1-7: 3 layers, 4 ports Type-I single panel."""
    O_1 = 4
    N_1 = 2
    nof_beams = O_1 * N_1
    nof_pol_shifts = 2

    if not (0 <= beam_azimuth_id < nof_beams):
        raise ValueError("beam_azimuth_id {} out of range [0, {})".format(beam_azimuth_id, nof_beams))
    if not (0 <= pol_shift_id < nof_pol_shifts):
        raise ValueError("pol_shift_id {} out of range [0, {})".format(pol_shift_id, nof_pol_shifts))

    scaling = 1.0 / math.sqrt(12.0)
    k1 = O_1
    phase_inc_0 = 2.0 * math.pi * float(beam_azimuth_id) / float(nof_beams)
    phase_inc_1 = 2.0 * math.pi * float(beam_azimuth_id + k1) / float(nof_beams)
    pol_phase_shift_rad = (math.pi / 2.0) * float(pol_shift_id)

    w = xp.zeros((3, 4), dtype=xp.complex64)
    w[0, 0:2] = _create_horizontal_beam(N_1, phase_inc_0, 0.0, scaling)
    w[0, 2:4] = _create_horizontal_beam(N_1, phase_inc_0, pol_phase_shift_rad, scaling)
    w[2, 0:2] = _create_horizontal_beam(N_1, phase_inc_0, 0.0, scaling)
    w[2, 2:4] = _create_horizontal_beam(N_1, phase_inc_0, pol_phase_shift_rad + math.pi, scaling)
    w[1, 0:2] = _create_horizontal_beam(N_1, phase_inc_1, 0.0, scaling)
    w[1, 2:4] = _create_horizontal_beam(N_1, phase_inc_1, pol_phase_shift_rad, scaling)
    return PrecodingWeightMatrix(3, 4, w)


def make_four_layer_four_ports_type1_sp(
    beam_azimuth_id: int,
    pol_shift_id: int,
) -> PrecodingWeightMatrix:
    """TS 38.214 Table 5.2.2.2.1-8: 4 layers, 4 ports Type-I single panel."""
    O_1 = 4
    N_1 = 2
    nof_beams = O_1 * N_1
    nof_pol_shifts = 2

    if not (0 <= beam_azimuth_id < nof_beams):
        raise ValueError("beam_azimuth_id {} out of range [0, {})".format(beam_azimuth_id, nof_beams))
    if not (0 <= pol_shift_id < nof_pol_shifts):
        raise ValueError("pol_shift_id {} out of range [0, {})".format(pol_shift_id, nof_pol_shifts))

    scaling = 0.25
    k1 = O_1
    phase_inc_0 = 2.0 * math.pi * float(beam_azimuth_id) / float(nof_beams)
    phase_inc_1 = 2.0 * math.pi * float(beam_azimuth_id + k1) / float(nof_beams)
    pol_phase_shift_rad = (math.pi / 2.0) * float(pol_shift_id)

    w = xp.zeros((4, 4), dtype=xp.complex64)
    w[0, 0:2] = _create_horizontal_beam(N_1, phase_inc_0, 0.0, scaling)
    w[0, 2:4] = _create_horizontal_beam(N_1, phase_inc_0, pol_phase_shift_rad, scaling)
    w[2, 0:2] = _create_horizontal_beam(N_1, phase_inc_0, 0.0, scaling)
    w[2, 2:4] = _create_horizontal_beam(N_1, phase_inc_0, pol_phase_shift_rad + math.pi, scaling)
    w[1, 0:2] = _create_horizontal_beam(N_1, phase_inc_1, 0.0, scaling)
    w[1, 2:4] = _create_horizontal_beam(N_1, phase_inc_1, pol_phase_shift_rad, scaling)
    w[3, 0:2] = _create_horizontal_beam(N_1, phase_inc_1, 0.0, scaling)
    w[3, 2:4] = _create_horizontal_beam(N_1, phase_inc_1, pol_phase_shift_rad + math.pi, scaling)
    return PrecodingWeightMatrix(4, 4, w)


# =============================================================================
# 2. Uplink PUSCH Codebooks & TPMI Selection (pusch_tpmi_select.cpp)
# =============================================================================

_SQRT1_2 = 1.0 / math.sqrt(2.0)
_SQRT1_2J = 1j * _SQRT1_2
_SQRT1_8 = _SQRT1_2 / 2.0
_SQRT1_8J = 1j * _SQRT1_8
_SQRT1_12 = 0.2886751345948129
_SQRT1_12J = 1j * _SQRT1_12
_DOT5 = 0.5
_DOT5J = 0.5j
_DOT25 = 0.25
_DOT25J = 0.25j
_ZERO = 0.0

_RAW_CODEBOOK_1L_2P = (
    (_SQRT1_2, _ZERO),
    (_ZERO, _SQRT1_2),
    (_SQRT1_2, _SQRT1_2),
    (_SQRT1_2, -_SQRT1_2),
    (_SQRT1_2, _SQRT1_2J),
    (_SQRT1_2, -_SQRT1_2J),
)

_RAW_CODEBOOK_1L_4P = (
    (_DOT5, _ZERO, _ZERO, _ZERO),
    (_ZERO, _DOT5, _ZERO, _ZERO),
    (_ZERO, _ZERO, _DOT5, _ZERO),
    (_ZERO, _ZERO, _ZERO, _DOT5),
    (_DOT5, _ZERO, _DOT5, _ZERO),
    (_DOT5, _ZERO, -_DOT5, _ZERO),
    (_DOT5, _ZERO, _DOT5J, _ZERO),
    (_DOT5, _ZERO, -_DOT5J, _ZERO),
    (_ZERO, _DOT5, _ZERO, _DOT5),
    (_ZERO, _DOT5, _ZERO, -_DOT5),
    (_ZERO, _DOT5, _ZERO, _DOT5J),
    (_ZERO, _DOT5, _ZERO, -_DOT5J),
    (_DOT5, _DOT5, _DOT5, _DOT5),
    (_DOT5, _DOT5, _DOT5J, _DOT5J),
    (_DOT5, _DOT5, -_DOT5, -_DOT5),
    (_DOT5, _DOT5, -_DOT5J, -_DOT5J),
    (_DOT5, _DOT5J, _DOT5, _DOT5J),
    (_DOT5, _DOT5J, _DOT5J, -_DOT5),
    (_DOT5, _DOT5J, -_DOT5, -_DOT5J),
    (_DOT5, _DOT5J, -_DOT5J, _DOT5),
    (_DOT5, -_DOT5, _DOT5, -_DOT5),
    (_DOT5, -_DOT5, _DOT5J, -_DOT5J),
    (_DOT5, -_DOT5, -_DOT5, _DOT5),
    (_DOT5, -_DOT5, -_DOT5J, _DOT5J),
    (_DOT5, -_DOT5J, _DOT5, -_DOT5J),
    (_DOT5, -_DOT5J, _DOT5J, _DOT5),
    (_DOT5, -_DOT5J, -_DOT5, _DOT5J),
    (_DOT5, -_DOT5J, -_DOT5J, -_DOT5),
)

_RAW_CODEBOOK_2L_2P = (
    (_SQRT1_2, _ZERO, _ZERO, _SQRT1_2),
    (_DOT5, _DOT5, _DOT5, -_DOT5),
    (_DOT5, _DOT5, _DOT5J, -_DOT5J),
)

_RAW_CODEBOOK_2L_4P = (
    (_DOT5, _ZERO, _ZERO, _DOT5, _ZERO, _ZERO, _ZERO, _ZERO),
    (_DOT5, _ZERO, _ZERO, _ZERO, _ZERO, _DOT5, _ZERO, _ZERO),
    (_DOT5, _ZERO, _ZERO, _ZERO, _ZERO, _ZERO, _ZERO, _DOT5),
    (_ZERO, _ZERO, _DOT5, _ZERO, _ZERO, _DOT5, _ZERO, _ZERO),
    (_ZERO, _ZERO, _DOT5, _ZERO, _ZERO, _ZERO, _ZERO, _DOT5),
    (_ZERO, _ZERO, _ZERO, _ZERO, _DOT5, _ZERO, _ZERO, _DOT5),
    (_DOT5, _ZERO, _ZERO, _DOT5, _DOT5, _ZERO, _ZERO, -_DOT5J),
    (_DOT5, _ZERO, _ZERO, _DOT5, _DOT5, _ZERO, _ZERO, _DOT5J),
    (_DOT5, _ZERO, _ZERO, _DOT5, -_DOT5J, _ZERO, _ZERO, _DOT5),
    (_DOT5, _ZERO, _ZERO, _DOT5, -_DOT5J, _ZERO, _ZERO, -_DOT5),
    (_DOT5, _ZERO, _ZERO, _DOT5, -_DOT5, _ZERO, _ZERO, -_DOT5J),
    (_DOT5, _ZERO, _ZERO, _DOT5, -_DOT5, _ZERO, _ZERO, _DOT5J),
    (_DOT5, _ZERO, _ZERO, _DOT5, _DOT5J, _ZERO, _ZERO, _DOT5),
    (_DOT5, _ZERO, _ZERO, _DOT5, _DOT5J, _ZERO, _ZERO, -_DOT5),
    (_SQRT1_8, _SQRT1_8, _SQRT1_8, _SQRT1_8, _SQRT1_8, -_SQRT1_8, _SQRT1_8, -_SQRT1_8),
    (_SQRT1_8, _SQRT1_8, _SQRT1_8, _SQRT1_8, _SQRT1_8J, -_SQRT1_8J, _SQRT1_8J, -_SQRT1_8J),
    (_SQRT1_8, _SQRT1_8, _SQRT1_8J, _SQRT1_8J, _SQRT1_8, -_SQRT1_8, _SQRT1_8J, -_SQRT1_8J),
    (_SQRT1_8, _SQRT1_8, _SQRT1_8J, _SQRT1_8J, _SQRT1_8J, -_SQRT1_8J, -_SQRT1_8, _SQRT1_8),
    (_SQRT1_8, _SQRT1_8, -_SQRT1_8, -_SQRT1_8, _SQRT1_8, -_SQRT1_8, -_SQRT1_8, _SQRT1_8),
    (_SQRT1_8, _SQRT1_8, -_SQRT1_8, -_SQRT1_8, _SQRT1_8J, -_SQRT1_8J, -_SQRT1_8J, _SQRT1_8J),
    (_SQRT1_8, _SQRT1_8, -_SQRT1_8J, -_SQRT1_8J, _SQRT1_8, -_SQRT1_8, -_SQRT1_8J, _SQRT1_8J),
    (_SQRT1_8, _SQRT1_8, -_SQRT1_8J, -_SQRT1_8J, _SQRT1_8J, -_SQRT1_8J, _SQRT1_8, -_SQRT1_8),
)

_RAW_CODEBOOK_3L_4P = (
    (_DOT5, _ZERO, _ZERO, _ZERO, _DOT5, _ZERO, _ZERO, _ZERO, _DOT5, _ZERO, _ZERO, _ZERO),
    (_DOT5, _ZERO, _ZERO, _ZERO, _DOT5, _ZERO, _DOT5, _ZERO, _ZERO, _ZERO, _ZERO, _DOT5),
    (_DOT5, _ZERO, _ZERO, _ZERO, _DOT5, _ZERO, -_DOT5, _ZERO, _ZERO, _ZERO, _ZERO, _DOT5),
    (_SQRT1_12, _SQRT1_12, _SQRT1_12, _SQRT1_12, -_SQRT1_12, _SQRT1_12, _SQRT1_12, _SQRT1_12, -_SQRT1_12, _SQRT1_12, -_SQRT1_12, -_SQRT1_12),
    (_SQRT1_12, _SQRT1_12, _SQRT1_12, _SQRT1_12, -_SQRT1_12, _SQRT1_12, _SQRT1_12J, _SQRT1_12J, -_SQRT1_12J, _SQRT1_12J, -_SQRT1_12J, -_SQRT1_12J),
    (_SQRT1_12, _SQRT1_12, _SQRT1_12, -_SQRT1_12, _SQRT1_12, -_SQRT1_12, _SQRT1_12, _SQRT1_12, -_SQRT1_12, -_SQRT1_12, _SQRT1_12, _SQRT1_12),
    (_SQRT1_12, _SQRT1_12, _SQRT1_12, -_SQRT1_12, _SQRT1_12, -_SQRT1_12, _SQRT1_12J, _SQRT1_12J, -_SQRT1_12J, -_SQRT1_12J, _SQRT1_12J, _SQRT1_12J),
)

_RAW_CODEBOOK_4L_4P = (
    (_DOT5, _ZERO, _ZERO, _ZERO, _ZERO, _DOT5, _ZERO, _ZERO, _ZERO, _ZERO, _DOT5, _ZERO, _ZERO, _ZERO, _ZERO, _DOT5),
    (_SQRT1_8, _SQRT1_8, _ZERO, _ZERO, _ZERO, _ZERO, _SQRT1_8, _SQRT1_8, _SQRT1_8, -_SQRT1_8, _ZERO, _ZERO, _ZERO, _ZERO, _SQRT1_8, -_SQRT1_8),
    (_SQRT1_8, _SQRT1_8, _ZERO, _ZERO, _ZERO, _ZERO, _SQRT1_8, _SQRT1_8, _SQRT1_8J, -_SQRT1_8J, _ZERO, _ZERO, _ZERO, _ZERO, _SQRT1_8J, -_SQRT1_8J),
    (_DOT25, _DOT25, _DOT25, _DOT25, _DOT25, -_DOT25, _DOT25, -_DOT25, _DOT25, _DOT25, -_DOT25, -_DOT25, _DOT25, -_DOT25, -_DOT25, _DOT25),
    (_DOT25, _DOT25, _DOT25, _DOT25, _DOT25, -_DOT25, _DOT25, -_DOT25, _DOT25J, _DOT25J, -_DOT25J, -_DOT25J, _DOT25J, -_DOT25J, -_DOT25J, _DOT25J),
)


def _build_pusch_table(
    raw_entries: Tuple[Tuple[complex, ...], ...], nof_layers: int, nof_ports: int
) -> List[PrecodingWeightMatrix]:
    return [PrecodingWeightMatrix.from_cpp_flat_list(entry, nof_layers, nof_ports) for entry in raw_entries]


_PUSCH_CODEBOOKS = None  # type: Optional[Dict[Tuple[int, int], Tuple[List[PrecodingWeightMatrix], Any]]]


def _ensure_pusch_codebooks() -> Dict[Tuple[int, int], Tuple[List[PrecodingWeightMatrix], Any]]:
    global _PUSCH_CODEBOOKS
    if _PUSCH_CODEBOOKS is None:
        specs = (
            ((1, 2), _RAW_CODEBOOK_1L_2P),
            ((1, 4), _RAW_CODEBOOK_1L_4P),
            ((2, 2), _RAW_CODEBOOK_2L_2P),
            ((2, 4), _RAW_CODEBOOK_2L_4P),
            ((3, 4), _RAW_CODEBOOK_3L_4P),
            ((4, 4), _RAW_CODEBOOK_4L_4P),
        )
        built = {}
        for (nl, np_), raw in specs:
            mats = _build_pusch_table(raw, nl, np_)
            stacked = xp.stack([m.data for m in mats], axis=0)  # (N_tpmi, nl, np_)
            built[(nl, np_)] = (mats, stacked)
        _PUSCH_CODEBOOKS = built
    return _PUSCH_CODEBOOKS


def get_pusch_codebook(nof_layers: int, nof_ports: int) -> List[PrecodingWeightMatrix]:
    """Return list of PrecodingWeightMatrix (each shape `(nof_layers, nof_ports)`) for UL PUSCH."""
    tables = _ensure_pusch_codebooks()
    key = (int(nof_layers), int(nof_ports))
    if key not in tables:
        raise ValueError("Unsupported PUSCH codebook topology: layers={}, ports={}".format(nof_layers, nof_ports))
    return tables[key][0]


def get_pusch_precoder(nof_layers: int, nof_ports: int, tpmi: int) -> PrecodingWeightMatrix:
    """Return selected UL PUSCH codebook matrix for given `(nof_layers, nof_ports, tpmi)`."""
    cb = get_pusch_codebook(nof_layers, nof_ports)
    if not (0 <= tpmi < len(cb)):
        raise ValueError("TPMI {} out of range [0, {}) for {}L x {}P".format(tpmi, len(cb), nof_layers, nof_ports))
    return cb[tpmi].copy()


def get_selected_codebook(
    nof_layers: int,
    nof_ports: int,
    codebook_family: str = "type1_sp",
    i_codebook: int = 0,
    beam_azimuth_id: int = 0,
    beam_offset_id: int = 0,
    pol_shift_id: int = 0,
) -> PrecodingWeightMatrix:
    """Unified entry point for selected 1/2/4-port precoding codebooks."""
    fam = codebook_family.lower()
    if fam == "identity":
        if nof_layers != nof_ports:
            raise ValueError("identity codebook requires nof_layers == nof_ports")
        return make_identity(nof_layers)
    if fam == "single_port":
        if nof_layers != 1:
            raise ValueError("single_port codebook requires nof_layers == 1")
        return make_one_layer_one_port(nof_ports, i_codebook)
    if fam == "all_ports":
        if nof_layers != 1:
            raise ValueError("all_ports codebook requires nof_layers == 1")
        return make_one_layer_all_ports(nof_ports)
    if fam == "pusch":
        return get_pusch_precoder(nof_layers, nof_ports, i_codebook)
    if fam == "type1_sp":
        if nof_ports == 1 and nof_layers == 1:
            return make_single_port()
        if nof_ports == 2:
            if nof_layers == 1:
                return make_one_layer_two_ports(i_codebook)
            if nof_layers == 2:
                return make_two_layer_two_ports(i_codebook)
        if nof_ports == 4:
            if nof_layers == 1:
                return make_one_layer_four_ports_type1_sp_mode1(beam_azimuth_id, pol_shift_id)
            if nof_layers == 2:
                return make_two_layer_four_ports_type1_sp_mode1(beam_azimuth_id, beam_offset_id, pol_shift_id)
            if nof_layers == 3:
                return make_three_layer_four_ports_type1_sp(beam_azimuth_id, pol_shift_id)
            if nof_layers == 4:
                return make_four_layer_four_ports_type1_sp(beam_azimuth_id, pol_shift_id)
        if nof_layers == nof_ports:
            return make_identity(nof_layers)
        raise ValueError("Unsupported type1_sp combination: layers={}, ports={}".format(nof_layers, nof_ports))
    raise ValueError("Unknown codebook_family: {}".format(codebook_family))


def _get_pusch_tpmi_end(nof_tx_ports: int, nof_layers: int, codebook_subset: str) -> int:
    subset = codebook_subset.lower().replace("-", "_")
    total = len(get_pusch_codebook(nof_layers, nof_tx_ports))
    if nof_tx_ports == 2:
        if nof_layers == 1:
            return 2 if subset == "non_coherent" else total
        if nof_layers == 2:
            return 1 if subset == "non_coherent" else total
    elif nof_tx_ports == 4:
        if nof_layers == 1:
            if subset == "non_coherent":
                return 4
            if subset == "partial_and_non_coherent":
                return 12
            return total
        if nof_layers == 2:
            if subset == "non_coherent":
                return 6
            if subset == "partial_and_non_coherent":
                return 14
            return total
        if nof_layers in (3, 4):
            if subset == "non_coherent":
                return 1
            if subset == "partial_and_non_coherent":
                return 3
            return total
    return total


def _batched_det(mat: Any) -> Any:
    """Exact algebraic determinant for batched (B, N, N) complex64 matrices (N in 1..4)."""
    n = mat.shape[-1]
    if n == 1:
        return mat[:, 0, 0]
    if n == 2:
        return mat[:, 0, 0] * mat[:, 1, 1] - mat[:, 0, 1] * mat[:, 1, 0]
    if n == 3:
        return (
            mat[:, 0, 0] * (mat[:, 1, 1] * mat[:, 2, 2] - mat[:, 1, 2] * mat[:, 2, 1])
            + mat[:, 0, 1] * (mat[:, 1, 2] * mat[:, 2, 0] - mat[:, 2, 2] * mat[:, 1, 0])
            + mat[:, 0, 2] * (mat[:, 1, 0] * mat[:, 2, 1] - mat[:, 1, 1] * mat[:, 2, 0])
        )
    if n == 4:
        acc = xp.zeros(mat.shape[0], dtype=xp.complex64)
        sign = np.float32(1.0)
        for i in range(4):
            rows = [r for r in range(4) if r != i]
            sub = mat[:, rows, :][:, :, [1, 2, 3]]
            acc = acc + sign * mat[:, i, 0] * _batched_det(sub)
            sign = np.float32(-sign)
        return acc
    return xp.linalg.det(mat)


def _batched_mmse_sinr(
    channel: Any,
    codebook_batch: Any,
    noise_variance: float,
) -> Any:
    """Evaluate per-layer linear MMSE SINR for all TPMIs in parallel (cuBLAS-free).

    Args:
        channel: `(nof_rx_ports, nof_tx_ports)`, complex64.
        codebook_batch: `(N_tpmi, nof_layers, nof_tx_ports)`, complex64.
        noise_variance: positive linear noise variance.

    Returns:
        `layer_sinr`: `(N_tpmi, nof_layers)` float32 linear SINR.
    """
    nof_layers = codebook_batch.shape[1]
    nvar = xp.float32(noise_variance)

    # H_eff_T[t, l, r] = sum_tx W[t, l, tx] * H[r, tx] (elementwise broadcast + sum, no cuBLAS)
    h_eff_t = xp.sum(codebook_batch[:, :, None, :] * channel[None, None, :, :], axis=-1)  # (T, L, Nr)

    if nof_layers == 1:
        sig_power = xp.sum(xp.real(h_eff_t) ** 2 + xp.imag(h_eff_t) ** 2, axis=-1)  # (T, 1)
        return (sig_power / nvar).astype(xp.float32)

    # Gram matrix G[t, i, j] = sum_r H_eff_T[t, i, r] * conj(H_eff_T[t, j, r])
    gram = xp.sum(h_eff_t[:, :, None, :] * xp.conj(h_eff_t[:, None, :, :]), axis=-1)  # (T, L, L)
    # Match transpose layout in gram_channel_matrix (`out[j][i] = sum`)
    gram = xp.transpose(gram, (0, 2, 1)).copy()
    eye_l = xp.eye(nof_layers, dtype=xp.complex64)[None, :, :]
    gram_reg = gram + nvar * eye_l

    det_val = xp.real(_batched_det(gram_reg))  # (T,)
    inv_diag = xp.zeros((gram_reg.shape[0], nof_layers), dtype=xp.float32)
    for idx in range(nof_layers):
        keep = [k for k in range(nof_layers) if k != idx]
        sub = gram_reg[:, keep, :][:, :, keep]
        inv_diag[:, idx] = xp.real(_batched_det(sub)) / det_val

    return (xp.float32(1.0) / (inv_diag * nvar)) - xp.float32(1.0)


@dataclass
class TpmiLayerInfo:
    """Matches srsran::pusch_tpmi_select_info::tpmi_info."""

    tpmi: int
    avg_sinr_dB: float
    sinr_dB_layer: List[float] = field(default_factory=list)


@dataclass
class PuschTpmiSelectInfo:
    """Matches srsran::pusch_tpmi_select_info."""

    info: List[TpmiLayerInfo] = field(default_factory=list)

    def get_max_nof_layers(self) -> int:
        return len(self.info)

    def is_valid(self) -> bool:
        return len(self.info) > 0

    def get_tpmi_select(self, nof_layers: int) -> TpmiLayerInfo:
        if not (1 <= nof_layers <= len(self.info)):
            raise IndexError("nof_layers {} out of range [1, {}]".format(nof_layers, len(self.info)))
        return self.info[nof_layers - 1]


def get_tpmi_select_info(
    channel_matrix: Any,
    noise_variance: float,
    max_rank: int,
    codebook_subset: str = "fully_and_partial_and_non_coherent",
) -> PuschTpmiSelectInfo:
    """Select optimal UL PUSCH TPMI per rank (1..max_nof_layers) on the active backend.

    Matches `srsran::get_tpmi_select_info` in `lib/ran/pusch/pusch_tpmi_select.cpp`.
    """
    h = xp.asarray(channel_matrix, dtype=xp.complex64)
    if h.ndim != 2:
        raise ValueError("channel_matrix must be 2D (nof_rx_ports, nof_tx_ports), got {}".format(h.shape))

    nof_rx_ports, nof_tx_ports = int(h.shape[0]), int(h.shape[1])
    max_nof_layers = min(nof_tx_ports, nof_rx_ports, int(max_rank))
    tables = _ensure_pusch_codebooks()
    results = []  # type: List[TpmiLayerInfo]

    for nof_layers in range(1, max_nof_layers + 1):
        if nof_layers >= 3 and not (nof_tx_ports == 4 and nof_rx_ports == 4):
            continue
        if (nof_layers, nof_tx_ports) not in tables:
            continue

        _, w_batch = tables[(nof_layers, nof_tx_ports)]
        tpmi_end = _get_pusch_tpmi_end(nof_tx_ports, nof_layers, codebook_subset)
        w_cand = w_batch[:tpmi_end]

        layer_sinr = _batched_mmse_sinr(h, w_cand, noise_variance)  # (T, L)
        avg_sinr = xp.mean(layer_sinr, axis=-1)  # (T,)
        best_idx = int(np.asarray(to_host(xp.argmax(avg_sinr))).item())

        best_avg_lin = float(np.asarray(to_host(avg_sinr[best_idx])).item())
        best_layers_lin = np.asarray(to_host(layer_sinr[best_idx])).tolist()

        avg_db = 10.0 * math.log10(best_avg_lin) if best_avg_lin > 0.0 else float("-inf")
        layers_db = [10.0 * math.log10(v) if v > 0.0 else float("-inf") for v in best_layers_lin]
        results.append(TpmiLayerInfo(tpmi=best_idx, avg_sinr_dB=avg_db, sinr_dB_layer=layers_db))

    return PuschTpmiSelectInfo(info=results)


# Backward-compatible alias
get_tpmi_select_info_gpu = get_tpmi_select_info

__all__ = [
    "make_single_port",
    "make_one_layer_one_port",
    "make_one_layer_all_ports",
    "make_identity",
    "make_one_layer_two_ports",
    "make_two_layer_two_ports",
    "make_one_layer_four_ports_type1_sp_mode1",
    "make_two_layer_four_ports_type1_sp_mode1",
    "make_three_layer_four_ports_type1_sp",
    "make_four_layer_four_ports_type1_sp",
    "get_pusch_codebook",
    "get_pusch_precoder",
    "get_selected_codebook",
    "TpmiLayerInfo",
    "PuschTpmiSelectInfo",
    "get_tpmi_select_info",
    "get_tpmi_select_info_gpu",
]
