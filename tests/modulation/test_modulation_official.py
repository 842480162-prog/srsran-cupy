from __future__ import annotations

import math

import numpy as np
import pytest

from srsran_cupy.common.backend import to_host
from srsran_cupy.common.backend import xp as cp

from srsran_cupy.modulation import (
    BitBuffer,
    ModulationMapper,
    ModulationScheme,
    pi_2_bpsk_reference,
)
from .vector_io import (
    OfficialVectorCase,
    OfficialVectorLayout,
    load_complex64_vector,
    load_uint8_vector,
    official_modulation_cases,
)


@pytest.mark.parametrize("case", official_modulation_cases(), ids=lambda c: f"vec{c.index}_{c.scheme.name}_{c.nsymbols}")
def test_modulation_official_vectors_exact_match(
    case: OfficialVectorCase,
    vector_layout: OfficialVectorLayout,
    modulation_mapper: ModulationMapper,
) -> None:
    input_path = vector_layout.modulation_dir / f"modulation_mapper_test_input{case.index}.dat"
    output_path = vector_layout.modulation_dir / f"modulation_mapper_test_output{case.index}.dat"

    bits_cpu = load_uint8_vector(input_path)
    expected_cpu = load_complex64_vector(output_path)
    assert bits_cpu.size == case.nsymbols * case.scheme.bits_per_symbol
    assert expected_cpu.size == case.nsymbols

    actual_gpu = modulation_mapper.modulate(cp.asarray(bits_cpu), case.scheme)
    assert actual_gpu.dtype == cp.complex64
    assert actual_gpu.size == case.nsymbols

    actual_cpu = to_host(actual_gpu)
    max_abs_err = float(np.max(np.abs(actual_cpu - expected_cpu)))
    assert max_abs_err < 1e-6

    actual_interleaved = np.empty(case.nsymbols * 2, dtype=np.float32)
    actual_interleaved[0::2] = actual_cpu.real
    actual_interleaved[1::2] = actual_cpu.imag
    expected_bytes = output_path.read_bytes()
    assert actual_interleaved.tobytes() == expected_bytes


@pytest.mark.parametrize("case", official_modulation_cases(), ids=lambda c: f"ci8_vec{c.index}_{c.scheme.name}")
def test_modulate_ci8_official_vectors(
    case: OfficialVectorCase,
    vector_layout: OfficialVectorLayout,
    modulation_mapper: ModulationMapper,
) -> None:
    input_path = vector_layout.modulation_dir / f"modulation_mapper_test_input{case.index}.dat"
    output_path = vector_layout.modulation_dir / f"modulation_mapper_test_output{case.index}.dat"

    bits_cpu = load_uint8_vector(input_path)
    expected_cpu = load_complex64_vector(output_path)

    quant_res = modulation_mapper.modulate_ci8(cp.asarray(bits_cpu), case.scheme)
    assert quant_res.symbols_ci8.dtype == cp.int8
    assert quant_res.symbols_ci8.shape == (case.nsymbols, 2)

    ci8_cpu = to_host(quant_res.symbols_ci8)
    assert int(np.min(ci8_cpu)) >= -15
    assert int(np.max(ci8_cpu)) <= 15

    reconstructed = (
        ci8_cpu[:, 0].astype(np.float32) + 1j * ci8_cpu[:, 1].astype(np.float32)
    ) * np.float32(quant_res.scaling)
    max_err = float(np.max(np.abs(reconstructed - expected_cpu)))
    assert max_err < 1e-5


@pytest.mark.parametrize("length", [1, 2, 7, 16, 257, 997, 4096])
def test_pi_2_bpsk_against_ts38211_reference(
    length: int,
    modulation_mapper: ModulationMapper,
) -> None:
    rng = np.random.default_rng(38211 + length)
    bits_cpu = rng.integers(0, 2, size=length, dtype=np.uint8)

    actual_gpu = modulation_mapper.modulate(cp.asarray(bits_cpu), ModulationScheme.PI_2_BPSK)
    actual_cpu = to_host(actual_gpu)
    ref_cpu = pi_2_bpsk_reference(bits_cpu)

    indices = np.arange(length, dtype=np.int64)
    sign_term = 1.0 - 2.0 * bits_cpu.astype(np.float64)
    phase = np.where((indices % 2) == 0, 1.0 + 0.0j, 0.0 + 1.0j)
    direct_formula = (phase * (sign_term + 1j * sign_term) / math.sqrt(2.0)).astype(np.complex64)

    assert float(np.max(np.abs(actual_cpu - ref_cpu))) < 1e-6
    assert float(np.max(np.abs(actual_cpu - direct_formula))) < 1e-6

    ci8_res = modulation_mapper.modulate_ci8(cp.asarray(bits_cpu), ModulationScheme.PI_2_BPSK)
    ci8_cpu = to_host(ci8_res.symbols_ci8)
    reconstructed = (
        ci8_cpu[:, 0].astype(np.float32) + 1j * ci8_cpu[:, 1].astype(np.float32)
    ) * np.float32(ci8_res.scaling)
    assert float(np.max(np.abs(reconstructed - direct_formula))) < 1e-5


@pytest.mark.parametrize(
    "scheme,expected_scaling",
    [
        (ModulationScheme.PI_2_BPSK, 1.0 / math.sqrt(2.0)),
        (ModulationScheme.BPSK, 1.0 / math.sqrt(2.0)),
        (ModulationScheme.QPSK, 1.0 / math.sqrt(2.0)),
        (ModulationScheme.QAM16, 1.0 / math.sqrt(10.0)),
        (ModulationScheme.QAM64, 1.0 / math.sqrt(42.0)),
        (ModulationScheme.QAM256, 1.0 / math.sqrt(170.0)),
    ],
)
def test_constellation_unit_average_power_and_scaling(
    scheme: ModulationScheme,
    expected_scaling: float,
    modulation_mapper: ModulationMapper,
) -> None:
    constellation = to_host(modulation_mapper.get_constellation(scheme))
    avg_power = float(np.mean(np.abs(constellation) ** 2))
    assert abs(avg_power - 1.0) < 1e-5
    assert abs(modulation_mapper.get_scaling(scheme) - expected_scaling) < 1e-6


@pytest.mark.parametrize("scheme", list(ModulationScheme))
def test_modulation_packed_bit_buffer_parity_and_empty_handling(
    scheme: ModulationScheme,
    modulation_mapper: ModulationMapper,
) -> None:
    rng = np.random.default_rng(500 + int(scheme))
    nsymbols = 137
    nbits = nsymbols * scheme.bits_per_symbol
    bits_cpu = rng.integers(0, 2, size=nbits, dtype=np.uint8)
    bits_gpu = cp.asarray(bits_cpu)

    sym_unpacked = to_host(modulation_mapper.modulate(bits_gpu, scheme))
    bit_buf = BitBuffer.from_unpacked(bits_gpu)
    sym_packed = to_host(modulation_mapper.modulate(bit_buf, scheme))
    assert np.array_equal(sym_unpacked, sym_packed)

    prefix_bits = rng.integers(0, 2, size=5, dtype=np.uint8)
    padded_buf = BitBuffer.from_unpacked(cp.asarray(np.concatenate([prefix_bits, bits_cpu])))
    sliced_buf = padded_buf.slice(5, nbits)
    sym_sliced = to_host(modulation_mapper.modulate(sliced_buf, scheme))
    assert np.array_equal(sym_unpacked, sym_sliced)

    ci8_unpacked = modulation_mapper.modulate_ci8(bits_gpu, scheme)
    ci8_packed = modulation_mapper.modulate_ci8(sliced_buf, scheme)
    assert np.array_equal(to_host(ci8_unpacked.symbols_ci8), to_host(ci8_packed.symbols_ci8))

    empty_cf = modulation_mapper.modulate(cp.empty(0, dtype=cp.uint8), scheme)
    assert empty_cf.dtype == cp.complex64
    assert empty_cf.size == 0

    empty_buf_cf = modulation_mapper.modulate(BitBuffer.zeros(0), scheme)
    assert empty_buf_cf.dtype == cp.complex64
    assert empty_buf_cf.size == 0

    empty_ci8 = modulation_mapper.modulate_ci8(cp.empty(0, dtype=cp.uint8), scheme)
    assert empty_ci8.symbols_ci8.dtype == cp.int8
    assert empty_ci8.symbols_ci8.shape == (0, 2)


@pytest.mark.parametrize(
    "scheme",
    [ModulationScheme.QPSK, ModulationScheme.QAM16, ModulationScheme.QAM64, ModulationScheme.QAM256],
)
def test_modulation_rejects_non_multiple_bit_lengths(
    scheme: ModulationScheme,
    modulation_mapper: ModulationMapper,
) -> None:
    bad_len = scheme.bits_per_symbol * 3 + 1
    bad_bits = cp.zeros(bad_len, dtype=cp.uint8)
    with pytest.raises(ValueError):
        modulation_mapper.modulate(bad_bits, scheme)
    with pytest.raises(ValueError):
        modulation_mapper.modulate(BitBuffer.zeros(bad_len), scheme)
    with pytest.raises(ValueError):
        modulation_mapper.modulate_ci8(bad_bits, scheme)


def test_modulation_scheme_metadata_and_from_name() -> None:
    expected_labels = {
        ModulationScheme.PI_2_BPSK: ("pi/2-BPSK", 1),
        ModulationScheme.BPSK: ("BPSK", 1),
        ModulationScheme.QPSK: ("QPSK", 2),
        ModulationScheme.QAM16: ("16QAM", 4),
        ModulationScheme.QAM64: ("64QAM", 6),
        ModulationScheme.QAM256: ("256QAM", 8),
    }
    for scheme, (label, qm) in expected_labels.items():
        assert scheme.label == label
        assert scheme.bits_per_symbol == qm
        assert ModulationScheme.from_name(label) == scheme
        assert ModulationScheme.from_name(scheme.name) == scheme
