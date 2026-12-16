from __future__ import annotations

import math

import numpy as np
import pytest

from srsran_cupy.common.backend import to_host
from srsran_cupy.common.backend import xp as cp

from srsran_cupy.modulation import (
    DemodulationMapper,
    EvmCalculator,
    LlrSpec,
    ModulationMapper,
    ModulationScheme,
    bit_unpack,
)
from .vector_io import (
    OfficialVectorCase,
    OfficialVectorLayout,
    load_complex64_vector,
    load_float32_vector,
    load_int8_vector,
    load_uint8_vector,
    official_demodulation_cases,
)


def load_demod_case_arrays(
    case: OfficialVectorCase,
    layout: OfficialVectorLayout,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    base = layout.demodulation_dir
    symbols = load_complex64_vector(base / f"demodulation_mapper_test_input{case.index}.dat")
    noise_vars = load_float32_vector(base / f"demodulation_mapper_test_noisevar{case.index}.dat")
    soft_expected = load_int8_vector(base / f"demodulation_mapper_test_soft_bits{case.index}.dat")
    hard_expected = load_uint8_vector(base / f"demodulation_mapper_test_hard_bits{case.index}.dat")
    return symbols, noise_vars, soft_expected, hard_expected


def build_infinity_symbols_slice(symbols: np.ndarray) -> np.ndarray:
    symbol_bad = symbols[:18].copy()
    inf_val = np.float32(np.inf)
    symbol_bad[0] = np.complex64(complex(inf_val, 0.0))
    symbol_bad[2] = np.complex64(complex(-inf_val, 0.0))
    symbol_bad[4] = np.complex64(complex(0.0, inf_val))
    symbol_bad[6] = np.complex64(complex(0.0, -inf_val))
    symbol_bad[8] = np.complex64(complex(inf_val, -inf_val))
    symbol_bad[10] = np.complex64(complex(inf_val, inf_val))
    symbol_bad[12] = np.complex64(complex(-inf_val, 0.0))
    symbol_bad[14] = np.complex64(complex(0.0, inf_val))
    symbol_bad[16] = np.complex64(complex(0.0, -inf_val))
    return symbol_bad


def build_nan_symbols_slice(symbols: np.ndarray) -> np.ndarray:
    symbol_bad = symbols[:18].copy()
    nan_val = np.float32(np.nan)
    symbol_bad[0] = np.complex64(complex(nan_val, 0.0))
    symbol_bad[2] = np.complex64(complex(-nan_val, 0.0))
    symbol_bad[4] = np.complex64(complex(0.0, nan_val))
    symbol_bad[6] = np.complex64(complex(0.0, -nan_val))
    symbol_bad[8] = np.complex64(complex(nan_val, -nan_val))
    symbol_bad[10] = np.complex64(complex(nan_val, nan_val))
    symbol_bad[12] = np.complex64(complex(-nan_val, 0.0))
    symbol_bad[14] = np.complex64(complex(0.0, nan_val))
    symbol_bad[16] = np.complex64(complex(0.0, -nan_val))
    return symbol_bad


@pytest.mark.parametrize(
    "case",
    official_demodulation_cases(),
    ids=lambda c: f"vec{c.index}_{c.scheme.name}_{c.nsymbols}",
)
def test_demodulation_official_vectors_exact_match(
    case: OfficialVectorCase,
    vector_layout: OfficialVectorLayout,
    demodulation_mapper: DemodulationMapper,
) -> None:
    symbols, noise_vars, soft_expected, hard_expected = load_demod_case_arrays(case, vector_layout)
    nbits = case.nsymbols * case.scheme.bits_per_symbol
    assert symbols.size == case.nsymbols
    assert noise_vars.size == case.nsymbols
    assert soft_expected.size == nbits
    assert hard_expected.size == nbits

    soft_gpu = demodulation_mapper.demodulate_soft(
        cp.asarray(symbols),
        cp.asarray(noise_vars),
        case.scheme,
    )
    assert soft_gpu.dtype == cp.int8
    soft_actual = to_host(soft_gpu)
    assert int(np.sum(soft_actual != soft_expected)) == 0

    hard_res = demodulation_mapper.demodulate_hard(
        cp.asarray(symbols),
        cp.asarray(noise_vars),
        case.scheme,
        packed=False,
    )
    assert hard_res.length_bits == nbits
    hard_actual = to_host(hard_res.bits)
    assert int(np.sum(hard_actual != hard_expected)) == 0

    hard_packed_res = demodulation_mapper.demodulate_hard(
        cp.asarray(symbols),
        cp.asarray(noise_vars),
        case.scheme,
        packed=True,
    )
    assert hard_packed_res.length_bits == nbits
    unpacked_from_packed = to_host(bit_unpack(hard_packed_res.bits, length_bits=nbits, offset=0))
    assert int(np.sum(unpacked_from_packed != hard_expected)) == 0


@pytest.mark.parametrize(
    "bad_noise_value",
    [0.0, float("inf"), -2.0, float("nan")],
    ids=["NoiseZero", "NoiseInfinity", "NoiseNegative", "NoiseNaN"],
)
@pytest.mark.parametrize(
    "case",
    official_demodulation_cases()[:6],
    ids=lambda c: c.scheme.name,
)
def test_demodulation_invalid_noise_variance_edge_cases(
    case: OfficialVectorCase,
    bad_noise_value: float,
    vector_layout: OfficialVectorLayout,
    demodulation_mapper: DemodulationMapper,
) -> None:
    symbols, noise_vars, soft_expected, _ = load_demod_case_arrays(case, vector_layout)
    nof_symbols = 18
    qm = case.scheme.bits_per_symbol

    noise_bad = noise_vars[:nof_symbols].copy()
    noise_bad[0::2] = np.float32(bad_noise_value)

    soft_actual = to_host(
        demodulation_mapper.demodulate_soft(
            cp.asarray(symbols[:nof_symbols]),
            cp.asarray(noise_bad),
            case.scheme,
        )
    )
    soft_mat = soft_actual.reshape(nof_symbols, qm)
    exp_mat = soft_expected[: nof_symbols * qm].reshape(nof_symbols, qm)

    assert np.all(soft_mat[0::2] == 0)
    assert np.array_equal(soft_mat[1::2], exp_mat[1::2])


@pytest.mark.parametrize(
    "case",
    official_demodulation_cases()[:6],
    ids=lambda c: c.scheme.name,
)
def test_demodulation_symbol_infinity(
    case: OfficialVectorCase,
    vector_layout: OfficialVectorLayout,
    demodulation_mapper: DemodulationMapper,
) -> None:
    spec = LlrSpec()
    symbols, noise_vars, soft_expected, _ = load_demod_case_arrays(case, vector_layout)
    nof_symbols = 18
    qm = case.scheme.bits_per_symbol
    symbol_bad = build_infinity_symbols_slice(symbols)

    soft_actual = to_host(
        demodulation_mapper.demodulate_soft(
            cp.asarray(symbol_bad),
            cp.asarray(noise_vars[:nof_symbols]),
            case.scheme,
        )
    )
    soft_mat = soft_actual.reshape(nof_symbols, qm)
    exp_mat = soft_expected[: nof_symbols * qm].reshape(nof_symbols, qm)

    assert np.all(soft_mat[0::2] >= spec.min_finite)
    assert np.all(soft_mat[0::2] <= spec.max_finite)
    assert np.array_equal(soft_mat[1::2], exp_mat[1::2])


@pytest.mark.parametrize(
    "case",
    official_demodulation_cases()[:6],
    ids=lambda c: c.scheme.name,
)
def test_demodulation_symbol_zero(
    case: OfficialVectorCase,
    vector_layout: OfficialVectorLayout,
    demodulation_mapper: DemodulationMapper,
) -> None:
    symbols, noise_vars, soft_expected, _ = load_demod_case_arrays(case, vector_layout)
    qm = case.scheme.bits_per_symbol

    rng = np.random.default_rng(symbols.size)
    zero_count = (symbols.size + 11) // 12
    zero_indices = rng.integers(0, symbols.size, size=zero_count)

    symbols_mod = symbols.copy()
    expected_mod = soft_expected.copy().reshape(symbols.size, qm)
    symbols_mod[zero_indices] = np.complex64(0.0 + 0.0j)
    expected_mod[zero_indices] = 0

    soft_actual = to_host(
        demodulation_mapper.demodulate_soft(
            cp.asarray(symbols_mod),
            cp.asarray(noise_vars),
            case.scheme,
        )
    )
    assert np.array_equal(soft_actual, expected_mod.reshape(-1))


@pytest.mark.parametrize(
    "case",
    official_demodulation_cases()[:6],
    ids=lambda c: c.scheme.name,
)
def test_demodulation_symbol_nan(
    case: OfficialVectorCase,
    vector_layout: OfficialVectorLayout,
    demodulation_mapper: DemodulationMapper,
) -> None:
    spec = LlrSpec()
    symbols, noise_vars, soft_expected, _ = load_demod_case_arrays(case, vector_layout)
    nof_symbols = 18
    qm = case.scheme.bits_per_symbol
    symbol_bad = build_nan_symbols_slice(symbols)

    soft_actual = to_host(
        demodulation_mapper.demodulate_soft(
            cp.asarray(symbol_bad),
            cp.asarray(noise_vars[:nof_symbols]),
            case.scheme,
        )
    )
    soft_mat = soft_actual.reshape(nof_symbols, qm)
    exp_mat = soft_expected[: nof_symbols * qm].reshape(nof_symbols, qm)

    for sym_idx in range(0, nof_symbols, 2):
        re_is_nan = bool(np.isnan(symbol_bad[sym_idx].real))
        im_is_nan = bool(np.isnan(symbol_bad[sym_idx].imag))
        if qm == 1:
            assert int(soft_mat[sym_idx, 0]) == 0
        else:
            for bit_idx in range(qm):
                affected = ((bit_idx % 2 == 0) and re_is_nan) or ((bit_idx % 2 == 1) and im_is_nan)
                if affected:
                    assert int(soft_mat[sym_idx, bit_idx]) == 0
                else:
                    assert spec.min_finite <= int(soft_mat[sym_idx, bit_idx]) <= spec.max_finite

    assert np.array_equal(soft_mat[1::2], exp_mat[1::2])


@pytest.mark.parametrize(
    "case",
    official_demodulation_cases()[:6],
    ids=lambda c: c.scheme.name,
)
def test_demodulation_infinity_over_infinity(
    case: OfficialVectorCase,
    vector_layout: OfficialVectorLayout,
    demodulation_mapper: DemodulationMapper,
) -> None:
    symbols, noise_vars, soft_expected, _ = load_demod_case_arrays(case, vector_layout)
    nof_symbols = 18
    qm = case.scheme.bits_per_symbol
    symbol_bad = build_infinity_symbols_slice(symbols)
    noise_bad = noise_vars[:nof_symbols].copy()
    noise_bad[0::2] = np.float32(np.inf)

    soft_actual = to_host(
        demodulation_mapper.demodulate_soft(
            cp.asarray(symbol_bad),
            cp.asarray(noise_bad),
            case.scheme,
        )
    )
    soft_mat = soft_actual.reshape(nof_symbols, qm)
    exp_mat = soft_expected[: nof_symbols * qm].reshape(nof_symbols, qm)

    assert np.all(soft_mat[0::2] == 0)
    assert np.array_equal(soft_mat[1::2], exp_mat[1::2])


def test_demodulation_empty_and_mismatched_lengths(
    demodulation_mapper: DemodulationMapper,
) -> None:
    empty_sym = cp.empty(0, dtype=cp.complex64)
    empty_nv = cp.empty(0, dtype=cp.float32)

    for scheme in ModulationScheme:
        soft_empty = demodulation_mapper.demodulate_soft(empty_sym, empty_nv, scheme)
        assert soft_empty.dtype == cp.int8
        assert soft_empty.size == 0

        hard_empty = demodulation_mapper.demodulate_hard(empty_sym, empty_nv, scheme)
        assert hard_empty.length_bits == 0

    with pytest.raises(ValueError):
        demodulation_mapper.demodulate_soft(
            cp.zeros(4, dtype=cp.complex64),
            cp.ones(5, dtype=cp.float32),
            ModulationScheme.QPSK,
        )


@pytest.mark.parametrize("scheme", list(ModulationScheme))
def test_evm_calculator_noiseless_and_validation(
    scheme: ModulationScheme,
    modulation_mapper: ModulationMapper,
    demodulation_mapper: DemodulationMapper,
    evm_calculator: EvmCalculator,
) -> None:
    rng = np.random.default_rng(900 + int(scheme))
    nsymbols = 256
    bits = cp.asarray(rng.integers(0, 2, size=nsymbols * scheme.bits_per_symbol, dtype=np.uint8))
    symbols = modulation_mapper.modulate(bits, scheme)
    noise_vars = cp.full(nsymbols, 1e-4, dtype=cp.float32)
    soft_bits = demodulation_mapper.demodulate_soft(symbols, noise_vars, scheme)

    evm = evm_calculator.calculate(soft_bits, symbols, scheme)
    assert evm == 0.0

    evm_ref = evm_calculator.calculate_against_reference(symbols, symbols)
    assert evm_ref == 0.0

    assert evm_calculator.calculate(cp.empty(0, dtype=cp.int8), cp.empty(0, dtype=cp.complex64), scheme) == 0.0

    with pytest.raises(ValueError):
        evm_calculator.calculate(soft_bits[:-1], symbols, scheme)


@pytest.mark.parametrize("scheme", list(ModulationScheme))
@pytest.mark.parametrize("noise_var", [1e-3, 1e-4, 1e-5])
@pytest.mark.parametrize("nof_symbols", [100, 1000, 10000])
def test_evm_calculator_awgn_srsran_coverage(
    scheme: ModulationScheme,
    noise_var: float,
    nof_symbols: int,
    modulation_mapper: ModulationMapper,
    demodulation_mapper: DemodulationMapper,
    evm_calculator: EvmCalculator,
) -> None:
    rng = np.random.default_rng(10000 + int(scheme) * 100 + nof_symbols)
    nbits = nof_symbols * scheme.bits_per_symbol
    bits = cp.asarray(rng.integers(0, 2, size=nbits, dtype=np.uint8))
    tx_symbols = modulation_mapper.modulate(bits, scheme)

    sigma_per_dim = math.sqrt(noise_var / 2.0)
    noise_cpu = (
        rng.normal(0.0, sigma_per_dim, size=nof_symbols)
        + 1j * rng.normal(0.0, sigma_per_dim, size=nof_symbols)
    ).astype(np.complex64)
    rx_symbols = tx_symbols + cp.asarray(noise_cpu)
    noise_vars = cp.full(nof_symbols, noise_var, dtype=cp.float32)

    soft_bits = demodulation_mapper.demodulate_soft(rx_symbols, noise_vars, scheme)
    evm = evm_calculator.calculate(soft_bits, rx_symbols, scheme)
    expected_evm = math.sqrt(noise_var)

    tolerance = expected_evm / 10.0 if nof_symbols >= 1000 else expected_evm / 4.0
    assert abs(evm - expected_evm) < tolerance
