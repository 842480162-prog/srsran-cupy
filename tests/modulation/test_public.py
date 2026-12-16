from __future__ import annotations

import numpy as np
import pytest

from srsran_cupy.common import backend
from srsran_cupy.common.backend import to_host, xp
from srsran_cupy.modulation import (
    DemodulationMapper,
    Descrambler,
    GoldSequenceGenerator,
    ModulationMapper,
    ModulationScheme,
    Scrambler,
)
from srsran_cupy.sequences import gold_bits


@pytest.mark.parametrize("c_init", [0, 1, 0x12345678, 0x7FFFFFFF])
@pytest.mark.parametrize("offset", [0, 5, 864])
@pytest.mark.parametrize("length", [1, 33, 1000])
def test_scrambler_matches_public_gold_bits(c_init: int, offset: int, length: int) -> None:
    expected = to_host(gold_bits(c_init, length, offset))
    generator = GoldSequenceGenerator()
    assert np.array_equal(to_host(generator.generate_bits(c_init, length, offset)), expected)
    bits = xp.asarray(np.random.default_rng(length + offset).integers(0, 2, length, dtype=np.uint8))
    scrambled = Scrambler(generator).scramble_bits(bits, c_init=c_init, offset=offset)
    assert np.array_equal(to_host(scrambled), to_host(bits) ^ expected)


def test_public_outputs_stay_on_active_backend() -> None:
    rng = np.random.default_rng(7)
    bits = xp.asarray(rng.integers(0, 2, 6 * 64, dtype=np.uint8))
    symbols = ModulationMapper().modulate(bits, ModulationScheme.QAM64)
    llrs = DemodulationMapper().demodulate_soft(symbols, xp.full(64, 0.1, dtype=xp.float32), ModulationScheme.QAM64)
    soft = Descrambler().descramble_soft(llrs, c_init=1234)
    for arr, dtype in ((symbols, xp.complex64), (llrs, xp.int8), (soft, xp.int8)):
        assert isinstance(arr, xp.ndarray)
        assert arr.dtype == dtype
    assert backend.GPU == (xp.__name__ == "cupy")


@pytest.mark.parametrize("scheme", list(ModulationScheme))
def test_soft_demodulation_uses_finite_int8_llr_range(scheme: ModulationScheme) -> None:
    rng = np.random.default_rng(int(scheme))
    nof_symbols = 512
    raw = (rng.standard_normal(nof_symbols) + 1j * rng.standard_normal(nof_symbols)) * 3.0
    noise = rng.uniform(1e-4, 2.0, nof_symbols).astype(np.float32)
    llrs = to_host(DemodulationMapper().demodulate_soft(xp.asarray(raw.astype(np.complex64)), xp.asarray(noise), scheme))
    assert llrs.dtype == np.int8
    assert llrs.size == nof_symbols * scheme.bits_per_symbol
    assert int(np.abs(llrs.astype(np.int16)).max()) <= 120


@pytest.mark.gpu
@pytest.mark.parametrize("scheme", list(ModulationScheme))
def test_gpu_kernels_match_host_reference(scheme: ModulationScheme) -> None:
    rng = np.random.default_rng(100 + int(scheme))
    nof_symbols = 20000
    raw = (rng.standard_normal(nof_symbols) + 1j * rng.standard_normal(nof_symbols)) * 1.5
    raw[:8] = [np.inf, -np.inf, np.nan, 0.0, 1e-12, 1j * np.inf, complex(np.inf, -np.inf), 0.5]
    symbols = raw.astype(np.complex64)
    noise = rng.uniform(1e-3, 1.0, nof_symbols).astype(np.float32)
    noise[:6] = [0.0, -1.0, np.inf, np.nan, 1e-30, 0.25]
    mapper = DemodulationMapper()
    gpu = to_host(mapper.demodulate_soft(xp.asarray(symbols), xp.asarray(noise), scheme))
    host = mapper._demodulate_soft_host(symbols, noise, scheme)
    assert int(np.count_nonzero(gpu != host)) == 0
