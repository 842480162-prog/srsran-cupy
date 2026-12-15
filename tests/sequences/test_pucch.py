"""PUCCH-specific edge cases. Official grid comparisons run in the DM-RS suite."""

import numpy as np
import pytest

from srsran_cupy.sequences.pucch import pucch_dmrs_cpu, pucch_dmrs_gpu


@pytest.fixture(params=[pytest.param("cpu", marks=pytest.mark.cpu), pytest.param("gpu", marks=pytest.mark.gpu)])
def generate(request):
    if request.param == "cpu":
        return np, pucch_dmrs_cpu
    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount() == 0:
            pytest.skip("No CUDA device")
    except cp.cuda.runtime.CUDARuntimeError as exc:
        pytest.skip(f"CUDA unavailable: {exc}")
    return cp, pucch_dmrs_gpu


def test_pucch_format2_restarts_at_second_hop(generate):
    xp, make = generate
    config = dict(pucch_format=2, slot=39, n_id=65535, n_rbs=2, port=7, symbols_per_slot=12)
    both = make(**config, start_symbol=10, duration=2, start_rb=273, second_hop_rb=0)
    second = make(**config, start_symbol=11, duration=1, start_rb=0)
    xp.testing.assert_array_equal(both.value[8:], second.value)
    xp.testing.assert_array_equal(both.port, xp.full(16, 7))
    xp.testing.assert_array_equal(both.subcarrier[:8], 273 * 12 + xp.arange(1, 24, 3))
    xp.testing.assert_array_equal(both.subcarrier[8:], xp.arange(1, 24, 3))


@pytest.mark.parametrize("duration,hop,extra,expected", [
    (4, None, False, [1]), (4, 0, False, [0, 2]), (5, 1, False, [0, 3]),
    (10, 0, True, [1, 3, 6, 8]), (11, 1, True, [1, 3, 6, 9]),
    (13, 5, True, [1, 4, 7, 11]), (14, None, False, [3, 10]),
])
def test_pucch_format3_masks_and_hops(generate, duration, hop, extra, expected):
    xp, make = generate
    refs = make(pucch_format=3, slot=7, n_id=0, start_symbol=0, duration=duration,
                start_rb=16, n_rbs=2, second_hop_rb=hop, additional_dmrs=extra)
    xp.testing.assert_array_equal(refs.symbol, xp.repeat(xp.asarray(expected), 24))
    for i, symbol in enumerate(expected):
        rb = 16 if hop is None or symbol < duration // 2 else hop
        xp.testing.assert_array_equal(refs.subcarrier[24 * i:24 * (i + 1)], 12 * rb + xp.arange(24))
    xp.testing.assert_allclose(xp.abs(refs.value), 1, atol=1e-6, rtol=0)


def test_pucch_format4_occ_cyclic_shift(generate):
    xp, make = generate
    config = dict(pucch_format=4, slot=0, n_id=7, duration=4, start_symbol=1, start_rb=0)
    base = make(**config).value
    for occ, m0 in enumerate([0, 6, 3, 9]):
        expected = base * xp.exp(2j * np.pi * m0 * xp.arange(12) / 12)
        xp.testing.assert_allclose(make(**config, occ_index=occ).value, expected, atol=1e-6, rtol=0)


@pytest.mark.cpu
@pytest.mark.parametrize("options", [
    {"pucch_format": 1}, {"duration": 1, "second_hop_rb": 0}, {"n_rbs": 17},
    {"second_hop_rb": 275}, {"start_rb": 274, "n_rbs": 2}, {"additional_dmrs": True},
    {"port": -1}, {"start_symbol": 13}, {"symbols_per_slot": 13}, {"slot": 160},
    {"occ_index": 1}, {"n_id": 65536}, {"n_rbs": False}, {"additional_dmrs": "false"},
    {"pucch_format": 4, "duration": 4, "n_rbs": 2},
    {"pucch_format": 3, "duration": 4, "n_id": 1024},
])
def test_pucch_invalid_config(options):
    valid = dict(pucch_format=2, n_id=3, slot=1, duration=2, start_symbol=0, start_rb=0)
    with pytest.raises((TypeError, ValueError)):
        pucch_dmrs_cpu(**(valid | options))
