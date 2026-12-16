# -*- coding: utf-8 -*-
"""
Channel Precoder Verification Tests (Ported from srsRAN release_25_10 channel_precoder_test.cpp).

Runs identically on both NumPy and CuPy backends via `srsran_cupy.common.backend`.
"""

import numpy as np
import pytest

from srsran_cupy.common.backend import to_host, xp
from srsran_cupy.precoding import (
    ChannelPrecoder,
    PrecodingConfiguration,
    PrecodingWeightMatrix,
    complex64_to_cbf16,
    create_channel_precoder,
    make_two_layer_two_ports,
)

MAX_RELATIVE_ERROR_CBF16 = 1.0 / 256.0


def _golden_cft(x_layers: np.ndarray, w_lp: np.ndarray) -> np.ndarray:
    """Double-precision reference: y[p, r] = sum_l w_lp[l, p] * x[l, r]."""
    return (w_lp.astype(np.complex128).T @ x_layers.astype(np.complex128)).astype(np.complex128)


def _assert_srsran_cbf16_match(golden_c128: np.ndarray, actual_dev) -> None:
    actual = np.asarray(to_host(actual_dev), dtype=np.complex128)
    assert golden_c128.shape == actual.shape
    mag = np.abs(golden_c128)
    nonzero = mag > 1e-6
    rel_err = np.abs(golden_c128[nonzero] - actual[nonzero]) / mag[nonzero]
    max_rel = float(np.max(rel_err)) if rel_err.size else 0.0
    assert max_rel < MAX_RELATIVE_ERROR_CBF16, "Max cbf16 relative error {} >= 1/256".format(max_rel)


@pytest.mark.parametrize("nof_rb", [13, 51, 275])
@pytest.mark.parametrize("nof_ports", [1, 2, 4])
def test_random_weights_cft_matches_srsran_test_cpp(nof_rb: int, nof_ports: int) -> None:
    rng = np.random.default_rng(1000 + nof_rb * 10 + nof_ports)
    precoder = create_channel_precoder(quantize_cbf16=True)
    nof_re = nof_rb * 12

    for nof_layers in range(1, nof_ports + 1):
        x_np = (
            rng.uniform(-10.0, 10.0, size=(nof_layers, nof_re))
            + 1j * rng.uniform(-10.0, 10.0, size=(nof_layers, nof_re))
        ).astype(np.complex64)
        w_np = (
            rng.uniform(-1.0, 1.0, size=(nof_layers, nof_ports))
            + 1j * rng.uniform(-1.0, 1.0, size=(nof_layers, nof_ports))
        ).astype(np.complex64)

        w_mat = PrecodingWeightMatrix(nof_layers, nof_ports, w_np)
        golden = _golden_cft(x_np, w_np)

        y_dev = precoder.apply_precoding(xp.asarray(x_np), w_mat, quantize_cbf16=True)
        assert isinstance(y_dev, xp.ndarray)
        _assert_srsran_cbf16_match(golden, y_dev)

        y_fp32_dev = precoder.apply_precoding(xp.asarray(x_np), w_mat, quantize_cbf16=False)
        assert np.allclose(to_host(y_fp32_dev), golden.astype(np.complex64), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("nof_rb", [13, 51, 275])
@pytest.mark.parametrize("nof_ports", [1, 2, 4])
def test_random_weights_ci8_matches_srsran_test_cpp(nof_rb: int, nof_ports: int) -> None:
    rng = np.random.default_rng(2000 + nof_rb * 10 + nof_ports)
    precoder = ChannelPrecoder(default_quantize_cbf16=True)
    nof_re = nof_rb * 12

    for nof_layers in range(1, nof_ports + 1):
        x_i8 = rng.integers(-120, 121, size=(nof_layers * nof_re, 2), dtype=np.int8)
        w_np = (
            rng.uniform(-1.0, 1.0, size=(nof_layers, nof_ports))
            + 1j * rng.uniform(-1.0, 1.0, size=(nof_layers, nof_ports))
        ).astype(np.complex64)

        w_mat = PrecodingWeightMatrix(nof_layers, nof_ports, w_np)
        x_c64 = (x_i8[:, 0].astype(np.float32) + 1j * x_i8[:, 1].astype(np.float32)).reshape(nof_re, nof_layers).T
        golden = _golden_cft(x_c64, w_np)

        y_dev = precoder.apply_layer_map_and_precoding(xp.asarray(x_i8), w_mat, quantize_cbf16=True)
        assert isinstance(y_dev, xp.ndarray)
        _assert_srsran_cbf16_match(golden, y_dev)


def test_asymmetric_orientation_and_no_conjugate() -> None:
    """Explicitly catch transpose / conjugate / layer-port swap bugs."""
    w_lp = np.array([[1 + 2j, 0 + 0j], [3 - 1j, 4 + 0j]], dtype=np.complex64)
    w_mat = PrecodingWeightMatrix(2, 2, w_lp)

    x_layers = np.array([[1 + 0j, 0 + 1j], [2 + 0j, 1 - 1j]], dtype=np.complex64)
    precoder = ChannelPrecoder(default_quantize_cbf16=False)
    y_host = to_host(precoder.apply_precoding(xp.asarray(x_layers), w_mat))

    expected = np.array(
        [
            [(1 + 2j) * 1 + (3 - 1j) * 2, (1 + 2j) * 1j + (3 - 1j) * (1 - 1j)],
            [4 * 2, 4 * (1 - 1j)],
        ],
        dtype=np.complex64,
    )
    assert np.allclose(y_host, expected, atol=1e-6)


def test_multi_prg_precoding() -> None:
    nof_prg = 4
    prg_size = 4  # 4 RBs per PRG -> 16 RBs = 192 REs
    nof_rbs = nof_prg * prg_size
    nof_re = nof_rbs * 12

    cfg = PrecodingConfiguration(nof_layers=2, nof_ports=2, nof_prg=nof_prg, prg_size=prg_size)
    for g in range(nof_prg):
        cfg.set_prg_coefficients(make_two_layer_two_ports(g % 2), g)

    rng = np.random.default_rng(77)
    x_np = (rng.standard_normal((2, nof_re)) + 1j * rng.standard_normal((2, nof_re))).astype(np.complex64)

    precoder = ChannelPrecoder(default_quantize_cbf16=False)
    y_host = to_host(precoder.apply_precoding_multi_prg(xp.asarray(x_np), cfg, nof_rbs=nof_rbs))

    re_per_prg = prg_size * 12
    for g in range(nof_prg):
        sl = slice(g * re_per_prg, (g + 1) * re_per_prg)
        w_pl = np.asarray(to_host(cfg.get_prg_coefficients(g).to_port_by_layer()))
        assert np.allclose(y_host[:, sl], w_pl @ x_np[:, sl], atol=1e-5)

    # Also test partial trailing PRG path (nof_re not divisible by re_per_prg)
    partial_rbs = 14
    x_part = x_np[:, : partial_rbs * 12]
    y_part = to_host(precoder.apply_precoding_multi_prg(xp.asarray(x_part), cfg, nof_rbs=partial_rbs))
    for g in range(nof_prg):
        start = g * re_per_prg
        end = min((g + 1) * re_per_prg, partial_rbs * 12)
        if start < end:
            w_pl = np.asarray(to_host(cfg.get_prg_coefficients(g).to_port_by_layer()))
            assert np.allclose(y_part[:, start:end], w_pl @ x_part[:, start:end], atol=1e-5)


def test_cbf16_rounding_edge_cases() -> None:
    vals = xp.asarray([0.0 + 0.0j, 1.0 - 1.0j, 3.1415927 + 2.7182817j, float("inf") + 0j], dtype=xp.complex64)
    q = complex64_to_cbf16(vals)
    q_np = np.asarray(to_host(q))
    assert q_np[0] == 0.0 + 0.0j
    assert q_np[1] == 1.0 - 1.0j
    assert np.isinf(q_np[3].real)
    assert abs(q_np[2] - complex(3.1415927, 2.7182817)) / abs(complex(3.1415927, 2.7182817)) < 1.0 / 128.0
