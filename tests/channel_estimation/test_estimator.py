"""DMRS channel estimation, noise variance estimation, interpolation, and equalization closed-loop tests."""

import math
import numpy as np

from srsran_cupy import channel_estimation as ce
from srsran_cupy.common import backend
from srsran_cupy.channel_estimation.estimator import _symbol_epochs


def test_siso_dmrs_estimator_and_equalizer_closed_loop():
    """SISO 4-RB 单层 DMRS 信道估计、噪声估计、插值与均衡端到端闭环。"""
    xp = backend.xp
    rng = np.random.default_rng(1001)
    rb_count = 4
    n_sym, n_sc = 14, rb_count * 12
    dmrs_syms = (2, 11)
    width = rb_count * 6

    # 构造平滑频率选择性信道 + 已知 CFO
    k_idx = np.arange(n_sc, dtype=np.float32)
    h_freq = (0.9 * np.exp(-1j * 2 * np.pi * 0.015 * k_idx) + 0.3 * np.exp(-1j * 2 * np.pi * 0.04 * k_idx)).astype(np.complex64)
    true_cfo = 0.03  # cycles per useful symbol
    epochs = backend.to_host(_symbol_epochs(1, n_sym))
    h_true = (h_freq[None, :] * np.exp(1j * 2 * np.pi * epochs[:, None] * true_cfo)).astype(np.complex64)[None, :, :]  # [1, S, K]

    # 生成 QPSK DMRS 导频与全网格数据
    pilots_np = ((rng.integers(0, 2, (1, len(dmrs_syms), width)) * 2 - 1)
                 + 1j * (rng.integers(0, 2, (1, len(dmrs_syms), width)) * 2 - 1)).astype(np.complex64) / np.sqrt(2.0)
    tx_grid = ((rng.integers(0, 2, (1, n_sym, n_sc)) * 2 - 1)
               + 1j * (rng.integers(0, 2, (1, n_sym, n_sc)) * 2 - 1)).astype(np.complex64) / np.sqrt(2.0)

    pk = np.arange(0, n_sc, 2)
    for m, s in enumerate(dmrs_syms):
        tx_grid[0, s, pk] = pilots_np[0, m, :]

    # 通过信道并叠加已知方差的复高斯噪声
    true_nvar = 0.02
    noise = np.sqrt(true_nvar / 2.0) * (rng.standard_normal(tx_grid.shape) + 1j * rng.standard_normal(tx_grid.shape)).astype(np.complex64)
    rx_grid = (h_true * tx_grid + noise).astype(np.complex64)

    cfg = ce.ChannelEstimatorConfig(
        numerology=1,
        rb_start=0,
        rb_count=rb_count,
        dmrs_symbols=dmrs_syms,
        enable_cbf16=True,
    )
    est = ce.estimate_channel(xp.asarray(rx_grid), xp.asarray(pilots_np), cfg)
    assert est.channel_estimates.shape == (1, 1, n_sym, n_sc)
    assert est.noise_variances.shape == (1,)

    # 校验 CFO 与噪声方差估计精度
    cfo_est = float(backend.to_host(est.cfo_normalized)[0, 0])
    nvar_est = float(backend.to_host(est.noise_variances)[0])
    assert abs(cfo_est - true_cfo) < 5e-3
    assert 0.4 * true_nvar < nvar_est < 2.0 * true_nvar

    # 串联均衡器验证数据符号解调误码率为 0
    eq_sym, eq_nv = ce.equalize(xp.asarray(rx_grid), est.channel_estimates, est.noise_variances, algorithm="MMSE")
    eq_sym_h = backend.to_host(eq_sym)[0]
    data_mask = np.ones((n_sym, n_sc), dtype=bool)
    for s in dmrs_syms:
        data_mask[s, :] = False

    hard_bits_rx = (eq_sym_h[data_mask].real > 0) + 1j * (eq_sym_h[data_mask].imag > 0)
    hard_bits_tx = (tx_grid[0][data_mask].real > 0) + 1j * (tx_grid[0][data_mask].imag > 0)
    ber = float(np.mean(hard_bits_rx != hard_bits_tx))
    assert ber == 0.0
    assert np.all(np.isfinite(backend.to_host(eq_nv)))


def test_mimo_2x2_dmrs_estimator_and_zf_closed_loop():
    """选定 2x2 MIMO（FD-OCC DMRS + 信道估计 + 噪声估计 + ZF 均衡）完整闭环。"""
    xp = backend.xp
    rng = np.random.default_rng(2025)
    rb_count = 4
    n_sym, n_sc = 14, rb_count * 12
    dmrs_syms = (2, 11)
    width = rb_count * 6

    # 构造良态 2x2 平滑空间信道 [2, 2, S, K]
    H_spatial = np.array([
        [0.9 + 0.2j, 0.2 - 0.1j],
        [-0.1 + 0.25j, 0.85 - 0.15j],
    ], dtype=np.complex64)
    k_idx = np.arange(n_sc, dtype=np.float32)
    freq_ripple = np.exp(-1j * 2 * np.pi * 0.008 * k_idx).astype(np.complex64)
    H_true = H_spatial[:, :, None, None] * freq_ripple[None, None, None, :]
    H_true = np.broadcast_to(H_true, (2, 2, n_sym, n_sc)).copy()

    # TS 38.211 Type 1 FD-OCC 正交导频：层 0=[+1, +1]，层 1=[+1, -1]
    base_pilot = ((rng.integers(0, 2, (len(dmrs_syms), width)) * 2 - 1)
                  + 1j * (rng.integers(0, 2, (len(dmrs_syms), width)) * 2 - 1)).astype(np.complex64) / np.sqrt(2.0)
    occ_l1 = np.tile(np.array([1.0, -1.0], dtype=np.float32), width // 2)[None, :]
    pilots_np = np.stack([base_pilot, base_pilot * occ_l1], axis=0).astype(np.complex64)  # [2, M, W]

    tx_grid = ((rng.integers(0, 2, (2, n_sym, n_sc)) * 2 - 1)
               + 1j * (rng.integers(0, 2, (2, n_sym, n_sc)) * 2 - 1)).astype(np.complex64) / np.sqrt(2.0)
    pk = np.arange(0, n_sc, 2)
    for m, s in enumerate(dmrs_syms):
        tx_grid[:, s, pk] = pilots_np[:, m, :]

    true_nvar = 0.01
    noise = np.sqrt(true_nvar / 2.0) * (
        rng.standard_normal((2, n_sym, n_sc)) + 1j * rng.standard_normal((2, n_sym, n_sc))
    ).astype(np.complex64)
    rx_grid = np.einsum("rtsk,tsk->rsk", H_true, tx_grid) + noise

    cfg = ce.ChannelEstimatorConfig(
        numerology=1,
        rb_start=0,
        rb_count=rb_count,
        dmrs_symbols=dmrs_syms,
        enable_cbf16=True,
    )
    est = ce.estimate_channel(xp.asarray(rx_grid), xp.asarray(pilots_np), cfg)
    assert est.channel_estimates.shape == (2, 2, n_sym, n_sc)
    assert est.noise_variances.shape == (2,)

    nvar_est = backend.to_host(est.noise_variances)
    assert np.all(nvar_est > 0.3 * true_nvar) and np.all(nvar_est < 3.0 * true_nvar)

    # 串联 2x2 ZF 均衡并校验两层数据符号与输出等效噪声方差
    eq_sym, eq_nv = ce.equalize(xp.asarray(rx_grid), est.channel_estimates, est.noise_variances, algorithm="ZF")
    assert eq_sym.shape == (2, n_sym, n_sc) and eq_nv.shape == (2, n_sym, n_sc)

    eq_sym_h = backend.to_host(eq_sym)
    eq_nv_h = backend.to_host(eq_nv)
    data_mask = np.ones((n_sym, n_sc), dtype=bool)
    for s in dmrs_syms:
        data_mask[s, :] = False

    for layer in range(2):
        rx_q = (eq_sym_h[layer][data_mask].real > 0) + 1j * (eq_sym_h[layer][data_mask].imag > 0)
        tx_q = (tx_grid[layer][data_mask].real > 0) + 1j * (tx_grid[layer][data_mask].imag > 0)
        assert float(np.mean(rx_q != tx_q)) == 0.0
        assert np.all(np.isfinite(eq_nv_h[layer][data_mask])) and np.all(eq_nv_h[layer][data_mask] > 0)
