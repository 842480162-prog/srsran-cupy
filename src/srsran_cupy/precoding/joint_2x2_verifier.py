# -*- coding: utf-8 -*-
"""
2x2 Joint Offline Verification Harness (Group 8 Precoding/LayerMap <-> Group 5 ZF Equalization).

Reference C++ sources (srsRAN_Project release_25_10, AGPL-3.0-or-later):
- lib/phy/upper/equalization/equalize_zf_1xn.h
- lib/phy/upper/equalization/equalize_zf_2xn.h
- lib/phy/upper/equalization/channel_equalizer_generic_impl.cpp

Provides an srsRAN-aligned ZF 1xN / 2xN reference equalizer and end-to-end 2x2 chain
on the active backend (NumPy / CuPy, cuBLAS-free) until Group 5's equalizer module is merged.
"""

import math
from typing import Any, Callable, Dict, Optional, Sequence, Tuple
import numpy as np

from srsran_cupy.common.backend import to_host, xp

from .channel_precoder import ChannelPrecoder
from .layer_mapper import LayerMapper
from .precoding_constants import complex64_to_cbf16
from .precoding_weight_matrix import PrecodingWeightMatrix


def equalize_zf_1xn(
    rx_symbols: Any,
    ch_estimates: Any,
    noise_var_est: Sequence[float],
    tx_scaling: float = 1.0,
    quantize_inputs_cbf16: bool = True,
) -> Tuple[Any, Any]:
    """Reference of `srsran::equalize_zf_1xn` (1 TX layer, N RX ports)."""
    rx = xp.asarray(rx_symbols, dtype=xp.complex64)
    ch = xp.asarray(ch_estimates, dtype=xp.complex64)
    if quantize_inputs_cbf16:
        rx = complex64_to_cbf16(rx)
        ch = complex64_to_cbf16(ch)

    if ch.ndim == 2:
        ch = ch[:, :, None]
    nof_rx_ports = int(rx.shape[0])
    h0 = ch[:, :, 0]  # (Nr, nof_re)
    nvar_arr = xp.asarray(list(noise_var_est), dtype=xp.float32).reshape(nof_rx_ports, 1)

    h_norm_sq = xp.real(h0) ** 2 + xp.imag(h0) ** 2
    valid_port = (
        (h_norm_sq > xp.float32(0.0))
        & xp.isfinite(h_norm_sq)
        & (nvar_arr > xp.float32(0.0))
        & xp.isfinite(nvar_arr)
    )

    ch_mod_sq = xp.sum(xp.where(valid_port, h_norm_sq, xp.float32(0.0)), axis=0)
    nvar_acc = xp.sum(xp.where(valid_port, h_norm_sq * nvar_arr, xp.float32(0.0)), axis=0)
    re_out = xp.sum(xp.where(valid_port, rx * xp.conj(h0), xp.complex64(0.0)), axis=0)

    d_pinv = xp.float32(tx_scaling) * ch_mod_sq
    normal_mask = (
        (d_pinv > xp.float32(0.0))
        & xp.isfinite(d_pinv)
        & (nvar_acc > xp.float32(0.0))
        & xp.isfinite(nvar_acc)
    )

    safe_d = xp.where(normal_mask, d_pinv, xp.float32(1.0))
    d_rcp = xp.float32(1.0) / safe_d

    eq_symbols = xp.where(normal_mask, re_out * d_rcp, xp.complex64(0.0)).astype(xp.complex64)
    eq_nvars = xp.where(normal_mask, nvar_acc * d_rcp * d_rcp, xp.float32(xp.inf)).astype(xp.float32)
    return eq_symbols, eq_nvars


def equalize_zf_2xn(
    rx_symbols: Any,
    ch_estimates: Any,
    noise_var_est: float,
    tx_scaling: float = 1.0,
    quantize_inputs_cbf16: bool = True,
) -> Tuple[Any, Any]:
    """Reference of `srsran::equalize_zf_2xn` (2 TX layers, N>=2 RX ports).

    Returns interleaved 1D `(eq_symbols, eq_noise_vars)` matching Group 5 output format.
    """
    rx = xp.asarray(rx_symbols, dtype=xp.complex64)
    ch = xp.asarray(ch_estimates, dtype=xp.complex64)
    if rx.ndim != 2 or ch.ndim != 3:
        raise ValueError("Expected rx (Nr, Nre) and ch (Nr, Nre, 2), got {} and {}".format(rx.shape, ch.shape))
    if ch.shape[2] != 2:
        raise ValueError("equalize_zf_2xn requires 2 tx layers, got {}".format(ch.shape[2]))
    if rx.shape[0] < 2 or rx.shape[0] != ch.shape[0] or rx.shape[1] != ch.shape[1]:
        raise ValueError("Incompatible rx {} and ch {} dimensions".format(rx.shape, ch.shape))

    nof_re = int(rx.shape[1])
    if (not isinstance(noise_var_est, (int, float))) or (not math.isfinite(noise_var_est)) or noise_var_est <= 0.0:
        return xp.zeros(2 * nof_re, dtype=xp.complex64), xp.full(2 * nof_re, xp.inf, dtype=xp.float32)

    if quantize_inputs_cbf16:
        rx = complex64_to_cbf16(rx)
        ch = complex64_to_cbf16(ch)

    h0 = ch[:, :, 0]  # (Nr, nof_re)
    h1 = ch[:, :, 1]  # (Nr, nof_re)

    norm_sq_0 = xp.sum(xp.real(h0) ** 2 + xp.imag(h0) ** 2, axis=0)
    norm_sq_1 = xp.sum(xp.real(h1) ** 2 + xp.imag(h1) ** 2, axis=0)

    xi = xp.sum(xp.conj(h0) * h1, axis=0)
    xi_conj = xp.conj(xi)
    xi_mod_sq = xp.real(xi) ** 2 + xp.imag(xi) ** 2

    m0 = xp.sum(xp.conj(h0) * rx, axis=0)
    m1 = xp.sum(xp.conj(h1) * rx, axis=0)

    scale_f32 = xp.float32(tx_scaling)
    nvar_f32 = xp.float32(noise_var_est)
    d_pinv = scale_f32 * (norm_sq_0 * norm_sq_1 - xi_mod_sq)
    d_nvars = scale_f32 * d_pinv

    normal_mask = (
        (d_pinv > xp.float32(0.0))
        & xp.isfinite(d_pinv)
        & xp.isfinite(d_nvars)
        & (d_nvars > xp.float32(0.0))
    )
    safe_dp = xp.where(normal_mask, d_pinv, xp.float32(1.0))
    safe_dn = xp.where(normal_mask, d_nvars, xp.float32(1.0))

    d_pinv_rcp = xp.float32(1.0) / safe_dp
    d_nvars_rcp = xp.float32(1.0) / safe_dn

    l0 = ((norm_sq_1 * m0) - (xi * m1)) * d_pinv_rcp
    l1 = ((norm_sq_0 * m1) - (xi_conj * m0)) * d_pinv_rcp

    nv0 = nvar_f32 * norm_sq_1 * d_nvars_rcp
    nv1 = nvar_f32 * norm_sq_0 * d_nvars_rcp

    l0 = xp.where(normal_mask, l0, xp.complex64(0.0))
    l1 = xp.where(normal_mask, l1, xp.complex64(0.0))
    nv0 = xp.where(normal_mask, nv0, xp.float32(xp.inf))
    nv1 = xp.where(normal_mask, nv1, xp.float32(xp.inf))

    eq_symbols = xp.stack([l0, l1], axis=1).reshape(-1).astype(xp.complex64)
    eq_nvars = xp.stack([nv0, nv1], axis=1).reshape(-1).astype(xp.float32)
    return eq_symbols, eq_nvars


def run_2x2_joint_chain(
    codewords: Sequence[Any],
    precoding: PrecodingWeightMatrix,
    channel_2x2: Any,
    noise_variance: float = 1e-4,
    seed: int = 0,
    quantize_cbf16: bool = True,
    equalizer_fn: Optional[Callable[..., Tuple[Any, Any]]] = None,
) -> Dict[str, Any]:
    """Run full Group 8 + Group 5 2x2 MIMO offline verification chain on active backend."""
    if precoding.get_nof_layers() != 2 or precoding.get_nof_ports() != 2:
        raise ValueError(
            "2x2 joint verification requires a (2 layers, 2 ports) precoding matrix, got ({}, {})".format(
                precoding.get_nof_layers(), precoding.get_nof_ports()
            )
        )

    mapper = LayerMapper(max_layers=4)
    precoder = ChannelPrecoder(default_quantize_cbf16=quantize_cbf16)

    num_codewords = len(codewords)
    tx_layers = mapper.map_layers(codewords, num_layers=2, output_layout="layer_first")  # (2, nof_re)
    nof_re = int(tx_layers.shape[1])

    tx_ports = precoder.apply_precoding(tx_layers, precoding, quantize_cbf16=quantize_cbf16)

    h_ch = xp.asarray(channel_2x2, dtype=xp.complex64)
    if h_ch.shape == (2, 2):
        h_ch_re = xp.broadcast_to(h_ch[:, :, None], (2, 2, nof_re)).copy()
    elif h_ch.shape == (2, 2, nof_re):
        h_ch_re = h_ch
    else:
        raise ValueError("channel_2x2 must be (2, 2) or (2, 2, {}), got {}".format(nof_re, h_ch.shape))

    # Elementwise broadcast + sum avoids cuBLAS on Orin NX
    w_pl = precoding.to_port_by_layer()  # (2 ports, 2 layers)
    rx_clean = xp.sum(h_ch_re * tx_ports[None, :, :], axis=1).astype(xp.complex64, copy=False)  # (2, nof_re)
    h_eff = xp.sum(h_ch_re[:, :, :, None] * w_pl[None, :, None, :], axis=1).astype(xp.complex64, copy=False)  # (2, nof_re, 2)

    if noise_variance > 0.0:
        rng = np.random.RandomState(seed)
        sigma = math.sqrt(noise_variance / 2.0)
        noise_host = (
            rng.normal(0.0, sigma, size=rx_clean.shape) + 1j * rng.normal(0.0, sigma, size=rx_clean.shape)
        ).astype(np.complex64)
        rx_sig = rx_clean + xp.asarray(noise_host, dtype=xp.complex64)
        eq_nvar_input = float(noise_variance)
    else:
        rx_sig = rx_clean
        eq_nvar_input = 1e-12

    eq_fn = equalize_zf_2xn if equalizer_fn is None else equalizer_fn
    eq_interleaved, eq_nvars = eq_fn(
        rx_sig,
        h_eff,
        noise_var_est=eq_nvar_input,
        tx_scaling=1.0,
        quantize_inputs_cbf16=quantize_cbf16,
    )

    recovered_cws = mapper.demap_layers(
        eq_interleaved,
        num_codewords=num_codewords,
        num_layers=2,
        input_layout="interleaved",
    )

    cw_mse = []
    for orig, rec in zip(codewords, recovered_cws):
        orig_dev = xp.asarray(orig, dtype=xp.complex64)
        diff = orig_dev - rec
        mse_val = xp.mean(xp.real(diff) ** 2 + xp.imag(diff) ** 2)
        cw_mse.append(float(np.asarray(to_host(mse_val)).item()))

    return {
        "tx_layers": tx_layers,
        "tx_ports": tx_ports,
        "rx_symbols": rx_sig,
        "h_eff": h_eff,
        "eq_interleaved": eq_interleaved,
        "eq_nvars": eq_nvars,
        "recovered_codewords": recovered_cws,
        "codeword_mse": cw_mse,
        "max_mse": max(cw_mse),
    }


# Backward-compatible aliases
equalize_zf_1xn_gpu = equalize_zf_1xn
equalize_zf_2xn_gpu = equalize_zf_2xn

__all__ = [
    "equalize_zf_1xn",
    "equalize_zf_2xn",
    "equalize_zf_1xn_gpu",
    "equalize_zf_2xn_gpu",
    "run_2x2_joint_chain",
]
