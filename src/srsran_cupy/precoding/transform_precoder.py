# -*- coding: utf-8 -*-
"""
Transform Precoder & Deprecoder (NumPy / CuPy).

Reference C++ sources (srsRAN_Project release_25_10, AGPL-3.0-or-later):
- include/srsran/phy/generic_functions/transform_precoding/transform_precoder.h
- lib/phy/generic_functions/transform_precoding/transform_precoder_dft_impl.cpp
- lib/phy/generic_functions/transform_precoding/transform_precoding_factories.cpp
- include/srsran/ran/transform_precoding/transform_precoding_helpers.h

Standard reference: 3GPP TS 38.211 Section 6.3.1.4 (PUSCH) & 6.3.2.6.4 (PUCCH).
- Valid PRB counts satisfy M_RB = 2^a2 * 3^a3 * 5^a5 for 1 <= M_RB <= 275.
- TX transform precoding: ortho DFT of size M_sc = 12 * M_RB per OFDM symbol.
- RX transform deprecoding: ortho IDFT of size M_sc = 12 * M_RB per OFDM symbol.
- RX noise variance deprecoding: per-symbol mean over valid (>0 and finite) REs;
  non-positive / NaN / Inf entries are excluded from mean and preserved unchanged.
"""

from typing import Any, Optional, Tuple

from srsran_cupy.common.backend import xp

from .precoding_constants import MAX_NOF_PRBS, NRE


def _build_valid_nof_prbs_mask() -> Tuple[bool, ...]:
    """Exact 276-entry mask matching srsran::transform_precoding::get_valid_nof_prbs()."""
    mask = [False] * (MAX_NOF_PRBS + 1)
    for n in range(1, MAX_NOF_PRBS + 1):
        val = n
        for p in (2, 3, 5):
            while val % p == 0:
                val //= p
        if val == 1:
            mask[n] = True
    return tuple(mask)


VALID_NOF_PRBS_MASK = _build_valid_nof_prbs_mask()
VALID_NOF_PRBS_LIST = tuple(i for i, ok in enumerate(VALID_NOF_PRBS_MASK) if ok)


def is_nof_prbs_valid(nof_prb: int) -> bool:
    """Check if `nof_prb` is a valid transform precoding PRB allocation."""
    if nof_prb < 0 or nof_prb >= len(VALID_NOF_PRBS_MASK):
        return False
    return VALID_NOF_PRBS_MASK[nof_prb]


def get_nof_prbs_upper_bound(nof_prb: int) -> Optional[int]:
    """Smallest valid PRB count >= `nof_prb`, or None if out of range."""
    if nof_prb < 0 or nof_prb > MAX_NOF_PRBS:
        return None
    for n in range(nof_prb, MAX_NOF_PRBS + 1):
        if VALID_NOF_PRBS_MASK[n]:
            return n
    return None


def get_nof_prbs_lower_bound(nof_prb: int) -> Optional[int]:
    """Largest valid PRB count <= `nof_prb`, or None if none exists."""
    if nof_prb < 0 or nof_prb > MAX_NOF_PRBS:
        return None
    for n in range(nof_prb, -1, -1):
        if VALID_NOF_PRBS_MASK[n]:
            return n
    return None


class TransformPrecoder:
    """Backend-agnostic (NumPy / CuPy) Transform Precoder / Deprecoder."""

    def __init__(self, max_nof_prb: int = MAX_NOF_PRBS) -> None:
        if not (1 <= max_nof_prb <= MAX_NOF_PRBS):
            raise ValueError("max_nof_prb {} out of range [1, {}]".format(max_nof_prb, MAX_NOF_PRBS))
        self.max_nof_prb = int(max_nof_prb)

    def _validate_and_reshape(self, arr: Any, M_rb: Optional[int]) -> Tuple[Any, Tuple[int, ...], int]:
        if arr.ndim == 1:
            if M_rb is None:
                if arr.size % NRE != 0:
                    raise ValueError("Input size ({}) must be a multiple of 12".format(arr.size))
                m_rb = arr.size // NRE
                m_sc = arr.size
            else:
                m_rb = int(M_rb)
                m_sc = m_rb * NRE
                if arr.size % m_sc != 0:
                    raise ValueError(
                        "1D input size ({}) must be divisible by M_sc = 12 * M_rb ({})".format(arr.size, m_sc)
                    )
            self._validate_prb(m_rb)
            reshaped = arr.reshape(-1, m_sc)
            return reshaped, arr.shape, m_rb

        if arr.ndim >= 2:
            m_sc = int(arr.shape[-1])
            if m_sc % NRE != 0:
                raise ValueError("Last dimension M_sc ({}) must be a multiple of 12".format(m_sc))
            m_rb = m_sc // NRE
            if M_rb is not None and int(M_rb) != m_rb:
                raise ValueError("Provided M_rb ({}) does not match last dimension ({} / 12)".format(M_rb, m_sc))
            self._validate_prb(m_rb)
            return arr, arr.shape, m_rb

        raise ValueError("Input tensor must have ndim >= 1, got {}".format(arr.ndim))

    def _validate_prb(self, m_rb: int) -> None:
        if not is_nof_prbs_valid(m_rb):
            raise ValueError("M_rb = {} is not a valid 2^a*3^b*5^c transform precoding PRB count".format(m_rb))
        if m_rb > self.max_nof_prb:
            raise ValueError("M_rb = {} exceeds initialized max_nof_prb = {}".format(m_rb, self.max_nof_prb))

    def precode_ofdm_symbol(self, input_data: Any, M_rb: Optional[int] = None) -> Any:
        """Apply TX Transform Precoding (ortho DFT) along the subcarrier axis."""
        x = xp.asarray(input_data, dtype=xp.complex64)
        x_view, orig_shape, _ = self._validate_and_reshape(x, M_rb)
        out = xp.fft.fft(x_view, axis=-1, norm="ortho").astype(xp.complex64, copy=False)
        return out.reshape(orig_shape)

    def deprecode_ofdm_symbol(self, input_data: Any, M_rb: Optional[int] = None) -> Any:
        """Revert Transform Precoding (ortho IDFT) along the subcarrier axis."""
        y = xp.asarray(input_data, dtype=xp.complex64)
        y_view, orig_shape, _ = self._validate_and_reshape(y, M_rb)
        out = xp.fft.ifft(y_view, axis=-1, norm="ortho").astype(xp.complex64, copy=False)
        return out.reshape(orig_shape)

    def deprecode_ofdm_symbol_noise(self, input_noise: Any, M_rb: Optional[int] = None) -> Any:
        """Compute resultant noise variance after transform deprecoding.

        Only finite positive values (`value > 0` and not NaN/Inf) contribute to the mean;
        valid entries are replaced with the per-symbol mean and invalid entries are preserved.
        """
        n_in = xp.asarray(input_noise, dtype=xp.float32)
        n_view, orig_shape, _ = self._validate_and_reshape(n_in, M_rb)

        valid_mask = (n_view > xp.float32(0.0)) & xp.isfinite(n_view)
        valid_vals = xp.where(valid_mask, n_view, xp.float32(0.0))
        valid_counts = xp.sum(valid_mask.astype(xp.float32), axis=-1, keepdims=True)
        valid_sums = xp.sum(valid_vals, axis=-1, keepdims=True)

        mean_vals = xp.where(
            valid_counts > xp.float32(0.0),
            valid_sums / xp.maximum(valid_counts, xp.float32(1.0)),
            xp.float32(0.0),
        )
        mean_bcast = xp.broadcast_to(mean_vals, n_view.shape)
        out = xp.where(valid_mask, mean_bcast, n_view).astype(xp.float32, copy=False)
        return xp.ascontiguousarray(out).reshape(orig_shape)


def create_dft_transform_precoder(max_nof_prb: int = MAX_NOF_PRBS) -> TransformPrecoder:
    """Factory matching srsran::create_dft_transform_precoder_factory."""
    return TransformPrecoder(max_nof_prb=max_nof_prb)


def precode_ofdm_symbol(input_data: Any, M_rb: Optional[int] = None) -> Any:
    """Functional public entry point for TX transform precoding."""
    return TransformPrecoder().precode_ofdm_symbol(input_data, M_rb=M_rb)


def deprecode_ofdm_symbol(input_data: Any, M_rb: Optional[int] = None) -> Any:
    """Functional public entry point for RX transform deprecoding."""
    return TransformPrecoder().deprecode_ofdm_symbol(input_data, M_rb=M_rb)


def deprecode_ofdm_symbol_noise(input_noise: Any, M_rb: Optional[int] = None) -> Any:
    """Functional public entry point for RX transform noise variance deprecoding."""
    return TransformPrecoder().deprecode_ofdm_symbol_noise(input_noise, M_rb=M_rb)


# Backward-compatible aliases
TransformPrecoderGPU = TransformPrecoder
create_dft_transform_precoder_gpu = create_dft_transform_precoder

__all__ = [
    "VALID_NOF_PRBS_MASK",
    "VALID_NOF_PRBS_LIST",
    "is_nof_prbs_valid",
    "get_nof_prbs_upper_bound",
    "get_nof_prbs_lower_bound",
    "TransformPrecoder",
    "TransformPrecoderGPU",
    "create_dft_transform_precoder",
    "create_dft_transform_precoder_gpu",
    "precode_ofdm_symbol",
    "deprecode_ofdm_symbol",
    "deprecode_ofdm_symbol_noise",
]
