"""OFDM modulation / demodulation (srsRAN lower/modulation), pure CuPy.

Conventions match srsRAN ofdm_modulator_impl / ofdm_demodulator_impl:
  * grid layout: [nsymb_per_slot, nsubc], nsubc = 12 * bw_rb
  * grid[:, :nsubc/2] -> DFT bins N-nsubc/2..N-1 ; grid[:, nsubc/2:] -> bins 0..nsubc/2-1
  * modulator: unnormalised IDFT * scale * exp(-j*2*pi*f0*t_l)
  * demodulator: DFT * scale * exp(+j*2*pi*f0*t_l) * window-offset compensation
  * t_l: start of symbol l (after its CP) from the subframe start, TS 38.211 5.4
"""
import math

import numpy as np

from ..common.backend import xp

NORMAL, EXTENDED = "NORMAL", "EXTENDED"


def nsymb_per_slot(cp):
    return 12 if cp == EXTENDED else 14


def cp_length(mu, cp, dft_size, symbol_in_subframe):
    """CP length in samples for a symbol index counted within the subframe."""
    if cp == EXTENDED:
        units = 512 >> mu
    else:
        units = 144 >> mu
        if symbol_in_subframe % (7 << mu) == 0:
            units += 16
    return (units * dft_size * (1 << mu)) // 2048


class _OfdmBase:
    def __init__(self, numerology, bw_rb, dft_size, cp=NORMAL, scale=1.0, center_freq_hz=0.0):
        self.mu = int(numerology)
        self.nsubc = 12 * int(bw_rb)
        self.N = int(dft_size)
        if self.N <= self.nsubc:
            raise ValueError("DFT size must exceed the resource grid size")
        self.cp = cp
        self.scale = float(scale)
        self.nsymb = nsymb_per_slot(cp)
        self.slots_per_subframe = 1 << self.mu
        nsf = self.nsymb * self.slots_per_subframe
        self.cp_lens = np.array([cp_length(self.mu, cp, self.N, l) for l in range(nsf)], dtype=np.int64)
        # start of each symbol body (after CP) within the subframe, in samples
        ends = np.cumsum(self.cp_lens + self.N)
        self.body_start = ends - self.N
        self.sym_start = ends - self.N - self.cp_lens  # start of CP
        self.set_center_frequency(center_freq_hz)

    def set_center_frequency(self, f0):
        self.f0 = float(f0)
        fs = 15e3 * (1 << self.mu) * self.N
        sign = self._phase_sign
        phase = sign * 2.0 * math.pi * self.f0 * (self.body_start / fs)
        self.phase_lut = np.exp(1j * phase)

    def _slot_symbols(self, slot_idx):
        s = slot_idx % self.slots_per_subframe
        return np.arange(s * self.nsymb, (s + 1) * self.nsymb)

    def get_symbol_size(self, symbol_in_subframe):
        return int(self.cp_lens[symbol_in_subframe] + self.N)

    def get_slot_size(self, slot_idx):
        idx = self._slot_symbols(slot_idx)
        return int(np.sum(self.cp_lens[idx]) + self.N * self.nsymb)

    def _slot_layout(self, slot_idx):
        """(symbol idx in subframe, CP lengths, CP start offsets within slot)."""
        idx = self._slot_symbols(slot_idx)
        cps = self.cp_lens[idx]
        starts = self.sym_start[idx] - self.sym_start[idx[0]]
        return idx, cps, starts


class OfdmModulator(_OfdmBase):
    _phase_sign = -1.0

    def modulate_slot(self, grid, slot_idx):
        """grid: complex [nsymb, nsubc] (host or device). Returns device complex64 [slot_size]."""
        g = xp.asarray(grid, dtype=xp.complex64)
        h = self.nsubc // 2
        X = xp.zeros((self.nsymb, self.N), dtype=xp.complex64)
        X[:, self.N - h:] = g[:, :h]
        X[:, :h] = g[:, h:]
        idx, cps, starts = self._slot_layout(slot_idx)
        coef = xp.asarray((self.phase_lut[idx] * self.scale * self.N).astype(np.complex64))
        t = xp.fft.ifft(X, axis=1).astype(xp.complex64) * coef[:, None]
        out = xp.empty(self.get_slot_size(slot_idx), dtype=xp.complex64)
        for k in range(self.nsymb):  # CP insertion; 12-14 small copies per slot
            c, s = int(cps[k]), int(starts[k])
            out[s:s + c] = t[k, self.N - c:]
            out[s + c:s + c + self.N] = t[k]
        return out


class OfdmDemodulator(_OfdmBase):
    _phase_sign = 1.0

    def __init__(self, *args, window_offset=0, **kw):
        super().__init__(*args, **kw)
        self.window_offset = int(window_offset)
        if self.window_offset < 0 or self.window_offset >= (144 * self.N) // 2048 and self.window_offset:
            raise ValueError("DFT window offset out of range")
        k = np.arange(self.N)
        self.window_comp = np.exp(1j * 2.0 * math.pi * self.window_offset * k / self.N)

    def demodulate_slot(self, samples, slot_idx):
        """samples: complex [slot_size]. Returns device complex64 grid [nsymb, nsubc]."""
        x = xp.asarray(samples, dtype=xp.complex64)
        idx, cps, starts = self._slot_layout(slot_idx)
        pos = (starts + cps - self.window_offset)[:, None] + np.arange(self.N)[None, :]
        frames = x[xp.asarray(pos)]
        Y = xp.fft.fft(frames, axis=1)
        coef = self.phase_lut[idx][:, None] * self.scale * self.window_comp[None, :]
        Y = (Y * xp.asarray(coef.astype(np.complex64))).astype(xp.complex64)
        h = self.nsubc // 2
        g = xp.empty((self.nsymb, self.nsubc), dtype=xp.complex64)
        g[:, :h] = Y[:, self.N - h:]
        g[:, h:] = Y[:, :h]
        return g
