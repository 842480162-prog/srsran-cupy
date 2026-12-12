"""NR slot OFDM. Grid axes: [slot, port, symbol, subcarrier]; waveform: [port, sample]."""
from collections import OrderedDict
import math
import operator
from types import SimpleNamespace

import numpy as np

from ..common.backend import GPU, xp

NORMAL, EXTENDED = 'NORMAL', 'EXTENDED'


def _integer(value, name, minimum=0):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(name + ' must be an integer')
    try:
        value = operator.index(value)
    except TypeError:
        raise ValueError(name + ' must be an integer') from None
    if value < minimum:
        raise ValueError('%s must be >= %d' % (name, minimum))
    return value


def nsymb_per_slot(cp):
    if cp not in (NORMAL, EXTENDED):
        raise ValueError('invalid cyclic prefix')
    return 12 if cp == EXTENDED else 14


def cp_length(mu, cp, dft_size, symbol_in_subframe):
    """CP samples, including the two long normal prefixes per subframe."""
    if cp == EXTENDED:
        units = 512 >> mu
    else:
        units = (144 >> mu) + (16 if symbol_in_subframe % (7 << mu) == 0 else 0)
    return (units * dft_size * (1 << mu)) // 2048


class _OfdmBase:
    window_offset = 0

    def __init__(self, numerology, bw_rb, dft_size, cp=NORMAL, scale=1.0, center_freq_hz=0.0):
        self.mu = _integer(numerology, 'numerology')
        self.nsubc = 12 * _integer(bw_rb, 'bw_rb', 1)
        self.N = _integer(dft_size, 'dft_size', 1)
        if self.mu > 4 or (cp == EXTENDED and self.mu != 2):
            raise ValueError('expected mu=0..4; extended CP requires mu=2')
        if self.N <= self.nsubc or self.N > 65536:
            raise ValueError('DFT size must exceed grid width and be <= 65536')
        self.cp = cp
        self.scale = float(scale)
        if not math.isfinite(self.scale) or self.scale == 0:
            raise ValueError('scale must be finite and nonzero')
        self.nsymb = nsymb_per_slot(cp)
        self.slots_per_subframe = 1 << self.mu
        nsf = self.nsymb * self.slots_per_subframe
        self.cp_lens = np.array([cp_length(self.mu, cp, self.N, i) for i in range(nsf)])
        self.body_start = np.cumsum(self.cp_lens + self.N) - self.N
        self.sym_start = self.body_start - self.cp_lens
        self._max_symbol = self.N + int(self.cp_lens.max())
        self._sizes = tuple(map(int, (self.cp_lens + self.N).reshape(-1, self.nsymb).sum(1)))
        self._cache = OrderedDict()
        self.set_center_frequency(center_freq_hz)

    def set_center_frequency(self, f0):
        f0 = float(f0)
        if not math.isfinite(f0):
            raise ValueError('center frequency must be finite')
        self.f0 = f0
        fs = 15e3 * self.slots_per_subframe * self.N
        phase = (-1 if self._tx else 1) * 2 * math.pi * f0 * (self.body_start / fs)
        self.phase_lut = np.exp(1j * phase)
        self._cache.clear()

    def _config(self):
        return self.f0, self.scale, self.window_offset

    def get_symbol_size(self, symbol_in_subframe):
        i = _integer(symbol_in_subframe, 'symbol_in_subframe')
        if i >= len(self.cp_lens):
            raise ValueError('symbol index outside subframe')
        return int(self.cp_lens[i] + self.N)

    def get_slot_size(self, slot_idx):
        return self._sizes[_integer(slot_idx, 'slot_idx') % self.slots_per_subframe]

    def _layout(self, first, count, ports, cache=True):
        first = _integer(first, 'slot_idx') % self.slots_per_subframe
        count = _integer(count, 'slots', 1)
        ports = _integer(ports, 'ports', 1)
        rows = count * self.nsymb * ports
        if rows > 65535 or rows * self._max_symbol >= 2**31:
            raise ValueError('batch too large; split into smaller calls')
        stream = (xp.cuda.runtime.getDevice(), xp.cuda.get_current_stream().ptr) if GPU else None
        # On GPU cache four shapes, not four slot numbers: at mu=3/4 a
        # four-slot FIFO would rebuild the workspace every time around.
        key = (None if GPU else first, count, ports, stream, self._config())
        layouts = self._cache.get(key, {}) if cache else {}
        if layouts:
            self._cache.move_to_end(key)
            if first in layouts:
                return layouts[first]

        idx = (first * self.nsymb + np.arange(count * self.nsymb)) % len(self.cp_lens)
        steps = self.N + self.cp_lens[idx]
        starts = np.concatenate(([0], np.cumsum(steps)))
        phase = (self.phase_lut[idx] * self.scale).astype(np.complex64)
        half = self.nsubc // 2
        bins = np.arange(-half, half) % self.N
        ramp = np.exp((2j * math.pi * self.window_offset / self.N) * bins).astype(np.complex64)
        layout = SimpleNamespace(grid=(count, ports, self.nsymb, self.nsubc),
                                 wave=(ports, int(starts[-1])))
        if GPU:
            from ._cuda import Workspace
            shared = next(iter(layouts.values())).workspace if layouts else None
            layout.workspace = Workspace(self.N, self.nsubc, self.nsymb, ports, starts,
                                         phase, ramp, self.window_offset, self._tx, shared)
        else:
            layout.bins = bins
            layout.phase = phase.reshape(count, 1, self.nsymb, 1)
            layout.ramp = ramp
            if self._tx:
                layout.bodies = np.zeros(layout.grid[:-1] + (self.N,), np.complex64)
                symbol = np.repeat(np.arange(len(idx)), steps)
                layout.gather = symbol * self.N + (np.arange(starts[-1]) - starts[symbol+1]) % self.N
            else:
                layout.gather = (starts[1:, None] - self.N - self.window_offset + np.arange(self.N))
        if cache:
            layouts[first] = layout
            self._cache[key] = layouts
            if len(self._cache) > 4:
                self._cache.popitem(last=False)
        return layout

    def _run(self, x, first, count, ports, single):
        p = self._layout(first, count, ports)
        src, dest = (p.grid, p.wave) if self._tx else (p.wave, p.grid)
        if single:
            src, dest = src[2:] if self._tx else src[1:], dest[1:] if self._tx else dest[2:]
        if x.shape != src:
            raise ValueError('expected shape %r, got %r' % (src, x.shape))
        if GPU:
            out = xp.empty(dest, dtype=xp.complex64)
            p.workspace.run(x, out)
            return out
        return self._numpy(x.reshape(p.grid if self._tx else p.wave), p).reshape(dest)

    def capture_slot(self, slot_idx=0):
        """Capture a fixed single-slot call on the current non-default CUDA stream."""
        if not GPU or not hasattr(xp.cuda.Stream, 'begin_capture'):
            raise NotImplementedError('CUDA stream capture is unavailable')
        if xp.cuda.get_current_stream().ptr == 0:
            raise ValueError('use with cupy.cuda.Stream(non_blocking=True)')
        from ._cuda import SlotGraph
        p = self._layout(slot_idx, 1, 1, cache=False)
        g, w = p.grid[2:], p.wave[1:]
        return SlotGraph(self, p, g if self._tx else w, w if self._tx else g)


def _input(x):
    return xp.asarray(x, dtype=xp.complex64, order='C')


class OfdmModulator(_OfdmBase):
    _tx = True

    def modulate_slot(self, grid, slot_idx):
        """[symbol, subcarrier] -> [sample]."""
        return self._run(_input(grid), slot_idx, 1, 1, True)

    def modulate_batch(self, grids, slot_idx=0):
        """[slot, port, symbol, subcarrier] -> [port, concatenated samples]."""
        grids = _input(grids)
        if grids.ndim != 4:
            raise ValueError('expected [slot, port, symbol, subcarrier]')
        return self._run(grids, slot_idx, grids.shape[0], grids.shape[1], False)

    def _numpy(self, x, p):
        h = self.nsubc // 2
        p.bodies[..., -h:] = x[..., :h]
        p.bodies[..., :h] = x[..., h:]
        t = np.fft.ifft(p.bodies, axis=-1, norm='forward').astype(np.complex64)
        t *= p.phase
        return np.take(t.swapaxes(0, 1).reshape(p.wave[0], -1), p.gather, axis=1)


class OfdmDemodulator(_OfdmBase):
    _tx = False

    def __init__(self, *args, window_offset=0, **kw):
        super().__init__(*args, **kw)
        self._offset = _integer(window_offset, 'window_offset')
        if self._offset and self._offset >= min(self.cp_lens):
            raise ValueError('DFT window offset out of range')

    @property
    def window_offset(self):
        return self._offset

    def demodulate_slot(self, samples, slot_idx):
        """[sample] -> [symbol, subcarrier]."""
        return self._run(_input(samples), slot_idx, 1, 1, True)

    def demodulate_batch(self, samples, slots, slot_idx=0):
        """[port, concatenated samples] -> [slot, port, symbol, subcarrier]."""
        samples = _input(samples)
        if samples.ndim != 2:
            raise ValueError('expected [port, concatenated samples]')
        return self._run(samples, slot_idx, slots, samples.shape[0], False)

    def _numpy(self, x, p):
        frames = np.take(x, p.gather, axis=1)
        y = np.fft.fft(frames, axis=-1)
        grid = np.take(y, p.bins, axis=-1).astype(np.complex64)
        grid = grid.reshape(p.wave[0], p.grid[0], self.nsymb, self.nsubc).swapaxes(0, 1)
        grid *= p.phase
        if self.window_offset:
            grid *= p.ramp
        return np.ascontiguousarray(grid)
