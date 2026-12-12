"""Independent TS 38.211 checks. No srsRAN vectors or FFT in the DFT oracle."""
import os
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from srsran_cupy.lower_phy import (GPU, NORMAL, EXTENDED, OfdmDemodulator,
                                   OfdmModulator, to_host, xp)


def signal(rng, shape):
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex64)


def timing(mu, n, slot, extended):
    # Derive the prefix in samples from N and half-subframe boundaries.
    count = 12 if extended else 14
    first = slot % (2 ** mu) * count
    start = 0
    for l in range(first + count):
        cp = n // 4 if extended else 9*n//128 + (n*(2**mu)//128 if l % (7*2**mu) == 0 else 0)
        if l >= first:
            yield cp, (start + cp) / (n * 15000 * 2**mu)
        start += cp + n


class TestOFDM(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(42)

    def same(self, value, ref, atol=1e-5):
        self.assertIsInstance(value, xp.ndarray)
        self.assertEqual(value.dtype, np.complex64)
        self.assertTrue(value.flags.c_contiguous)
        self.assertEqual(value.shape, ref.shape)
        np.testing.assert_allclose(to_host(value), ref, atol=atol, rtol=2e-6, equal_nan=False)

    def test_backend(self):
        requested = os.environ.get('SRSRAN_CUPY_BACKEND', 'auto').lower()
        if requested in ('cupy', 'numpy'):
            self.assertEqual(xp.__name__, requested)
        self.assertEqual(GPU, xp.__name__ == 'cupy')

    def test_all_slots_prefixes(self):
        for mu, cp in [(i, NORMAL) for i in range(5)] + [(2, EXTENDED)]:
            for n in (128, 256, 512, 1024, 2048, 4096):
                m = OfdmModulator(mu, 6, n, cp)
                total = 0
                for slot in range(1 << mu):
                    sizes = [n+c for c, _ in timing(mu, n, slot, cp == EXTENDED)]
                    self.assertEqual(m.get_slot_size(slot), sum(sizes))
                    self.assertEqual(sizes, [m.get_symbol_size(slot*m.nsymb+l) for l in range(m.nsymb)])
                    total += sum(sizes)
                self.assertEqual(total, n * 15 * (1 << mu))

    def test_direct_dft_and_idft(self):
        # Signed k at DC, both edges, nonzero f0, negative scale, arbitrary time
        # input (including random CP): a TX/RX pair cannot mask opposite errors.
        for mu, cp, slot in [(0, NORMAL, 0), (2, NORMAL, 3), (2, EXTENDED, 4), (3, NORMAL, 12)]:
            n, width, f0 = 128, 72, 2110000123
            m = OfdmModulator(mu, 6, n, cp, -0.375, f0)
            d = OfdmDemodulator(mu, 6, n, cp, 0.25, f0, window_offset=7)
            grid = signal(self.rng, (m.nsymb, width))
            samples = signal(self.rng, (m.get_slot_size(slot),))
            k = np.arange(-width//2, width//2)
            matrix = np.exp(2j * np.pi * np.outer(k, np.arange(n)) / n)
            tx, rx, pos = [], [], 0
            for l, (c, t) in enumerate(timing(mu, n, slot, cp == EXTENDED)):
                phase = np.exp(2j * np.pi * f0 * t)
                body = np.sum(grid[l, :, None] * matrix, axis=0) * (-0.375 / phase)
                tx.extend([body[-c:], body])
                frame = samples[pos+c-7:pos+c-7+n]
                rx.append(np.sum(frame * matrix.conj(), axis=1) * 0.25 * phase
                          * np.exp(2j * np.pi * 7 * k / n))
                pos += c + n
            self.same(m.modulate_slot(grid, slot), np.concatenate(tx), 8e-6)
            self.same(d.demodulate_slot(samples, slot), np.stack(rx), 8e-6)

    def test_re_edges_and_prefix_exact(self):
        m = OfdmModulator(0, 6, 128)
        for index in (0, 35, 36, 71):
            g = np.zeros((14, 72), np.complex64)
            g[:, index] = 1
            y = to_host(m.modulate_slot(g, 0))
            offset = 0
            for cp, _ in timing(0, 128, 0, False):
                symbol = y[offset:offset+cp+128]
                np.testing.assert_array_equal(symbol[:cp], symbol[-cp:])
                np.testing.assert_allclose(symbol[cp:], np.exp(2j*np.pi*(index-36)*np.arange(128)/128), atol=1e-6)
                offset += cp + 128

    def test_random_roundtrips(self):
        for mu, cp in [(i, NORMAL) for i in range(5)] + [(2, EXTENDED)]:
            for n in (256, 512, 1024, 2048, 4096):
                scale = self.rng.choice([-0.125, 0.7, 1.5])
                slot = int(self.rng.integers(0, 32))
                freq = self.rng.uniform(1e6, 6e9)
                rb = int(self.rng.integers(1, n//12))
                m = OfdmModulator(mu, rb, n, cp, scale, freq)
                d = OfdmDemodulator(mu, rb, n, cp, 1/(scale*n), freq, window_offset=9*n//128-1)
                grid = signal(self.rng, (m.nsymb, m.nsubc))
                self.same(d.demodulate_slot(m.modulate_slot(grid, slot), slot), grid)

    def test_batch_different_lengths_cross_subframe(self):
        for mu, cp, first, slots, ports in [(0, NORMAL, 0, 1, 1), (2, NORMAL, 3, 7, 3),
                                             (3, NORMAL, 6, 10, 2), (2, EXTENDED, 2, 4, 2)]:
            m = OfdmModulator(mu, 12, 256, cp, -0.5, 3360000123)
            d = OfdmDemodulator(mu, 12, 256, cp, -2/256, 3360000123, window_offset=8)
            grid = signal(self.rng, (slots, ports, m.nsymb, 144))
            g = xp.asarray(grid)
            tx = m.modulate_batch(g, first)
            ref = np.stack([np.concatenate([to_host(m.modulate_slot(g[s, p], first+s))
                                            for s in range(slots)]) for p in range(ports)])
            self.same(tx, ref)
            self.same(d.demodulate_batch(tx, slots, first), grid)
            wave = signal(self.rng, tx.shape)
            start, rx = 0, []
            for s in range(slots):
                end = start + m.get_slot_size(first+s)
                rx.append(np.stack([to_host(d.demodulate_slot(wave[p, start:end], first+s)) for p in range(ports)]))
                start = end
            self.same(d.demodulate_batch(wave, slots, first), np.stack(rx))

    def test_cache_reuse_refresh_and_ownership(self):
        for cls in [OfdmModulator, OfdmDemodulator]:
            obj = cls(3, 12, 256)
            tx = cls is OfdmModulator
            fn = obj.modulate_slot if tx else obj.demodulate_slot
            shape = (14, 144) if tx else (obj.get_slot_size(0),)
            x = xp.asarray(signal(self.rng, shape))
            y = fn(x, 0)
            saved = to_host(y).copy()
            layout = obj._layout(0, 1, 1)
            self.assertIs(layout, obj._layout(8, 1, 1))
            self.same(fn(-x, 0), -saved)
            self.same(y, saved)
            obj.set_center_frequency(1000000123)
            self.assertFalse(obj._cache)
            z = fn(x, 0)
            self.assertGreater(float(np.max(abs(to_host(z)-saved))), 0.01)
            fresh = cls(3, 12, 256, center_freq_hz=1000000123)
            expected = fresh.modulate_slot(x, 0) if tx else fresh.demodulate_slot(x, 0)
            self.same(z, to_host(expected))
            self.same(y, saved)

    @unittest.skipUnless(GPU, 'CUDA only')
    def test_no_host_table_upload_on_warm_path(self):
        from unittest.mock import patch
        for block in (OfdmModulator(3, 12, 256), OfdmDemodulator(3, 12, 256, window_offset=7)):
            tx = isinstance(block, OfdmModulator)
            fn = block.modulate_slot if tx else block.demodulate_slot
            inputs = [xp.ones((14, 144) if tx else (block.get_slot_size(i),), dtype=xp.complex64)
                      for i in range(8)]
            plans = [block._layout(i, 1, 1).workspace for i in range(8)]
            self.assertTrue(all(p.plan is plans[0].plan and p.a is plans[0].a and p.b is plans[0].b
                                for p in plans))
            original = xp.asarray

            def device_only(x, *args, **kw):
                self.assertIsInstance(x, xp.ndarray)
                return original(x, *args, **kw)

            with patch.object(xp, 'asarray', device_only):
                for i in range(16):
                    fn(inputs[i % 8], i)
            xp.cuda.get_current_stream().synchronize()

    def test_noncontiguous_and_zeros(self):
        m = OfdmModulator(1, 12, 256)
        d = OfdmDemodulator(1, 12, 256, scale=1/256)
        a = signal(self.rng, (14, 288))
        self.same(d.demodulate_slot(m.modulate_slot(xp.asarray(a)[:, ::2], 0), 0), a[:, ::2])
        self.same(m.modulate_slot(a[:, ::2]*0, 0), np.zeros(m.get_slot_size(0)))

    def test_bad_inputs(self):
        for args in [(-1, 12, 256), (5, 12, 256), (0, 0, 256), (0, 24, 256), (1, 12, 256, 'bad'),
                     (1, 12, 256, EXTENDED), (1, 12, 256, NORMAL, 0), (1, 12, 256, NORMAL, np.nan)]:
            with self.assertRaises(ValueError):
                OfdmModulator(*args)
        for offset in (-1, 0.1, 18):
            with self.assertRaises(ValueError):
                OfdmDemodulator(1, 12, 256, window_offset=offset)
        m, d = OfdmModulator(2, 12, 256), OfdmDemodulator(2, 12, 256)
        for fn, args in [(m.get_symbol_size, (-1,)), (m.get_symbol_size, (56,)),
                         (m.get_slot_size, (-1,)), (m.set_center_frequency, (np.inf,)),
                         (m.modulate_slot, (np.zeros((14, 143)), 0)), (m.modulate_batch, (np.zeros((1, 1)),)),
                         (d.demodulate_slot, (np.zeros(3840), 0)), (d.demodulate_batch, (np.zeros((1, 1)), 0)),
                         (d.demodulate_batch, (np.zeros((1, 1)), 1000000))]:
            with self.assertRaises(ValueError):
                fn(*args)

    @unittest.skipUnless(GPU, 'CUDA only')
    def test_stream_workspace_isolation(self):
        m = OfdmModulator(2, 12, 256)
        with xp.cuda.Stream(non_blocking=True) as a:
            x = m.modulate_slot(np.ones((14, 144)), 0)
        with xp.cuda.Stream(non_blocking=True) as b:
            y = m.modulate_slot(-np.ones((14, 144)), 0)
        a.synchronize()
        b.synchronize()
        self.assertEqual(len(m._cache), 2)
        self.same(x, -to_host(y))

    def test_graph_replay_changed_input(self):
        if not GPU:
            with self.assertRaises(NotImplementedError):
                OfdmModulator(0, 12, 256).capture_slot()
            return
        if os.getenv('OFDM_SKIP_GRAPH') == '1':
            self.skipTest('CUDA Graph disabled explicitly')
        if not hasattr(xp.cuda.Stream, 'begin_capture'):
            self.skipTest('CUDA Graph capture unavailable')
        with xp.cuda.Stream(non_blocking=True) as stream:
            for cls in (OfdmModulator, OfdmDemodulator):
                block = cls(2, 12, 256, center_freq_hz=1.6e9)
                tx = cls is OfdmModulator
                shape = (14, 144) if tx else (block.get_slot_size(1),)
                x = xp.asarray(signal(self.rng, shape))
                graph = block.capture_slot(1)
                expected = to_host((block.modulate_slot if tx else block.demodulate_slot)(x, 1))
                a = graph.replay(x)
                self.same(graph.replay(-x), -expected)
                self.same(a, expected)
                with self.assertRaises(ValueError):
                    graph.replay(x[:-1])
                block.set_center_frequency(0)
                with self.assertRaises(RuntimeError):
                    graph.replay(x)
            stream.synchronize()


if __name__ == '__main__':
    unittest.main(verbosity=2)
