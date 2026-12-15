"""9 号接收链：官方上行向量、DL1 离线对端和 CPU 无 CuPy 导入检查。"""
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from srsran_cupy.common.backend import GPU, xp, to_host
from srsran_cupy.channel_processors.ul import pusch_rx, pdsch_rx_offline, validate
from srsran_cupy.channel_processors._ul_front import soft_demodulate
from srsran_cupy.channel_processors._ul_uci_short import decode_short
from srsran_cupy.channel_processors.modem import modulate


def fixture(direction, index):
    from fixtures9 import fixture as load
    return load(direction, index)


class TestUlPrimitives(unittest.TestCase):
    def test_saturation_order_and_empty_observation(self):
        # 每次叠加均饱和，120+120-120 的最终结果为 0，单比特零值判 1。
        llr = xp.asarray([120, 0, 120, 0, -120, 0], dtype=xp.int8)
        bits, valid, metric = decode_short(llr, 1, 2)
        np.testing.assert_array_equal(to_host(bits), [1])
        self.assertTrue(valid)
        self.assertEqual(metric, 1.0)
        bits, valid, metric = decode_short(xp.zeros(32, dtype=xp.int8), 10, 2)
        np.testing.assert_array_equal(to_host(bits), np.ones(10, dtype=np.uint8))
        self.assertFalse(valid)
        self.assertEqual(metric, 0.0)

    def test_all_qam_labels_and_erasure(self):
        for modulation, qm in [('QPSK', 2), ('16QAM', 4), ('64QAM', 6), ('256QAM', 8)]:
            with self.subTest(modulation=modulation):
                bits = ((xp.arange(1 << qm, dtype=xp.uint32)[:, None]
                         >> xp.arange(qm - 1, -1, -1, dtype=xp.int32).astype(xp.uint32)) & 1).astype(xp.uint8).ravel()
                symbols = modulate(bits, modulation)
                floating, quantized = soft_demodulate(symbols, xp.asarray(1e-6, xp.float32), modulation)
                np.testing.assert_array_equal(to_host(quantized < 0), to_host(bits))
                self.assertEqual(quantized.dtype, xp.int8)
                self.assertTrue(bool(xp.all(xp.isfinite(floating))))
                _, erased = soft_demodulate(symbols, xp.full(symbols.shape, xp.inf, xp.float32), modulation)
                self.assertFalse(bool(xp.any(erased)))

    def test_cpu_process_never_imports_cupy(self):
        script = '''
import importlib.abc, os, sys
class DenyCupy(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in ('cupy', 'cupyx'):
            raise AssertionError('CPU attempted to import ' + fullname)
sys.meta_path.insert(0, DenyCupy())
os.environ['SRSRAN_CUPY_BACKEND'] = 'numpy'
sys.path.insert(0, sys.argv[1])
from srsran_cupy.channel_processors.ul import pusch_rx, pdsch_rx_offline
from srsran_cupy.channel_processors._ul_front import soft_demodulate
from srsran_cupy.channel_processors._ul_uci_short import decode_short
from srsran_cupy.common.backend import GPU, xp
assert not GPU and xp.__name__ == 'numpy'
assert not any(k.split('.')[0] in ('cupy', 'cupyx') for k in sys.modules)
decode_short(xp.asarray([120, 120], dtype=xp.int8), 1, 2)
'''
        done = subprocess.run([sys.executable, '-I', '-B', '-c', script, str(ROOT / 'src')],
                              capture_output=True, text=True, timeout=60)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)


class TestUlOfficial(unittest.TestCase):
    def test_front_scalar_stages_are_arrays(self):
        from srsran_cupy.channel_processors._ul_front import receive
        cfg, grid, _ = fixture('pusch', 0)
        _, _, stages, _ = receive(xp.asarray(grid), cfg)
        for name, value in stages.items():
            with self.subTest(stage=name):
                self.assertIsInstance(value, xp.ndarray)
        for name in ('noise_raw', 'noise_upstream', 'noise_variance', 'rsrp', 'cfo_normalized'):
            self.assertEqual(stages['rx_port0_' + name].shape, ())

    def test_all_27_pusch(self):
        for index in range(27):
            with self.subTest(index=index):
                cfg, grid, expected = fixture('pusch', index)
                result = pusch_rx(xp.asarray(grid), cfg)
                self.assertTrue(result.tb_crc_ok)
                for name, reference in zip(('tb_bytes', 'harq', 'csi1', 'csi2'), expected):
                    actual = getattr(result, name)
                    self.assertIsInstance(actual, xp.ndarray)
                    np.testing.assert_array_equal(to_host(actual), reference)
                    if name != 'tb_bytes':
                        self.assertEqual(result.status[name], 'valid' if reference.size else 'unknown')
                self.assertTrue(all(isinstance(value, xp.ndarray) for value in result.stages.values()))
                self.assertEqual(result.stages['data_llr'].dtype, xp.int8)
                self.assertEqual(result.diagnostics['coding']['tb_crc_ok'], result.tb_crc_ok)
                self.assertEqual(result.diagnostics['front']['payload_backend'], 'CuPy CUDA' if GPU else 'NumPy CPU')

    def test_invalid_grid_and_config(self):
        cfg, grid, _ = fixture('pusch', 0)
        for change in (dict(extra=1), dict(rx_ports=[1]), dict(alpha=1.01), dict(low_papr_n_id=1)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate(dict(cfg, **change))
        for bad in (xp.asarray(grid.real), xp.asarray(grid)[:, :, ::-1]):
            with self.assertRaises((TypeError, ValueError)):
                pusch_rx(bad, cfg)
        for value in (xp.nan, xp.inf):
            bad = xp.asarray(grid).copy()
            bad[0, 0, 0] = value  # 位于分配区域以外，仍必须拒绝。
            with self.assertRaises(ValueError):
                pusch_rx(bad, cfg)
        bad = xp.zeros(grid.shape, xp.complex64)
        with self.assertRaises(ValueError):
            pusch_rx(bad, cfg)

    def test_dl1_dmrs_equalization(self):
        cfg, expected, grid = fixture('pdsch', 1)
        for gain in (1.0, 0.37 + 0.81j):
            with self.subTest(gain=gain):
                result = pdsch_rx_offline(xp.ascontiguousarray(xp.asarray(grid) * xp.complex64(gain)), cfg)
                self.assertTrue(result.tb_crc_ok)
                np.testing.assert_array_equal(to_host(result.tb_bytes), expected)
                self.assertEqual(result.diagnostics['G'], 510)
                self.assertTrue(all(isinstance(value, xp.ndarray) for value in result.stages.values()))
        for change in (dict(nof_layers=2), dict(modulation='16QAM')):
            with self.assertRaises(NotImplementedError):
                pdsch_rx_offline(xp.asarray(grid), dict(cfg, **change))
        with self.assertRaises(ValueError):
            pdsch_rx_offline(xp.zeros(grid.shape, dtype=xp.complex64), cfg)


if __name__ == '__main__':
    unittest.main()
