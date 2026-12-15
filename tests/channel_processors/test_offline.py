"""9 号资源坐标与 OFDM 边界。支持主线 CI 的独立脚本入口和 pytest。"""
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from srsran_cupy.common.backend import xp, to_host
from srsran_cupy.channel_processors import OfflineSlot, plan_resources


def allocation():
    return dict(direction="pdsch", cp="normal", dmrs_type=1, modulation="QPSK",
                nof_layers=1, cdm_groups_without_data=2, grid_n_rb=26,
                bwp_start_rb=1, bwp_size_rb=25, rb_start=23, rb_count=2,
                start_symbol=2, nof_symbols=12, dmrs_symbols=[2])


class TestResources(unittest.TestCase):
    def test_absolute_reserved_positions(self):
        patterns = [
            dict(rb_begin=1, rb_end=26, rb_stride=1, re_offsets=[0, 4, 8], symbols=[3]),
            dict(rb_begin=1, rb_end=26, rb_stride=2, re_offsets=[2], symbols=[4]),
            dict(rb_begin=2, rb_end=26, rb_stride=2, re_offsets=[3, 4], symbols=[12]),
        ]
        plan = plan_resources(dict(allocation(), reserved=patterns))
        holes = {(3, k) for k in (288, 292, 296, 300, 304, 308)}
        holes.update([(4, 302), (12, 291), (12, 292)])
        expected = [(s, k) for s in range(3, 14) for k in range(288, 312)
                    if (s, k) not in holes]
        self.assertEqual(list(zip(to_host(plan.data_l), to_host(plan.data_k))), expected)
        self.assertEqual(plan.total_bits, 510)
        self.assertEqual(plan.data_k.dtype, xp.int32)
        np.testing.assert_array_equal(to_host(plan.dmrs_k[0]), np.arange(288, 312, 2))

    def test_four_ports(self):
        plan = plan_resources(dict(allocation(), nof_layers=4, modulation="64QAM"))
        self.assertEqual(plan.total_bits, 264 * 6 * 4)
        for port, offset in enumerate([0, 0, 1, 1]):
            np.testing.assert_array_equal(to_host(plan.dmrs_k[port]), np.arange(288 + offset, 312, 2))

    def test_single_cdm_group(self):
        plan = plan_resources(dict(allocation(), cdm_groups_without_data=1))
        np.testing.assert_array_equal(to_host(plan.data_k[:12]), np.arange(289, 312, 2))
        self.assertEqual(plan.total_bits, (264 + 12) * 2)

    def test_ul_dc_stays_in_data(self):
        cfg = dict(allocation(), direction="pusch", grid_n_rb=270, bwp_start_rb=0,
                   bwp_size_rb=270, rb_start=246, rb_count=12, start_symbol=0,
                   nof_symbols=14, dc_position=3068, rx_ports=[0, 1])
        plan = plan_resources(cfg)
        self.assertEqual(plan.total_bits, 3744)
        self.assertEqual(int(xp.count_nonzero(plan.data_k == 3068)), 13)
        self.assertEqual(plan.dmrs_k.shape, (1, 72))

    def test_reject_bad_geometry(self):
        for change in (dict(rb_start=24), dict(dmrs_symbols=[1]), dict(dmrs_symbols=[2, 2]),
                       dict(nof_layers=4, cdm_groups_without_data=1), dict(nof_symbols=1),
                       dict(direction="pusch", nof_layers=2)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                plan_resources(dict(allocation(), **change))


class TestOffline(unittest.TestCase):
    def test_port_order_and_export(self):
        grid = xp.zeros((2, 14, 144), dtype=xp.complex64)
        grid[0, 0, 0] = 1j
        grid[1, 13, -1] = -1
        link = OfflineSlot(1, 12, 256)
        result = link.roundtrip(grid, 1)
        self.assertEqual(result.samples.shape[0], 2)
        self.assertIsInstance(result.rx_grid, xp.ndarray)
        np.testing.assert_allclose(to_host(result.rx_grid), to_host(grid), atol=1e-5, rtol=1e-5)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "slot.npz"
            result.save(path)
            with np.load(path, allow_pickle=False) as saved:
                for name in ("tx_grid", "samples", "rx_grid"):
                    np.testing.assert_array_equal(saved[name], to_host(getattr(result, name)))
            with self.assertRaises(FileExistsError):
                result.save(path)

    def test_reject_missing_port_or_real_input(self):
        link = OfflineSlot(0, 12, 256)
        with self.assertRaises(ValueError):
            link.roundtrip(xp.zeros((14, 144), xp.complex64))
        with self.assertRaises(TypeError):
            link.roundtrip(xp.zeros((1, 14, 144), xp.float32))


if __name__ == "__main__":
    unittest.main()
