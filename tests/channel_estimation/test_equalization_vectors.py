"""srsRAN 官方均衡器测试向量校验（全量 126 组定义：72 有效 + 54 不支持跳过）。"""

from pathlib import Path
import tarfile
import numpy as np
import pytest

from srsran_cupy import channel_estimation as ce
from srsran_cupy.common import backend

ARCHIVE_PATH = (
    Path(__file__).resolve().parents[1]
    / "vectors"
    / "channel_estimation"
    / "channel_equalizer_test_data.tar.gz"
)

# 来自 srsRAN channel_equalizer_test_data.h:
# (nof_re, nof_layers, nof_rx_ports, noise_var, scaling, equalizer_type, test_id)
TEST_CASE_DEFINITIONS = [
    (12, 1, 1, 1.2094, 1.0, "MMSE", 0),
    (12, 1, 1, 0.96939, 1.4142, "MMSE", 2),
    (12, 1, 1, 0.73992, 0.5, "MMSE", 4),
    (12, 1, 2, 1.4063, 1.0, "MMSE", 12),
    (12, 1, 2, 0.6194, 1.4142, "MMSE", 14),
    (12, 1, 2, 0.69986, 0.5, "MMSE", 16),
    (12, 1, 4, 0.91063, 1.0, "MMSE", 24),
    (12, 1, 4, 1.1468, 1.4142, "MMSE", 26),
    (12, 1, 4, 1.0201, 0.5, "MMSE", 28),
    (12, 2, 2, 0.92719, 1.0, "MMSE", 36),
    (12, 2, 2, 1.2284, 1.4142, "MMSE", 38),
    (12, 2, 2, 0.93342, 0.5, "MMSE", 40),
    (12, 2, 4, 1.4845, 1.0, "MMSE", 48),
    (12, 2, 4, 1.1457, 1.4142, "MMSE", 50),
    (12, 2, 4, 0.7915, 0.5, "MMSE", 52),
    (12, 3, 4, 0.50361, 1.0, "MMSE", 60),
    (12, 3, 4, 0.95688, 1.4142, "MMSE", 62),
    (12, 3, 4, 0.53055, 0.5, "MMSE", 64),
    (12, 4, 4, 0.62798, 1.0, "MMSE", 72),
    (12, 4, 4, 1.4557, 1.4142, "MMSE", 74),
    (12, 4, 4, 0.50863, 0.5, "MMSE", 76),
    (123, 1, 1, 0.89742, 1.0, "MMSE", 84),
    (123, 1, 1, 1.4562, 1.4142, "MMSE", 86),
    (123, 1, 1, 1.1024, 0.5, "MMSE", 88),
    (123, 1, 2, 1.1651, 1.0, "MMSE", 96),
    (123, 1, 2, 1.4941, 1.4142, "MMSE", 98),
    (123, 1, 2, 0.648, 0.5, "MMSE", 100),
    (123, 1, 4, 1.0909, 1.0, "MMSE", 108),
    (123, 1, 4, 0.77213, 1.4142, "MMSE", 110),
    (123, 1, 4, 1.1579, 0.5, "MMSE", 112),
    (123, 2, 2, 1.0747, 1.0, "MMSE", 120),
    (123, 2, 2, 1.1666, 1.4142, "MMSE", 122),
    (123, 2, 2, 0.51195, 0.5, "MMSE", 124),
    (123, 2, 4, 0.83351, 1.0, "MMSE", 132),
    (123, 2, 4, 0.85772, 1.4142, "MMSE", 134),
    (123, 2, 4, 0.61611, 0.5, "MMSE", 136),
    (123, 3, 4, 0.58345, 1.0, "MMSE", 144),
    (123, 3, 4, 1.2112, 1.4142, "MMSE", 146),
    (123, 3, 4, 1.1894, 0.5, "MMSE", 148),
    (123, 4, 4, 1.3686, 1.0, "MMSE", 156),
    (123, 4, 4, 0.82971, 1.4142, "MMSE", 158),
    (123, 4, 4, 1.3119, 0.5, "MMSE", 160),
    (1000, 1, 1, 0.68266, 1.0, "MMSE", 168),
    (1000, 1, 1, 0.92758, 1.4142, "MMSE", 170),
    (1000, 1, 1, 1.4669, 0.5, "MMSE", 172),
    (1000, 1, 2, 0.62718, 1.0, "MMSE", 180),
    (1000, 1, 2, 0.85815, 1.4142, "MMSE", 182),
    (1000, 1, 2, 0.8199, 0.5, "MMSE", 184),
    (1000, 1, 4, 0.53914, 1.0, "MMSE", 192),
    (1000, 1, 4, 0.96616, 1.4142, "MMSE", 194),
    (1000, 1, 4, 1.018, 0.5, "MMSE", 196),
    (1000, 2, 2, 0.77504, 1.0, "MMSE", 204),
    (1000, 2, 2, 0.70287, 1.4142, "MMSE", 206),
    (1000, 2, 2, 1.2176, 0.5, "MMSE", 208),
    (1000, 2, 4, 0.90941, 1.0, "MMSE", 216),
    (1000, 2, 4, 0.88403, 1.4142, "MMSE", 218),
    (1000, 2, 4, 0.67498, 0.5, "MMSE", 220),
    (1000, 3, 4, 1.1404, 1.0, "MMSE", 228),
    (1000, 3, 4, 0.81633, 1.4142, "MMSE", 230),
    (1000, 3, 4, 1.2295, 0.5, "MMSE", 232),
    (1000, 4, 4, 1.1536, 1.0, "MMSE", 240),
    (1000, 4, 4, 0.96676, 1.4142, "MMSE", 242),
    (1000, 4, 4, 0.84355, 0.5, "MMSE", 244),
    (12, 1, 1, 0.80635, 1.0, "ZF", 6),
    (12, 1, 1, 1.4289, 1.4142, "ZF", 8),
    (12, 1, 1, 0.52867, 0.5, "ZF", 10),
    (12, 1, 2, 0.5634, 1.0, "ZF", 18),
    (12, 1, 2, 1.2814, 1.4142, "ZF", 20),
    (12, 1, 2, 1.0312, 0.5, "ZF", 22),
    (12, 1, 4, 1.0694, 1.0, "ZF", 30),
    (12, 1, 4, 0.50865, 1.4142, "ZF", 32),
    (12, 1, 4, 1.0735, 0.5, "ZF", 34),
    (12, 2, 2, 1.2485, 1.0, "ZF", 42),
    (12, 2, 2, 0.83591, 1.4142, "ZF", 44),
    (12, 2, 2, 0.58399, 0.5, "ZF", 46),
    (12, 2, 4, 1.4308, 1.0, "ZF", 54),
    (12, 2, 4, 1.483, 1.4142, "ZF", 56),
    (12, 2, 4, 0.75372, 0.5, "ZF", 58),
    (12, 3, 4, 0.53057, 1.0, "ZF", 66),
    (12, 3, 4, 0.99839, 1.4142, "ZF", 68),
    (12, 3, 4, 1.36, 0.5, "ZF", 70),
    (12, 4, 4, 0.99653, 1.0, "ZF", 78),
    (12, 4, 4, 1.1268, 1.4142, "ZF", 80),
    (12, 4, 4, 1.2925, 0.5, "ZF", 82),
    (123, 1, 1, 1.0024, 1.0, "ZF", 90),
    (123, 1, 1, 1.1912, 1.4142, "ZF", 92),
    (123, 1, 1, 1.157, 0.5, "ZF", 94),
    (123, 1, 2, 1.263, 1.0, "ZF", 102),
    (123, 1, 2, 1.4397, 1.4142, "ZF", 104),
    (123, 1, 2, 1.3747, 0.5, "ZF", 106),
    (123, 1, 4, 0.76396, 1.0, "ZF", 114),
    (123, 1, 4, 1.1059, 1.4142, "ZF", 116),
    (123, 1, 4, 1.4302, 0.5, "ZF", 118),
    (123, 2, 2, 0.66005, 1.0, "ZF", 126),
    (123, 2, 2, 0.64217, 1.4142, "ZF", 128),
    (123, 2, 2, 1.0807, 0.5, "ZF", 130),
    (123, 2, 4, 1.439, 1.0, "ZF", 138),
    (123, 2, 4, 0.67274, 1.4142, "ZF", 140),
    (123, 2, 4, 1.032, 0.5, "ZF", 142),
    (123, 3, 4, 0.67474, 1.0, "ZF", 150),
    (123, 3, 4, 1.4084, 1.4142, "ZF", 152),
    (123, 3, 4, 1.2403, 0.5, "ZF", 154),
    (123, 4, 4, 1.1753, 1.0, "ZF", 162),
    (123, 4, 4, 0.81579, 1.4142, "ZF", 164),
    (123, 4, 4, 0.56883, 0.5, "ZF", 166),
    (1000, 1, 1, 0.62655, 1.0, "ZF", 174),
    (1000, 1, 1, 1.2798, 1.4142, "ZF", 176),
    (1000, 1, 1, 1.389, 0.5, "ZF", 178),
    (1000, 1, 2, 0.66555, 1.0, "ZF", 186),
    (1000, 1, 2, 1.1021, 1.4142, "ZF", 188),
    (1000, 1, 2, 0.83672, 0.5, "ZF", 190),
    (1000, 1, 4, 1.4265, 1.0, "ZF", 198),
    (1000, 1, 4, 1.0638, 1.4142, "ZF", 200),
    (1000, 1, 4, 0.74973, 0.5, "ZF", 202),
    (1000, 2, 2, 0.55121, 1.0, "ZF", 210),
    (1000, 2, 2, 1.2485, 1.4142, "ZF", 212),
    (1000, 2, 2, 1.1148, 0.5, "ZF", 214),
    (1000, 2, 4, 0.7498, 1.0, "ZF", 222),
    (1000, 2, 4, 0.55899, 1.4142, "ZF", 224),
    (1000, 2, 4, 1.4957, 0.5, "ZF", 226),
    (1000, 3, 4, 0.57511, 1.0, "ZF", 234),
    (1000, 3, 4, 1.4479, 1.4142, "ZF", 236),
    (1000, 3, 4, 0.90776, 0.5, "ZF", 238),
    (1000, 4, 4, 0.79398, 1.0, "ZF", 246),
    (1000, 4, 4, 0.52366, 1.4142, "ZF", 248),
    (1000, 4, 4, 1.0884, 0.5, "ZF", 250),
]


@pytest.fixture(scope="module")
def vector_archive():
    """以只读方式打开官方向量 tar.gz 归档。"""
    with tarfile.open(ARCHIVE_PATH, "r:gz") as tf:
        yield tf


def _read_member(tf: tarfile.TarFile, name: str, dtype) -> np.ndarray:
    member = tf.getmember(name)
    raw = tf.extractfile(member).read()
    return np.frombuffer(raw, dtype=dtype).copy()


def _max_rel_error(actual: np.ndarray, expected: np.ndarray) -> float:
    finite = np.isfinite(actual) & np.isfinite(expected)
    assert np.array_equal(actual[~finite], expected[~finite])
    a_f = actual[finite]
    e_f = expected[finite]
    denom = np.where(np.abs(a_f) > 0, np.abs(a_f), 1.0)
    return float(np.max(np.abs(a_f - e_f) / denom)) if len(a_f) else 0.0


SUPPORTED_CASES = [
    c for c in TEST_CASE_DEFINITIONS if ce.is_supported(c[5], c[2], c[1])
]
UNSUPPORTED_CASES = [
    c for c in TEST_CASE_DEFINITIONS if not ce.is_supported(c[5], c[2], c[1])
]


@pytest.mark.vectors
@pytest.mark.parametrize("case_def", SUPPORTED_CASES)
def test_official_equalizer_vectors(case_def, vector_archive):
    """逐例核对均衡符号与输出等效噪声方差（严格 srsRAN 容差 1/16 与 1/64）。"""
    nof_re, nof_layers, nof_rx_ports, noise_var, scaling, eq_type, test_id = case_def

    xp = backend.xp
    rx_np = _read_member(vector_archive, f"channel_equalizer_test_input_rx_symbols{test_id}.dat", np.complex64).reshape(nof_rx_ports, nof_re)
    ch_np = _read_member(vector_archive, f"channel_equalizer_test_input_ch_estimates{test_id}.dat", np.complex64).reshape(nof_layers, nof_rx_ports, nof_re).transpose(1, 0, 2)
    exp_sym = _read_member(vector_archive, f"channel_equalizer_test_output_eq_symbols{test_id}.dat", np.complex64)
    exp_nv = _read_member(vector_archive, f"channel_equalizer_test_output_eq_noise_vars{test_id}.dat", np.float32)

    eq_sym, eq_nv = ce.equalize(
        xp.asarray(rx_np),
        xp.asarray(ch_np),
        noise_var,
        algorithm=eq_type,
        tx_scaling=scaling,
    )
    act_sym = backend.to_host(eq_sym).T.flatten()
    act_nv = backend.to_host(eq_nv).T.flatten()

    assert _max_rel_error(act_sym, exp_sym) <= 1.0 / 16.0
    assert _max_rel_error(act_nv, exp_nv) <= 1.0 / 64.0


@pytest.mark.vectors
@pytest.mark.parametrize("case_def", UNSUPPORTED_CASES)
def test_unsupported_equalizer_configs(case_def):
    """核对 srsRAN 不支持的拓扑/算法组合（2-4 层 MMSE、3-4 层 ZF）被明确拒绝。"""
    nof_re, nof_layers, nof_rx_ports, noise_var, scaling, eq_type, _ = case_def
    assert not ce.is_supported(eq_type, nof_rx_ports, nof_layers)

    xp = backend.xp
    rx = xp.zeros((nof_rx_ports, nof_re), dtype=xp.complex64)
    ch = xp.zeros((nof_rx_ports, nof_layers, nof_re), dtype=xp.complex64)
    with pytest.raises(RuntimeError):
        ce.equalize(rx, ch, noise_var, algorithm=eq_type, tx_scaling=scaling)
