# -*- coding: utf-8 -*-
"""
Transform Precoder Verification Tests (srsRAN release_25_10, NumPy / CuPy).

Verifies:
1. All 53 official test cases in `transform_precoder_test_data.h` (M_rb = 1..270)
   using the 212 binary `.dat` files in `tests/vectors/precoding/transform_precoder_test_data/`:
   - Data IDFT error < 1e-6
   - Noise variance mean broadcast error < 1e-5
2. Forward DFT + inverse IDFT roundtrip and Parseval energy conservation.
3. Valid PRB table, upper/lower bounds, and abnormal noise preservation.
"""

import re
from pathlib import Path
from typing import Dict, List

import numpy as np
import pytest

from srsran_cupy.common.backend import to_host, xp
from srsran_cupy.precoding import (
    TransformPrecoder,
    create_dft_transform_precoder,
    get_nof_prbs_lower_bound,
    get_nof_prbs_upper_bound,
    is_nof_prbs_valid,
)

DATA_ROOT = Path(__file__).resolve().parent.parent / "vectors" / "precoding"
TP_HDR = DATA_ROOT / "srsran_25_10_headers" / "transform_precoder_test_data.h"
TP_DAT_DIR = DATA_ROOT / "transform_precoder_test_data"


def parse_transform_precoder_header(path: Path) -> List[Dict[str, object]]:
    content = path.read_text(encoding="utf-8")
    pat = re.compile(
        r"\{(\d+),\s*\{"
        r'"test_data/([^"]+)"\},\s*\{"test_data/([^"]+)"\},\s*'
        r'\{"test_data/([^"]+)"\},\s*\{"test_data/([^"]+)"\}\},'
    )
    cases = []
    for idx, (m_rb_s, in_d, in_n, out_d, out_n) in enumerate(pat.findall(content)):
        cases.append(
            {
                "case_id": idx,
                "M_rb": int(m_rb_s),
                "input_data": in_d,
                "input_noise": in_n,
                "output_data": out_d,
                "output_noise": out_n,
            }
        )
    return cases


@pytest.mark.vectors
def test_official_53_transform_precoder_vectors() -> None:
    assert TP_HDR.exists(), "Missing official header: {}".format(TP_HDR)
    cases = parse_transform_precoder_header(TP_HDR)
    assert len(cases) == 53, "Expected 53 cases in transform_precoder_test_data.h, got {}".format(len(cases))

    tp = create_dft_transform_precoder(max_nof_prb=275)
    max_data_err = 0.0
    max_noise_err = 0.0

    for case in cases:
        m_rb = int(case["M_rb"])
        m_sc = m_rb * 12

        in_data = np.fromfile(str(TP_DAT_DIR / str(case["input_data"])), dtype=np.complex64)
        exp_data = np.fromfile(str(TP_DAT_DIR / str(case["output_data"])), dtype=np.complex64)
        in_noise = np.fromfile(str(TP_DAT_DIR / str(case["input_noise"])), dtype=np.float32)
        exp_noise = np.fromfile(str(TP_DAT_DIR / str(case["output_noise"])), dtype=np.float32)

        assert in_data.size == exp_data.size == in_noise.size == exp_noise.size
        assert in_data.size % m_sc == 0

        in_data_2d = xp.asarray(in_data.reshape(-1, m_sc))
        in_noise_2d = xp.asarray(in_noise.reshape(-1, m_sc))

        out_data_dev = tp.deprecode_ofdm_symbol(in_data_2d)
        out_noise_dev = tp.deprecode_ofdm_symbol_noise(in_noise_2d)
        assert isinstance(out_data_dev, xp.ndarray)
        assert isinstance(out_noise_dev, xp.ndarray)

        data_err = float(np.max(np.abs(np.asarray(to_host(out_data_dev)).reshape(-1) - exp_data)))
        noise_err = float(np.max(np.abs(np.asarray(to_host(out_noise_dev)).reshape(-1) - exp_noise)))
        max_data_err = max(max_data_err, data_err)
        max_noise_err = max(max_noise_err, noise_err)

        assert data_err < 1e-6, "Case {} (M_rb={}) data max err {} >= 1e-6".format(case["case_id"], m_rb, data_err)
        assert noise_err < 1e-5, "Case {} (M_rb={}) noise max err {} >= 1e-5".format(case["case_id"], m_rb, noise_err)

    print(
        "Transform precoder official verification: {}/{} cases passed, max_data_err={:.3e}, max_noise_err={:.3e}".format(
            len(cases), len(cases), max_data_err, max_noise_err
        )
    )


def test_transform_precode_deprecode_roundtrip_and_energy() -> None:
    tp = TransformPrecoder(max_nof_prb=275)
    rng = np.random.default_rng(123)
    for m_rb in (1, 5, 12, 25, 100, 270):
        m_sc = m_rb * 12
        x = (rng.standard_normal((14, m_sc)) + 1j * rng.standard_normal((14, m_sc))).astype(np.complex64)
        x_dev = xp.asarray(x)

        y_dev = tp.precode_ofdm_symbol(x_dev)
        x_rec_dev = tp.deprecode_ofdm_symbol(y_dev)

        in_energy = float(np.asarray(to_host(xp.sum(xp.abs(x_dev) ** 2))).item())
        freq_energy = float(np.asarray(to_host(xp.sum(xp.abs(y_dev) ** 2))).item())
        assert np.isclose(in_energy, freq_energy, rtol=1e-4)
        assert np.allclose(to_host(x_rec_dev), x, atol=1e-5, rtol=1e-5)


def test_valid_prbs_and_noise_outlier_preservation() -> None:
    assert is_nof_prbs_valid(1) is True
    assert is_nof_prbs_valid(60) is True
    assert is_nof_prbs_valid(270) is True
    for bad in (0, 7, 11, 13, 14, 17, 271, 275, 276):
        assert is_nof_prbs_valid(bad) is False

    assert get_nof_prbs_upper_bound(7) == 8
    assert get_nof_prbs_lower_bound(7) == 6
    assert get_nof_prbs_upper_bound(271) is None

    tp = TransformPrecoder(max_nof_prb=275)
    with pytest.raises(ValueError):
        tp.precode_ofdm_symbol(xp.ones(7 * 12, dtype=xp.complex64))

    noise = np.full((1, 12), 2.0, dtype=np.float32)
    noise[0, 0] = 4.0
    noise[0, 1] = 0.0
    noise[0, 2] = -1.5
    noise[0, 3] = np.inf
    noise[0, 4] = np.nan
    out_n = np.asarray(to_host(tp.deprecode_ofdm_symbol_noise(xp.asarray(noise))))
    assert np.isclose(out_n[0, 0], 2.25, atol=1e-6)
    assert np.allclose(out_n[0, 5:], 2.25, atol=1e-6)
    assert out_n[0, 1] == 0.0
    assert out_n[0, 2] == -1.5
    assert np.isinf(out_n[0, 3])
    assert np.isnan(out_n[0, 4])
