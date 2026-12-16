# -*- coding: utf-8 -*-
"""
Codebooks & PUSCH TPMI Selection Verification Tests (NumPy / CuPy).

Verifies:
1. All 10 functions in `precoding_codebooks.cpp` (TS 38.214 Type-I SP & identity/port maps)
   against independent 3GPP mathematical formulas, power normalization, and layer orthogonality.
2. All 288 official test cases (576 rank checks) in `srsRAN release_25_10`
   `pusch_tpmi_select_test_data.h` via `get_tpmi_select_info`.
"""

import math
import re
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest

from srsran_cupy.common.backend import to_host, xp
from srsran_cupy.precoding import (
    PrecodingWeightMatrix,
    get_pusch_codebook,
    get_selected_codebook,
    get_tpmi_select_info,
    make_four_layer_four_ports_type1_sp,
    make_identity,
    make_one_layer_all_ports,
    make_one_layer_four_ports_type1_sp_mode1,
    make_one_layer_one_port,
    make_one_layer_two_ports,
    make_single_port,
    make_three_layer_four_ports_type1_sp,
    make_two_layer_four_ports_type1_sp_mode1,
    make_two_layer_two_ports,
)

HEADER_PATH = (
    Path(__file__).resolve().parent.parent
    / "vectors"
    / "precoding"
    / "srsran_25_10_headers"
    / "pusch_tpmi_select_test_data.h"
)


def parse_pusch_tpmi_header(path: Path) -> List[Dict[str, Any]]:
    content = path.read_text(encoding="utf-8")
    case_pat = re.compile(
        r"\{srs_channel_matrix\(\{(.*?)\},\s*(\d+),\s*(\d+)\),\s*"
        r"tx_scheme_codebook_subset::(\w+),\s*([-\d\.eE]+),\s*\{(.*?)\}\s*\},",
        re.DOTALL,
    )
    cf_pat = re.compile(r"cf_t\(\s*([-\d\.eE]+)\s*,\s*([-\d\.eE]+)\s*\)")
    res_pat = re.compile(r"\{\s*(\d+)\s*,\s*([-\d\.eE]+)\s*\}")

    cases = []
    for idx, (coeffs_str, n_rx_s, n_tx_s, subset_str, noise_s, res_str) in enumerate(case_pat.findall(content)):
        n_rx = int(n_rx_s)
        n_tx = int(n_tx_s)
        coeffs = [complex(float(r), float(im)) for r, im in cf_pat.findall(coeffs_str)]
        assert len(coeffs) == n_rx * n_tx, "Case {} coefficient count mismatch".format(idx)
        h = np.array(coeffs, dtype=np.complex64).reshape((n_rx, n_tx), order="F")
        expected = [
            {"rank": r_idx + 1, "tpmi": int(t), "sinr": float(s)}
            for r_idx, (t, s) in enumerate(res_pat.findall(res_str))
        ]
        cases.append(
            {
                "case_id": idx,
                "H": h,
                "n_rx": n_rx,
                "n_tx": n_tx,
                "subset": subset_str,
                "noise_variance": float(noise_s),
                "expected": expected,
            }
        )
    return cases


def _ref_dft_4port_beam(beam_idx: int, pol_phi: complex, scale: float) -> np.ndarray:
    """Independent 3GPP TS 38.214 v_l,m / phi_n reference (O1=4, N1=2, positive phase)."""
    u = np.exp(1j * 2.0 * np.pi * beam_idx / 8.0 * np.arange(2, dtype=np.float64))
    vec = np.concatenate([u, pol_phi * u]) * scale
    return vec.astype(np.complex64)


def test_basic_and_two_port_codebooks() -> None:
    w1 = make_single_port()
    assert w1.get_nof_layers() == 1 and w1.get_nof_ports() == 1
    assert np.isclose(w1.get_coefficient(0, 0), 1.0 + 0.0j, atol=1e-6)

    for p in range(4):
        wp = make_one_layer_one_port(4, p)
        arr = np.asarray(to_host(wp.data))
        expected = np.zeros((1, 4), dtype=np.complex64)
        expected[0, p] = 1.0
        assert np.allclose(arr, expected, atol=1e-6)

    wa = make_one_layer_all_ports(4)
    assert math.isclose(wa.total_power(), 1.0, rel_tol=1e-5)

    for n in range(1, 5):
        wi = make_identity(n)
        assert wi.get_nof_layers() == n and wi.get_nof_ports() == n
        assert math.isclose(wi.total_power(), 1.0, rel_tol=1e-5)
        for p in wi.layer_powers():
            assert math.isclose(p, 1.0 / float(n), rel_tol=1e-5)

    expected_1l2p = [
        [1 / math.sqrt(2), 1 / math.sqrt(2)],
        [1 / math.sqrt(2), 1j / math.sqrt(2)],
        [1 / math.sqrt(2), -1 / math.sqrt(2)],
        [1 / math.sqrt(2), -1j / math.sqrt(2)],
    ]
    for idx, exp in enumerate(expected_1l2p):
        w = make_one_layer_two_ports(idx)
        assert np.allclose(to_host(w.data), np.asarray([exp], dtype=np.complex64), atol=1e-6)
        assert math.isclose(w.total_power(), 1.0, rel_tol=1e-5)

    w20 = make_two_layer_two_ports(0)
    w21 = make_two_layer_two_ports(1)
    assert np.allclose(to_host(w20.data), np.array([[0.5, 0.5], [0.5, -0.5]], dtype=np.complex64), atol=1e-6)
    assert np.allclose(to_host(w21.data), np.array([[0.5, 0.5], [0.5j, -0.5j]], dtype=np.complex64), atol=1e-6)
    assert math.isclose(w20.total_power(), 1.0, rel_tol=1e-5)
    assert math.isclose(w21.total_power(), 1.0, rel_tol=1e-5)
    w21_np = np.asarray(to_host(w21.data))
    gram21 = w21_np @ np.conj(w21_np.T)
    assert np.allclose(gram21, 0.5 * np.eye(2), atol=1e-6)


def test_four_port_type1_single_panel_all_combinations() -> None:
    for i1_1 in range(8):
        for i2 in range(4):
            w = make_one_layer_four_ports_type1_sp_mode1(i1_1, i2)
            phi = 1j ** i2
            ref = _ref_dft_4port_beam(i1_1, phi, 0.5)[None, :]
            assert np.allclose(to_host(w.data), ref, atol=1e-6)
            assert math.isclose(w.total_power(), 1.0, rel_tol=1e-5)

    for i1_1 in range(8):
        for i1_3 in range(2):
            for i2 in range(2):
                w = make_two_layer_four_ports_type1_sp_mode1(i1_1, i1_3, i2)
                phi = 1j ** i2
                k1 = 0 if i1_3 == 0 else 4
                s = 0.5 / math.sqrt(2.0)
                ref = np.stack([
                    _ref_dft_4port_beam(i1_1, phi, s),
                    _ref_dft_4port_beam(i1_1 + k1, -phi, s),
                ], axis=0)
                arr = np.asarray(to_host(w.data))
                assert np.allclose(arr, ref, atol=1e-6)
                assert math.isclose(w.total_power(), 1.0, rel_tol=1e-5)
                gram = arr @ np.conj(arr.T)
                assert np.allclose(gram, 0.5 * np.eye(2), atol=1e-6)

    for i1_1 in range(8):
        for i2 in range(2):
            w = make_three_layer_four_ports_type1_sp(i1_1, i2)
            phi = 1j ** i2
            s = 1.0 / math.sqrt(12.0)
            ref = np.stack([
                _ref_dft_4port_beam(i1_1, phi, s),
                _ref_dft_4port_beam(i1_1 + 4, phi, s),
                _ref_dft_4port_beam(i1_1, -phi, s),
            ], axis=0)
            arr = np.asarray(to_host(w.data))
            assert np.allclose(arr, ref, atol=1e-6)
            assert math.isclose(w.total_power(), 1.0, rel_tol=1e-5)
            gram = arr @ np.conj(arr.T)
            assert np.allclose(gram, (1.0 / 3.0) * np.eye(3), atol=1e-6)

    for i1_1 in range(8):
        for i2 in range(2):
            w = make_four_layer_four_ports_type1_sp(i1_1, i2)
            phi = 1j ** i2
            s = 0.25
            ref = np.stack([
                _ref_dft_4port_beam(i1_1, phi, s),
                _ref_dft_4port_beam(i1_1 + 4, phi, s),
                _ref_dft_4port_beam(i1_1, -phi, s),
                _ref_dft_4port_beam(i1_1 + 4, -phi, s),
            ], axis=0)
            arr = np.asarray(to_host(w.data))
            assert np.allclose(arr, ref, atol=1e-6)
            assert math.isclose(w.total_power(), 1.0, rel_tol=1e-5)
            gram = arr @ np.conj(arr.T)
            assert np.allclose(gram, 0.25 * np.eye(4), atol=1e-6)


def test_cpp_flat_list_orientation_and_selected_codebook_api() -> None:
    w_pusch = get_selected_codebook(3, 4, codebook_family="pusch", i_codebook=0)
    expected = np.array(
        [
            [0.5, 0.0, 0.0, 0.0],
            [0.0, 0.5, 0.0, 0.0],
            [0.0, 0.0, 0.5, 0.0],
        ],
        dtype=np.complex64,
    )
    assert np.allclose(to_host(w_pusch.data), expected, atol=1e-6)
    for (nl, np_) in ((1, 2), (1, 4), (2, 2), (2, 4), (3, 4), (4, 4)):
        for mat in get_pusch_codebook(nl, np_):
            p = mat.total_power()
            assert 0.24 < p <= 1.0 + 1e-5
    assert math.isclose(get_pusch_codebook(1, 2)[0].total_power(), 0.5, rel_tol=1e-5)
    assert math.isclose(get_pusch_codebook(1, 2)[2].total_power(), 1.0, rel_tol=1e-5)
    assert math.isclose(get_pusch_codebook(1, 4)[0].total_power(), 0.25, rel_tol=1e-5)
    assert math.isclose(get_pusch_codebook(1, 4)[12].total_power(), 1.0, rel_tol=1e-5)

    with pytest.raises(ValueError):
        make_one_layer_two_ports(4)
    with pytest.raises(ValueError):
        make_two_layer_two_ports(2)
    with pytest.raises(ValueError):
        PrecodingWeightMatrix.from_cpp_flat_list([1.0], 2, 2)


@pytest.mark.vectors
def test_pusch_tpmi_select_all_288_official_vectors() -> None:
    assert HEADER_PATH.exists(), "Missing official header: {}".format(HEADER_PATH)
    cases = parse_pusch_tpmi_header(HEADER_PATH)
    assert len(cases) == 288, "Expected 288 cases in pusch_tpmi_select_test_data.h, got {}".format(len(cases))

    max_sinr_diff = 0.0
    total_rank_checks = 0
    for case in cases:
        max_rank = len(case["expected"])
        h_dev = xp.asarray(case["H"], dtype=xp.complex64)
        res = get_tpmi_select_info(
            h_dev,
            noise_variance=case["noise_variance"],
            max_rank=max_rank,
            codebook_subset=case["subset"],
        )
        assert res.get_max_nof_layers() == max_rank
        for exp in case["expected"]:
            total_rank_checks += 1
            got = res.get_tpmi_select(exp["rank"])
            assert got.tpmi == exp["tpmi"], (
                "Case {} rank {} TPMI mismatch: got {}, expected {} (subset={}, shape={})".format(
                    case["case_id"], exp["rank"], got.tpmi, exp["tpmi"], case["subset"], case["H"].shape
                )
            )
            diff = abs(got.avg_sinr_dB - exp["sinr"])
            if diff > max_sinr_diff:
                max_sinr_diff = diff
            assert diff <= 1.0, (
                "Case {} rank {} SINR diff {:.4f} dB > 1.0 dB (got {:.4f}, exp {:.4f})".format(
                    case["case_id"], exp["rank"], diff, got.avg_sinr_dB, exp["sinr"]
                )
            )
    assert total_rank_checks == 576
    print(
        "PUSCH TPMI official verification: {}/{} cases, {} rank checks passed, max_sinr_diff={:.6f} dB".format(
            len(cases), len(cases), total_rank_checks, max_sinr_diff
        )
    )
