# -*- coding: utf-8 -*-
"""
2x2 Offline Joint Verification Tests (Group 8 Precoding/LayerMap <-> Group 5 ZF Equalization).

Runs identically on both NumPy and CuPy backends via `srsran_cupy.common.backend`.
"""

import re
from pathlib import Path
from typing import Dict, List

import numpy as np
import pytest

from srsran_cupy.common.backend import to_host, xp
from srsran_cupy.precoding import (
    equalize_zf_1xn,
    equalize_zf_2xn,
    get_pusch_precoder,
    make_identity,
    make_two_layer_two_ports,
    run_2x2_joint_chain,
)

DATA_ROOT = Path(__file__).resolve().parent.parent / "vectors" / "precoding"
EQ_HDR = DATA_ROOT / "srsran_25_10_headers" / "channel_equalizer_test_data.h"
EQ_DAT_DIR = DATA_ROOT / "channel_equalizer_test_data"


def parse_equalizer_header(path: Path) -> List[Dict[str, object]]:
    content = path.read_text(encoding="utf-8")
    pat = re.compile(
        r"\{\{(\d+),\s*(\d+),\s*(\d+),\s*([-\d\.eE]+),\s*([-\d\.eE]+),\s*\"(\w+)\"\},\s*"
        r'\{"test_data/([^"]+)"\},\s*\{"test_data/([^"]+)"\},\s*'
        r'\{"test_data/([^"]+)"\},\s*\{"test_data/([^"]+)"\}\},'
    )
    cases = []
    for idx, m in enumerate(pat.findall(content)):
        cases.append(
            {
                "case_id": idx,
                "nof_re": int(m[0]),
                "nof_layers": int(m[1]),
                "nof_rx_ports": int(m[2]),
                "noise_var": float(m[3]),
                "scaling": float(m[4]),
                "eq_type": m[5],
                "eq_sym_file": m[6],
                "eq_nvar_file": m[7],
                "rx_sym_file": m[8],
                "ch_est_file": m[9],
            }
        )
    return cases


def _make_2x2_precoder(precoder_name: str):
    if precoder_name == "identity_2x2":
        return make_identity(2)
    if precoder_name == "ts38214_2l2p_0":
        return make_two_layer_two_ports(0)
    if precoder_name == "ts38214_2l2p_1":
        return make_two_layer_two_ports(1)
    if precoder_name == "pusch_2l2p_tpmi0":
        return get_pusch_precoder(2, 2, 0)
    if precoder_name == "pusch_2l2p_tpmi1":
        return get_pusch_precoder(2, 2, 1)
    if precoder_name == "pusch_2l2p_tpmi2":
        return get_pusch_precoder(2, 2, 2)
    raise ValueError("Unknown precoder_name: {}".format(precoder_name))


@pytest.mark.vectors
def test_group5_zf_equalizer_official_1xn_and_2xn_vectors() -> None:
    """Validate the Group 5 ZF 1xN & 2xN reference equalizer against srsRAN official vectors."""
    assert EQ_HDR.exists(), "Missing official header: {}".format(EQ_HDR)
    cases = parse_equalizer_header(EQ_HDR)
    assert len(cases) == 126

    zf_supported = [c for c in cases if c["eq_type"] == "ZF" and int(c["nof_layers"]) in (1, 2)]
    assert len(zf_supported) > 0

    for case in zf_supported:
        n_re = int(case["nof_re"])
        n_layers = int(case["nof_layers"])
        n_rx = int(case["nof_rx_ports"])
        nvar = float(case["noise_var"])
        scaling = float(case["scaling"])

        rx_raw = np.fromfile(str(EQ_DAT_DIR / str(case["rx_sym_file"]).split("/")[-1]), dtype=np.complex64)
        ch_raw = np.fromfile(str(EQ_DAT_DIR / str(case["ch_est_file"]).split("/")[-1]), dtype=np.complex64)
        exp_sym = np.fromfile(str(EQ_DAT_DIR / str(case["eq_sym_file"]).split("/")[-1]), dtype=np.complex64)
        exp_nv = np.fromfile(str(EQ_DAT_DIR / str(case["eq_nvar_file"]).split("/")[-1]), dtype=np.float32)

        rx_dev = xp.asarray(rx_raw.reshape(n_rx, n_re))
        ch_f = ch_raw.reshape((n_re, n_rx, n_layers), order="F")
        ch_dev = xp.asarray(np.ascontiguousarray(np.transpose(ch_f, (1, 0, 2))))

        if n_layers == 1:
            act_sym_dev, act_nv_dev = equalize_zf_1xn(
                rx_dev, ch_dev, [nvar] * n_rx, tx_scaling=scaling, quantize_inputs_cbf16=True
            )
            sym_tol = 1.0 / 16.0
            nv_tol = 1.0 / 64.0
        else:
            act_sym_dev, act_nv_dev = equalize_zf_2xn(
                rx_dev, ch_dev, nvar, tx_scaling=scaling, quantize_inputs_cbf16=True
            )
            sym_tol = 0.60
            nv_tol = 0.35

        act_sym = np.asarray(to_host(act_sym_dev))
        act_nv = np.asarray(to_host(act_nv_dev))

        sym_rel = np.abs(act_sym - exp_sym) / np.maximum(np.abs(exp_sym), 1e-8)
        nv_rel = np.abs(act_nv - exp_nv) / np.maximum(np.abs(exp_nv), 1e-8)
        assert float(np.median(sym_rel)) < 1.0 / 16.0
        assert float(np.max(sym_rel)) <= sym_tol, "Case {} sym_rel max {}".format(case["case_id"], np.max(sym_rel))
        assert float(np.max(nv_rel)) <= nv_tol, "Case {} nv_rel max {}".format(case["case_id"], np.max(nv_rel))


@pytest.mark.integration
@pytest.mark.parametrize(
    "precoder_name",
    [
        "identity_2x2",
        "ts38214_2l2p_0",
        "ts38214_2l2p_1",
        "pusch_2l2p_tpmi0",
        "pusch_2l2p_tpmi1",
        "pusch_2l2p_tpmi2",
    ],
)
@pytest.mark.parametrize("num_codewords", [1, 2])
def test_joint_2x2_offline_verification_asymmetric_channels(
    precoder_name: str,
    num_codewords: int,
) -> None:
    """End-to-end Group 8 -> 2x2 asymmetric channel -> Group 5 ZF 2x2 -> Group 8 demap check."""
    precoding_mat = _make_2x2_precoder(precoder_name)
    rng = np.random.default_rng(2026)
    nof_re = 240  # 20 RBs

    qpsk_table = np.array([1 + 1j, 1 - 1j, -1 + 1j, -1 - 1j], dtype=np.complex64) / np.sqrt(2.0)
    if num_codewords == 1:
        cws = [xp.asarray(rng.choice(qpsk_table, size=2 * nof_re))]
    else:
        cws = [
            xp.asarray(rng.choice(qpsk_table, size=nof_re)),
            xp.asarray(rng.choice(qpsk_table, size=nof_re)),
        ]

    h_asym = xp.asarray(
        [
            [0.85 + 0.25j, -0.40 + 0.55j],
            [0.30 - 0.50j, 0.90 + 0.15j],
        ],
        dtype=xp.complex64,
    )

    res = run_2x2_joint_chain(
        codewords=cws,
        precoding=precoding_mat,
        channel_2x2=h_asym,
        noise_variance=0.0,
        quantize_cbf16=True,
    )
    assert res["max_mse"] < 1e-3, "{} ({} CW) noiseless cbf16 MSE too high: {}".format(
        precoder_name, num_codewords, res["max_mse"]
    )

    for orig, rec in zip(cws, res["recovered_codewords"]):
        orig_np = np.asarray(to_host(orig))
        rec_np = np.asarray(to_host(rec))
        assert np.array_equal(np.sign(orig_np.real), np.sign(rec_np.real))
        assert np.array_equal(np.sign(orig_np.imag), np.sign(rec_np.imag))

    h_re = (
        (rng.standard_normal((2, 2, nof_re)) + 1j * rng.standard_normal((2, 2, nof_re))) / np.sqrt(2.0)
    ).astype(np.complex64)
    for k in range(nof_re):
        while np.linalg.cond(h_re[:, :, k]) > 8.0:
            h_re[:, :, k] = (
                (rng.standard_normal((2, 2)) + 1j * rng.standard_normal((2, 2))) / np.sqrt(2.0)
            ).astype(np.complex64)

    res_awgn = run_2x2_joint_chain(
        codewords=cws,
        precoding=precoding_mat,
        channel_2x2=xp.asarray(h_re),
        noise_variance=1e-3,
        seed=88,
        quantize_cbf16=True,
    )
    assert res_awgn["max_mse"] < 0.05, "{} ({} CW) 30dB AWGN MSE {}".format(
        precoder_name, num_codewords, res_awgn["max_mse"]
    )
