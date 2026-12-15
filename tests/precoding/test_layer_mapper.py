# -*- coding: utf-8 -*-
"""
Layer Mapper & Demapper Verification Tests (NumPy / CuPy).

Verifies:
1. All 3GPP TS 38.211 Table 7.3.1.3-1 configurations (1/2 codewords -> 1..4 layers),
   explicitly checking 3-layer 2-codeword mapping (CW0 -> L0, CW1 -> L1+L2).
2. Both `layer_first` `(nof_layers, nof_re)` and `interleaved` `[L0_RE0, L1_RE0, ...]` layouts.
3. Official srsRAN `pusch_demodulator_test_data.h` + 70 `.dat` vector consistency.
"""

import re
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pytest

from srsran_cupy.common.backend import to_host, xp
from srsran_cupy.precoding import LayerMapper

DATA_ROOT = Path(__file__).resolve().parent.parent / "vectors" / "precoding"
PUSCH_HDR = DATA_ROOT / "srsran_25_10_headers" / "pusch_demodulator_test_data.h"
PUSCH_DAT_DIR = DATA_ROOT / "pusch_demodulator_test_data"


def parse_pusch_demod_header(path: Path) -> List[Dict[str, object]]:
    content = path.read_text(encoding="utf-8")
    pat = re.compile(
        r"\{\{([\d\.eE+-]+),\s*([\d\.eE+-]+),\s*\{(\d+),\s*\{(\{[^}]+\}|1)\},\s*"
        r"modulation_scheme::(\w+),\s*(\d+),\s*(\d+),\s*\{([^}]+)\},\s*dmrs_type::(\w+),\s*"
        r"(\d+),\s*(\d+),\s*(\d+),\s*(true|false),\s*\{([^}]+)\}\}\},\s*"
        r'\{"test_data/([^"]+)"\},\s*\{"test_data/([^"]+)",\s*\{(\d+),\s*(\d+),\s*(\d+),\s*(\d+)\}\},\s*'
        r'\{"test_data/([^"]+)"\},\s*\{"test_data/([^"]+)"\}\},'
    )
    entries = []
    for idx, m in enumerate(pat.findall(content)):
        entries.append(
            {
                "case_id": idx,
                "noise_var": float(m[0]),
                "sinr_dB": float(m[1]),
                "modulation": m[4],
                "nof_symbols": int(m[6]),
                "dmrs_pos": [int(x.strip()) for x in m[7].split(",")],
                "nof_tx_layers": int(m[11]),
                "enable_transform_precoding": m[12] == "true",
                "rx_ports": [int(x.strip()) for x in m[13].split(",")],
                "symbols_file": m[14],
                "estimates_file": m[15],
                "est_shape": (int(m[16]), int(m[17]), int(m[18]), int(m[19])),
                "scrambling_file": m[20],
                "output_file": m[21],
            }
        )
    return entries


@pytest.mark.parametrize(
    "num_layers,num_codewords,cw_ratios",
    [
        (1, 1, (1,)),
        (2, 1, (2,)),
        (2, 2, (1, 1)),
        (3, 1, (3,)),
        (3, 2, (1, 2)),
        (4, 1, (4,)),
        (4, 2, (2, 2)),
    ],
)
def test_all_3gpp_layer_mapping_and_demapping(
    num_layers: int,
    num_codewords: int,
    cw_ratios: Tuple[int, ...],
) -> None:
    mapper = LayerMapper(max_layers=4)
    nof_re = 120
    rng = np.random.default_rng(42 + num_layers * 10 + num_codewords)

    cws_cpu = [
        (rng.standard_normal(r * nof_re) + 1j * rng.standard_normal(r * nof_re)).astype(np.complex64)
        for r in cw_ratios
    ]
    cws_dev = [xp.asarray(c) for c in cws_cpu]

    layers = mapper.map_layers(cws_dev, num_layers=num_layers, output_layout="layer_first")
    assert isinstance(layers, xp.ndarray)
    assert layers.shape == (num_layers, nof_re)

    if num_layers == 3 and num_codewords == 2:
        assert np.allclose(to_host(layers[0]), cws_cpu[0])
        assert np.allclose(to_host(layers[1]), cws_cpu[1][0::2])
        assert np.allclose(to_host(layers[2]), cws_cpu[1][1::2])

    rec_cws = mapper.demap_layers(layers, num_codewords=num_codewords)
    assert len(rec_cws) == num_codewords
    for orig, rec in zip(cws_cpu, rec_cws):
        assert np.allclose(orig, to_host(rec), atol=0.0, rtol=0.0)

    interleaved = mapper.map_layers(cws_dev, num_layers=num_layers, output_layout="interleaved")
    assert interleaved.shape == (num_layers * nof_re,)
    interleaved_host = np.asarray(to_host(interleaved))
    layers_host = np.asarray(to_host(layers))
    for i_re in range(5):
        for i_l in range(num_layers):
            assert np.isclose(interleaved_host[num_layers * i_re + i_l], layers_host[i_l, i_re])

    rec_from_interleaved = mapper.demap_layers(
        interleaved,
        num_codewords=num_codewords,
        num_layers=num_layers,
        input_layout="interleaved",
    )
    for orig, rec in zip(cws_cpu, rec_from_interleaved):
        assert np.allclose(orig, to_host(rec), atol=0.0, rtol=0.0)


def test_layer_mapper_llr_and_int8_dtypes() -> None:
    mapper = LayerMapper(max_layers=4)
    n_re = 64
    llr_cw0 = xp.arange(2 * n_re, dtype=xp.float32) - 10.0
    llr_cw1 = xp.arange(2 * n_re, dtype=xp.float32) + 5.0
    layers_f32 = mapper.map_layers([llr_cw0, llr_cw1], num_layers=4, output_layout="interleaved")
    assert layers_f32.dtype == xp.float32
    rec = mapper.demap_layers(layers_f32, num_codewords=2, num_layers=4, input_layout="interleaved")
    assert np.allclose(to_host(rec[0]), to_host(llr_cw0))
    assert np.allclose(to_host(rec[1]), to_host(llr_cw1))

    # RFC 0001 int8 LLR preservation
    llr_i8 = xp.asarray(np.arange(-60, 60, dtype=np.int8))
    layers_i8 = mapper.map_layers([llr_i8], num_layers=2, output_layout="interleaved")
    assert layers_i8.dtype == xp.int8
    rec_i8 = mapper.demap_layers(layers_i8, num_codewords=1, num_layers=2, input_layout="interleaved")
    assert np.array_equal(to_host(rec_i8[0]), to_host(llr_i8))


def test_layer_mapper_error_validation() -> None:
    mapper = LayerMapper(max_layers=4)
    with pytest.raises(ValueError):
        mapper.map_layers([xp.ones(10, dtype=xp.complex64)], num_layers=3)
    with pytest.raises(ValueError):
        mapper.map_layers([xp.ones(10, dtype=xp.complex64), xp.ones(10, dtype=xp.complex64)], num_layers=3)
    with pytest.raises(ValueError):
        mapper.demap_layers(xp.ones(20, dtype=xp.complex64), num_codewords=1, input_layout="interleaved")


@pytest.mark.vectors
def test_pusch_demodulator_70_official_vectors_consistency() -> None:
    assert PUSCH_HDR.exists(), "Missing official header: {}".format(PUSCH_HDR)
    cases = parse_pusch_demod_header(PUSCH_HDR)
    assert len(cases) == 70, "Expected 70 cases in pusch_demodulator_test_data.h, got {}".format(len(cases))

    mapper = LayerMapper(max_layers=4)
    bits_per_sym = {"PI_2_BPSK": 1, "QPSK": 2, "QAM16": 4, "QAM64": 6, "QAM256": 8}

    for case in cases:
        est_path = PUSCH_DAT_DIR / str(case["estimates_file"]).split("/")[-1]
        out_path = PUSCH_DAT_DIR / str(case["output_file"]).split("/")[-1]
        sym_path = PUSCH_DAT_DIR / str(case["symbols_file"]).split("/")[-1]
        assert est_path.exists() and out_path.exists() and sym_path.exists()

        est_raw = np.fromfile(str(est_path), dtype=np.complex64)
        est_shape = case["est_shape"]
        assert est_raw.size == int(np.prod(est_shape))

        out_llr = np.fromfile(str(out_path), dtype=np.int8)
        n_layers = int(case["nof_tx_layers"])
        qm = bits_per_sym[str(case["modulation"])]
        assert out_llr.size % (n_layers * qm) == 0

        nof_re_total = out_llr.size // (n_layers * qm)
        cw_dev = xp.asarray(out_llr[: nof_re_total * n_layers].astype(np.float32))
        layers = mapper.map_layers([cw_dev], num_layers=n_layers, output_layout="layer_first")
        assert layers.shape == (n_layers, nof_re_total)
        interleaved = mapper.to_interleaved(layers)
        rec = mapper.demap_layers(interleaved, num_codewords=1, num_layers=n_layers, input_layout="interleaved")
        assert np.allclose(to_host(rec[0]), to_host(cw_dev))
