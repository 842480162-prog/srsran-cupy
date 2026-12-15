# -*- coding: utf-8 -*-
"""
Public API & Vector Manifest Integrity Tests for `srsran_cupy.precoding`.

Verifies:
1. Public functional & class entry points return arrays on the active backend (`xp.ndarray`).
2. `tests/vectors/precoding.json` SHA-256 checksums match every file under `tests/vectors/precoding/`.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from srsran_cupy.common import backend
from srsran_cupy.precoding import (
    apply_precoding,
    demap_layers,
    deprecode_ofdm_symbol,
    deprecode_ofdm_symbol_noise,
    get_selected_codebook,
    map_layers,
    precode_ofdm_symbol,
)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
MANIFEST_PATH = REPO_ROOT / "tests" / "vectors" / "precoding.json"


def test_public_entry_points_match_active_backend() -> None:
    xp = backend.xp
    cw = xp.asarray([1 + 1j, -1 + 1j, -1 - 1j, 1 - 1j], dtype=xp.complex64)
    layers = map_layers([cw], num_layers=2)
    assert isinstance(layers, xp.ndarray)
    assert layers.shape == (2, 2)

    w = get_selected_codebook(2, 2, codebook_family="type1_sp", i_codebook=0)
    assert isinstance(w.data, xp.ndarray)

    ports = apply_precoding(layers, w, quantize_cbf16=False)
    assert isinstance(ports, xp.ndarray)
    assert ports.shape == (2, 2)
    assert ports.dtype == xp.complex64

    recovered = demap_layers(layers, num_codewords=1)
    assert len(recovered) == 1
    assert isinstance(recovered[0], xp.ndarray)
    assert np.allclose(backend.to_host(recovered[0]), backend.to_host(cw))

    sym = xp.ones((2, 12), dtype=xp.complex64)
    prec = precode_ofdm_symbol(sym)
    deprec = deprecode_ofdm_symbol(prec)
    assert isinstance(prec, xp.ndarray) and isinstance(deprec, xp.ndarray)
    assert np.allclose(backend.to_host(deprec), backend.to_host(sym), atol=1e-5)

    n_in = xp.full((2, 12), 0.25, dtype=xp.float32)
    n_out = deprecode_ofdm_symbol_noise(n_in)
    assert isinstance(n_out, xp.ndarray)
    assert np.allclose(backend.to_host(n_out), 0.25, atol=1e-6)


@pytest.mark.vectors
def test_precoding_vector_manifest_sha256() -> None:
    assert MANIFEST_PATH.exists(), "Missing manifest: {}".format(MANIFEST_PATH)
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    files = manifest["files"]
    assert len(files) == manifest["file_count"] == 1001

    for entry in files:
        p = REPO_ROOT / entry["path"]
        assert p.is_file(), "Missing vector file: {}".format(entry["path"])
        raw = p.read_bytes()
        assert len(raw) == entry["bytes"], "Size mismatch for {}".format(entry["path"])
        digest = hashlib.sha256(raw).hexdigest()
        assert digest == entry["sha256"], "SHA-256 mismatch for {}".format(entry["path"])
