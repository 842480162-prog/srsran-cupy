"""Compare generation and actual grid I/O with all 458 srsRAN DM-RS files."""
from __future__ import annotations

import math

import numpy as np
import pytest

from .dmrs_vector_io import COUNTS, load_dmrs_cases, read_dmrs_entries
from srsran_cupy import sequences as seq
from srsran_cupy.common import backend as runtime


# load_dmrs_cases validates SHA-256 for the manifest, headers and .dat files.
CASES = load_dmrs_cases()
ATOL = 1e-6


@pytest.fixture(scope="module", params=[pytest.param("cpu", marks=pytest.mark.cpu), pytest.param("gpu", marks=pytest.mark.gpu)])
def backend(request):
    assert runtime.GPU == (request.param == "gpu")
    return runtime.xp, seq.dmrs_generate, seq.map_reference, seq.extract_reference


@pytest.mark.vectors
@pytest.mark.cpu
def test_official_dmrs_coverage():
    assert len(CASES) == sum(COUNTS.values()) == 458
    assert sum("n_rs_id" in c.kwargs for c in CASES) == 11
    assert {c.kwargs["layers"] for c in CASES if c.channel == "pdsch"} == {1, 2, 3, 4}
    assert {c.kwargs["pucch_format"] for c in CASES if c.channel == "pucch"} == {2, 3, 4}


@pytest.mark.vectors
@pytest.mark.parametrize("case", CASES, ids=lambda c: c.path.stem)
def test_official_dmrs(backend, case, request):
    xp, generate, scatter, gather = backend
    host = np.asarray if xp is np else xp.asnumpy
    raw = read_dmrs_entries(case.path)
    # The four-layer PUSCH files include samples on the other CDM group's
    # empty REs. Check those zeros in the grid, never emit them as pilots.
    active = raw[raw["value"] != 0] if case.channel == "pusch" else raw
    # PDCCH stores interleaved REGs. The C++ mapper receives a bitmap, not
    # the CCE permutation. Require increasing RBs, then test raw file order
    # independently through the mapped grid below. Never sort generated data.
    if case.channel == "pdcch":
        active = active[np.lexsort((active["subcarrier"], active["symbol"], active["port"]))]

    refs = generate(case.channel, **case.kwargs)
    assert len(refs) == active.size > 0
    for name in ("port", "symbol", "subcarrier"):
        column = getattr(refs, name)
        assert isinstance(column, xp.ndarray) and column.dtype == xp.int32
        np.testing.assert_array_equal(host(column), active[name])
    assert isinstance(refs.value, xp.ndarray) and refs.value.dtype == xp.complex64
    samples = host(refs.value)
    expected = active["value"]
    # PUSCH's .h prints its gain as 1.4142 while .dat uses sqrt(2). Verify
    # the actual .h gain first, and then separately repeat with exact gain.
    gain = case.kwargs.get("amplitude", 1.0)
    gain_delta = abs(gain - math.sqrt(2)) if case.channel == "pusch" else 0.0
    np.testing.assert_allclose(samples, expected, rtol=0, atol=ATOL + gain_delta)
    power = np.abs(samples.astype(np.complex128)) ** 2
    np.testing.assert_allclose(power, gain**2, rtol=0, atol=ATOL)
    np.testing.assert_allclose(power, np.abs(expected.astype(np.complex128))**2,
                               rtol=0, atol=ATOL + gain_delta * (gain + math.sqrt(2)))

    # Use independently sized axes. Check the ENTIRE grid (including zeros)
    # and fetch every original record, in the file's original order.
    axes = ("port", "symbol", "subcarrier")
    coords = tuple(raw[n] for n in axes)
    shape = tuple(int(col.max()) + 1 for col in coords)
    grid = xp.zeros(shape, dtype=xp.complex64)
    scatter(refs, grid)
    mapped = host(grid)
    assert np.count_nonzero(mapped) == active.size
    np.testing.assert_allclose(mapped[coords], raw["value"], rtol=0, atol=ATOL + gain_delta)
    np.testing.assert_array_equal(mapped[coords][raw["value"] == 0], 0)
    np.testing.assert_array_equal(host(gather(refs, grid)), samples)

    precise = samples
    if case.channel == "pusch":
        exact = generate("pusch", **(case.kwargs | {"amplitude": math.sqrt(2)}))
        precise = host(exact.value)
        np.testing.assert_allclose(precise, expected, rtol=0, atol=ATOL)
    elif case.channel == "pdsch":
        # The upstream C++ grid spy undoes make_identity's 1/sqrt(layers)
        # before comparing to the unprecoded symbols stored in .dat.
        normalized = generate("pdsch", **case.kwargs, normalize_precoding=True)
        grid.fill(0)
        scatter(normalized, grid)
        restored = host(grid)[coords] * np.float32(math.sqrt(case.kwargs["layers"]))
        np.testing.assert_allclose(restored, raw["value"], rtol=0, atol=ATOL)

    request.node.user_properties.append(("dmrs", {
        "backend": "cpu" if xp is np else "gpu", "channel": case.channel,
        "file": case.path.name, "records": int(raw.size), "pilots": len(refs),
        "max_abs_error_header_gain": float(np.max(np.abs(samples - expected))),
        "max_abs_error_exact_gain": float(np.max(np.abs(precise - expected))),
        "max_power_error_vs_config": float(np.max(np.abs(power - gain**2))),
    }))
