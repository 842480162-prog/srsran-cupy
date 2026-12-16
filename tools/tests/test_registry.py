"""Offline registration, acceptance and projection contracts."""
import csv
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from adapters import channel_processors, precoding
from ci_summary import publish
from comparison import compare
from module_manifest import BACKENDS, coverage, parse
import orin_ci
import preflight
from records import provenance, summary, write_csv
from registry import MODULES, required_ids

SHA = "a" * 40


def manifest():
    return json.loads((ROOT / "tools/modules.json").read_bytes())


@pytest.mark.parametrize("problem", ["empty", "duplicate", "unknown", "overlap", "alias", "path",
                                     "shared_vectors", "ops", "no_workload", "version", "cycle",
                                     "extra", "dependency", "package", "oversized", "duplicate_key"])
def test_invalid_registry(problem):
    data = manifest()
    table = data["registered"]
    first = table["group3"]
    if problem == "empty":
        table.clear()
    elif problem == "duplicate":
        table["group2"] = first
    elif problem == "unknown":
        table["group10"] = table.pop("group3")
    elif problem == "overlap":
        data["pytest_only"]["group3"] = dict(folder="other", package="other")
    elif problem == "alias":
        first["folder"] = "sequences"
    elif problem == "path":
        first["folder"] = "../common"
    elif problem == "shared_vectors":
        first["vectors"] = table["group4"]["vectors"]
    elif problem == "ops":
        first["operations"] = True
    elif problem == "no_workload":
        first.update(operations=0, cpp=True)
    elif problem == "version":
        data["version"] = True
    elif problem == "cycle":
        first["dependencies"] = ["group3"]
    elif problem == "extra":
        first["command"] = "do not run"
    elif problem == "dependency":
        first["dependencies"] = ["group0"]
    elif problem == "package":
        first["package"] = "../lower_phy"
    raw = json.dumps(data).encode()
    if problem == "oversized":
        raw += b" " * 32768
    if problem == "duplicate_key":
        raw = b'{"version":1,' + raw[1:]
    with pytest.raises(ValueError):
        parse(raw)


@pytest.mark.parametrize("ids", [[], ["a"], ["tests/a/test_a.py::b"] * 2,
                                 ["tests/a/test_a.py::b", "tests/a/test_a.py::a"]])
def test_invalid_coverage(ids):
    with pytest.raises(ValueError):
        coverage(json.dumps(ids).encode(), "a")


@pytest.mark.parametrize("backend", BACKENDS)
def test_pending_and_registered_gate(backend, monkeypatch):
    data = manifest()
    # Model a future transition without depending on the live list of groups.
    data["registered"] = {"group3": data["registered"]["group3"]}
    data["pytest_only"] = {"group2": dict(folder="modulation", package="modulation")}
    specs, pending = parse(json.dumps(data).encode())
    monkeypatch.setattr(preflight, "MODULES", specs)
    monkeypatch.setattr(preflight, "PYTEST_ONLY", pending)
    ids = [i for spec in specs.values() for i in required_ids(ROOT, spec, backend)]
    ids.extend({f"tests/integration/{b}.py::test_bridge" for s in specs.values() for b in s.integration})
    with pytest.raises(ValueError, match="pytest-only"):
        preflight.check_selection(ROOT, ids, backend)
    ids.append("tests/modulation/test_public.py::test_public")
    preflight.check_selection(ROOT, ids, backend)
    with pytest.raises(ValueError, match="coverage"):
        preflight.check_selection(ROOT, ids[1:], backend)


@pytest.mark.parametrize("groups", ["347", "3467", "346789", "23456789"])
def test_summary_matrix(tmp_path, groups):
    names = ["group" + g for g in groups]
    rows = [dict(suite=n, backend=b, total=1, passed=1, ok=True)
            for n in ["pytest", *names] for b in BACKENDS]
    data = dict(sha=SHA, rows=rows, ok=True, modules=["group2"])
    pending = [] if "2" in groups else ["group2"]
    assert publish(data, SHA, names, tmp_path, pending=pending)
    cleaned = json.loads((tmp_path / "summary.json").read_bytes())
    assert len(cleaned["rows"]) == 2 * (len(names) + 1)
    assert cleaned.get("pytest_only", []) == pending
    assert "modules" not in cleaned
    if "9" in groups:
        assert cleaned["stage_replay"] == "not_run"
    counts = {name: dict(numpy=1, cupy=1) for name in names}
    counts[names[0]]["cupy"] += 1
    with pytest.raises(ValueError):
        publish(data, SHA, names, tmp_path, counts=counts)
    for field in ("failed", "errors", "skipped", "xfailed", "xpassed", "ok"):
        with pytest.raises(ValueError):
            publish(dict(data, rows=[dict(rows[0], **{field: 1}), *rows[1:]]), SHA, names, tmp_path)


def test_failed_preflight_stops_before_heavy_jobs(tmp_path, monkeypatch):
    monkeypatch.setattr(orin_ci, "ROOT", tmp_path)
    monkeypatch.setattr(orin_ci, "OUTPUT", tmp_path / "out")
    monkeypatch.setattr(orin_ci.subprocess, "check_output", lambda *a, **kw: SHA)
    calls = []
    monkeypatch.setattr(orin_ci, "run", lambda log, *a, **kw: calls.append(log))
    assert not orin_ci.verify(SHA)
    assert calls == ["preflight.log"]
    assert (orin_ci.OUTPUT / "preflight-failed.json").is_file()
    assert not (orin_ci.OUTPUT / "public").exists()


def test_inner_coverage_required():
    for adapter in (precoding, channel_processors):
        with pytest.raises(ValueError):
            adapter.check(SimpleNamespace(stdout=[], selected=[]), {})


def test_correctness_only_dual():
    info = dict(status="PASS", module="group8", run="id", framework_sha256="x",
                tests=dict(unit="pytest", total=53), source={"sha256": "s"}, vectors={"sha256": "v"},
                options=dict(no_bench=False, repeats=1, warmup=1), benchmark="unavailable")
    cpu, gpu = [dict(info, backend=b) for b in BACKENDS]
    assert compare(cpu, gpu) == []
    with pytest.raises(ValueError):
        compare(cpu, dict(gpu, benchmark="PASS"))


def test_mixed_native_and_correctness_reports(tmp_path):
    info = dict(status="PASS", requested="numpy", backend="numpy",
                options=dict(no_bench=False, repeats=1, warmup=1))
    pair = dict(module="group3", files={"numpy": "numpy.json"}, status="PASS", timings=[])
    summary(tmp_path, [dict(info, module="group3"), dict(info, module="group8", benchmark="unavailable")], [pair])
    report = (tmp_path / "report.md").read_text()
    assert "group8/results.json" in report and "group3/numpy.json" in report
    assert "unavailable" in report
    path = tmp_path / "mixed.csv"
    write_csv(path, [{"cpu_ms": 2}, {"cpu_ms": 1, "cpp_ms": 4}])
    with path.open(encoding="utf-8-sig") as stream:
        assert list(csv.DictReader(stream))[1]["cpp_ms"] == "4"


def test_runtime_table_scope():
    ldpc = provenance(ROOT, MODULES["group6"])["source"]["files"]
    coding = provenance(ROOT, MODULES["group7"])["source"]["files"]
    processors = provenance(ROOT, MODULES["group9"])["source"]["files"]
    assert "src/srsran_cupy/channel_coding/ldpc/_tables.json" in ldpc
    assert all("/ldpc/" not in f for f in coding)
    assert "src/srsran_cupy/channel_coding/crc.py" in ldpc.keys() & processors.keys()
    assert "src/srsran_cupy/channel_processors/_coding/_coding_tables.json" in processors
    assert "src/srsran_cupy/channel_processors/_ul_low_papr.json" in processors


def test_missing_adapter_preflight(tmp_path):
    (tmp_path / "tools/adapters").mkdir(parents=True)
    with pytest.raises(ValueError, match="adapters"):
        preflight.check_files(tmp_path)


def test_full_evidence_is_not_a_registration(tmp_path):
    data = dict(sha=SHA, ok=True, rows=[
        dict(suite="pytest", backend=b, total=20, passed=20, ok=True) for b in BACKENDS
    ])
    with pytest.raises(ValueError, match="Missing"):
        publish(data, SHA, ["group3"], tmp_path)
    with pytest.raises(ValueError, match="Malformed"):
        publish(dict(data, skipped=1), SHA, ["group3"], tmp_path)
