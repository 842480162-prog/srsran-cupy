import json
from pathlib import Path
import sys

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from ci_summary import publish
from registry import MODULES

SHA = "a" * 40


def report():
    return {"sha": SHA, "ok": True, "error": "private",
            "rows": [dict(suite=name, backend=backend, total=1, passed=1, ok=True,
                          hostname="private", error="private")
                     for name in ["pytest", *MODULES] for backend in ("numpy", "cupy")]}


def test_public_fields(tmp_path):
    assert publish(report(), SHA, MODULES, tmp_path)
    assert {p.name for p in tmp_path.iterdir()} == {"summary.json", "summary.md"}
    for path in tmp_path.iterdir():
        assert "private" not in path.read_text()
    row = json.loads((tmp_path / "summary.json").read_text())["rows"][0]
    assert set(row) == {"suite", "backend", "passed", "total", "ok"}


@pytest.mark.parametrize("failure", ["process", "backend", "empty", "incomplete"])
def test_nonpassing_results_stay_red(tmp_path, failure):
    data = report()
    row = data["rows"][-1]
    if failure == "process":
        data["ok"] = False
    elif failure == "backend":
        row["ok"] = False
    elif failure == "empty":
        row.update(total=0, passed=0)
    else:
        row.update(passed=0)
    assert not publish(data, SHA, MODULES, tmp_path)
    assert not json.loads((tmp_path / "summary.json").read_text())["ok"]


@pytest.mark.parametrize("problem", ["missing", "duplicate", "label", "sha", "type"])
def test_malformed_results_never_published(tmp_path, problem):
    data = report()
    rows = data["rows"]
    if problem == "missing":
        rows.pop()
    elif problem == "duplicate":
        rows.append(rows[0])
    elif problem == "label":
        rows[0]["suite"] = "private"
    elif problem == "sha":
        data["sha"] = "b" * 40
    else:
        rows[0]["total"] = True
    with pytest.raises(ValueError):
        publish(data, SHA, MODULES, tmp_path)
    assert not list(tmp_path.iterdir())


def test_orin_workflow_contract():
    path = ROOT / ".github/workflows/ci-gpu-selfhosted.yml"
    workflow = yaml.load(path.read_text(), Loader=yaml.BaseLoader)
    assert workflow["on"] == {"push": {"branches": ["main"]}, "workflow_dispatch": ""}
    assert workflow["permissions"] == {"contents": "read"}
    job = workflow["jobs"]["verify"]
    assert set(job["runs-on"]) == {"self-hosted", "linux", "ARM64", "srsran-cupy-orin"}
    assert "github.ref == 'refs/heads/main'" in job["if"]
    assert "vars.SRSRAN_GPU_ENABLED == 'true'" in job["if"]
    assert job["timeout-minutes"] == "90"
    assert "SRSRAN_CI_ENTRY" in job["steps"][0]["run"]
    assert job["steps"][-1]["with"]["path"].endswith("/summary.json")
    assert job["steps"][-1]["with"]["retention-days"] == "14"
    assert "run_threeway" not in path.read_text()
