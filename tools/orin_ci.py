"""Run in a fresh offline checkout. Keep everything under artifacts/ private."""
import json
import os
from pathlib import Path
import subprocess
import sys

from ci_summary import publish
from pytest_gate import Audit
from records import write_json
from registry import MODULES, PYTEST_ONLY
from preflight import check_selection

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "artifacts"


def full_suite(backend):
    import pytest

    # The external sandbox interpreter has no project installation or PYTHONPATH.
    sys.path.insert(0, str(ROOT / "src"))
    from srsran_cupy.common import backend as actual
    if backend not in ("numpy", "cupy") or actual.xp.__name__ != backend:
        raise ValueError("Unexpected backend")
    OUTPUT.mkdir(exist_ok=True)
    audit = Audit()
    marker = "not gpu" if backend == "numpy" else "not cpu"
    code = pytest.main(["-q", "-ra", "-m", marker, "-p", "no:cacheprovider"], plugins=[audit])
    stats = audit.summary()
    write_json(OUTPUT / f"pytest-{backend}.json", stats)
    check_selection(ROOT, stats["selected"], backend)
    return int(bool(code or stats["problems"] or not stats["total"]
                    or len(set(stats["selected"])) != stats["total"]
                    or stats["passed"] != stats["total"]))


def run(log, *args, backend="numpy"):
    env = dict(os.environ, PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", SRSRAN_CUPY_BACKEND=backend)
    for name in ("PYTHONOPTIMIZE", "PYTEST_ADDOPTS", "PYTEST_PLUGINS", "OFDM_SKIP_GRAPH"):
        env.pop(name, None)
    with (OUTPUT / log).open("xb") as stream:
        proc = subprocess.run([sys.executable, "-B", *args], env=env, cwd=ROOT,
                              stdout=stream, stderr=subprocess.STDOUT)
    return proc.returncode == 0


def read_result(path):
    try:
        return json.loads(path.read_bytes())
    except (OSError, ValueError):
        return {}


def row(name, backend, stats, ok):
    return dict(suite=name, backend=backend, passed=stats.get("passed", 0),
                total=stats.get("total", 0), ok=bool(ok and not stats.get("problems") and not any(
                    stats.get(k) for k in ("skipped", "failed", "errors", "xfailed", "xpassed"))))


def verify(sha):
    actual = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    if actual != sha or (ROOT / ".venv").exists():
        raise ValueError("Use a clean checkout and an external interpreter")
    OUTPUT.mkdir(exist_ok=True)
    if any(OUTPUT.iterdir()):
        raise ValueError("Expected an empty artifacts directory")
    if not run("preflight.log", "tools/run_tests.py", "--check-registry", "--backend", "both"):
        write_json(OUTPUT / "preflight-failed.json", {"sha": sha})
        return False
    rows = []
    for backend in ("numpy", "cupy"):
        ok = run(f"pytest-{backend}.log", __file__, "--pytest", backend, backend=backend)
        stats = read_result(OUTPUT / f"pytest-{backend}.json")
        rows.append(row("pytest", backend, stats, ok))
    ok = run("modules.log", "tools/run_tests.py", "--backend", "both", "--no-bench")
    runs = list(OUTPUT.glob("*/framework.json"))
    root = runs[0].parent if len(runs) == 1 else OUTPUT / "missing"
    for name in MODULES:
        pair = read_result(root / name / "results.json")
        # A missing peer fails the run without changing the other backend’s verdict.
        ok = ok and pair.get("overall") == "PASS"
        for backend in ("numpy", "cupy"):
            result = read_result(root / name / f"{backend}.json")
            valid = (result.get("status") == "PASS" and result.get("exit_code") == 0
                     and result.get("backend") == backend and result.get("module") == name
                     and result.get("git_commit") == sha)
            rows.append(row(name, backend, result.get("tests", {}), valid))
    report = dict(sha=sha, rows=rows, ok=ok)
    return publish(report, sha, MODULES, OUTPUT / "public", pending=PYTEST_ONLY)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--pytest":
        sys.exit(full_suite(sys.argv[2]))
    if len(sys.argv) != 2:
        sys.exit("Usage: python -B tools/orin_ci.py <full commit SHA>")
    sys.exit(0 if verify(sys.argv[1]) else 1)
