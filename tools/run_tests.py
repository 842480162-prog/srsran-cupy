"""Run isolated module checks and save one immutable set of reports per run."""
import argparse
import json
import os
from datetime import datetime
from pathlib import Path
import shutil
import subprocess
import sys

from registry import MODULES
from comparison import compare, compare_cpp
from cpp_runner import SOURCES
from records import COLUMNS, fingerprint, log_filename, summary, write_json

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modules", nargs="+", choices=MODULES, default=list(MODULES))
    parser.add_argument("--backend", choices=["both", "cupy", "numpy"], default="both",
                        help="both (default) runs NumPy CPU then CuPy GPU per module")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--no-bench", action="store_true", help="Only run correctness tests")
    parser.add_argument("--no-cpp", action="store_true", help="Skip the upstream C++ benchmark")
    args = parser.parse_args()
    if min(args.warmup, args.repeats) < 1 or len(args.modules) != len(set(args.modules)):
        parser.error("Use unique modules and positive warmup/repeats")
    return args


def run_backend(name, directory, args, framework_hash, backend, log, *, split, export=False):
    project = ROOT
    filename = f"{backend}.json" if split else "results.json"
    path = directory / name / filename
    options = vars(args) if backend == "cpp" else dict(vars(args), backend=backend)
    result = dict(module=name, requested=backend, run=directory.name, status="FAIL",
                  framework_sha256=framework_hash, project=str(project),
                  export_inputs=export, options=options)
    write_json(path, result)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1",
               PYTHONPATH=os.pathsep.join(map(str, (project / "src", project))),
               PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
               SRSRAN_CUPY_BACKEND=backend)
    for key in ("PYTHONOPTIMIZE", "PYTEST_ADDOPTS", "PYTEST_PLUGINS", "OFDM_SKIP_GRAPH"):
        env.pop(key, None)
    command = [sys.executable, "-B", "-u", str(TOOLS / "worker.py"), str(path)]
    activate = ROOT / ".venv/bin/activate"
    if activate.is_file():
        # The Orin venv adds its own NVIDIA library paths during activation.
        command = ["bash", "--noprofile", "--norc", "-c",
                   'source "$1" && exec "$VIRTUAL_ENV/bin/python" -B -u "$2" "$3"',
                   "worker", str(activate), str(TOOLS / "worker.py"), str(path)]
    device = {"numpy": "CPU / NumPy", "cupy": "GPU / CuPy", "cpp": "Original srsRAN C++"}[backend]
    print(f"[{name}] {device}", flush=True)
    print(f"\n===== {name} | {device} =====", file=log, flush=True)
    try:
        process = subprocess.run(command, cwd=project, env=env, stdout=log,
                                 stderr=subprocess.STDOUT)
        result = json.loads(path.read_text(encoding="utf-8"))
        result["exit_code"] = process.returncode
        if process.returncode or result["status"] != "PASS":
            result["status"] = "FAIL"
            result.setdefault("error", f"Worker exited with code {process.returncode}")
    except (OSError, ValueError) as exc:
        result["error"] = str(exc)
    if result.get("error"):
        print(result["error"], file=log)
    result["overall"] = result["status"]
    counts = result.get("tests", {})
    total = f"{counts['passed']}/{counts['total']}" if counts else "—"
    if backend == "cpp":
        total = f"{len(result.get('timings', []))} benchmarks"
    print(f"[{device}] {result['status']} {total}", file=log, flush=True)
    print(f"[{name}] {result['status']} {total} {result.get('error', '')}", flush=True)
    write_json(path, result)
    return result


def run_one(name, directory, args, framework_hash):
    output = directory / name
    output.mkdir()
    dual = args.backend == "both"
    backends = ("numpy", "cupy") if dual else (args.backend,)
    native = (not (args.no_bench or args.no_cpp) and name in SOURCES
              and bool(os.environ.get("SRSRAN_UPSTREAM_ROOT")))
    split = dual or native
    inputs = output / ".inputs"
    comparison = dict(module=name, run=directory.name, status="FAIL",
                      files={b: f"{b}.json" for b in backends}, timings=[])
    if native:
        inputs.mkdir()
    with (output / log_filename(name)).open("w", encoding="utf-8") as log:
        try:
            results = [run_backend(name, directory, args, framework_hash, backend, log,
                                   split=split, export=native and i == 0)
                       for i, backend in enumerate(backends)]
            if not split:
                return results, None
            if native:
                cpp = run_backend(name, directory, args, framework_hash, "cpp", log, split=True)
                comparison["files"]["cpp"] = "cpp.json"
                comparison["cpp_status"] = cpp["status"]
                print("\n===== C++ / Python comparison =====", file=log)
            else:
                print("\n===== CPU / GPU comparison =====", file=log)
            rows = compare_cpp(results, cpp) if native else compare(*results)
            comparison["timings"] = rows
            comparison["status"] = "PASS"
            print("PASS: matched benchmark inputs" if rows else "PASS: matched test coverage", file=log)
            if rows:
                print("Medians in ms. Ratio > 1 means the denominator is faster.", file=log)
            for row in rows:
                values = " ".join(f"{label}={row[key]:.6f}" for key, label in COLUMNS
                                  if row.get(key) is not None)
                print(f"{row['case']} {row['operation']} {values}", file=log)
        except ValueError as exc:
            comparison["error"] = str(exc)
            print(f"[{name}] Comparison failed: {exc}", flush=True)
            print(f"FAIL: {exc}", file=log)
        finally:
            if native:
                shutil.rmtree(inputs)
        comparison["overall"] = ("PASS" if comparison["status"] == "PASS" and
                                 all(r["status"] == "PASS" for r in results) else "FAIL")
        write_json(output / "results.json", comparison)
    return results, comparison


def main():
    args = arguments()
    directory = ROOT / "artifacts" / datetime.now().astimezone().strftime("%Y%m%d-%H%M%S-%f%z")
    directory.mkdir(parents=True)
    framework = fingerprint(TOOLS, [*TOOLS.rglob("*.py"), *TOOLS.glob("coverage/*.json"), *TOOLS.glob("cpp/*/*.cpp"),
                                    *TOOLS.glob("cpp/common/*.h")])
    write_json(directory / "framework.json", framework)
    results = []
    comparisons = []
    for name in args.modules:
        checks, pair = run_one(name, directory, args, framework["sha256"])
        results.extend(checks)
        if pair is not None:
            comparisons.append(pair)
        summary(directory, results, comparisons)
    print("Report:", directory / "report.md")
    return int(any(row["status"] != "PASS" for row in results + comparisons))


if __name__ == "__main__":
    sys.exit(main())
