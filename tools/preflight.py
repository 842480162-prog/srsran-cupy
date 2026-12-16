"""Check structure first, then collect the full suite in a fresh process per backend."""
import importlib
import os
from pathlib import Path
import subprocess
import sys

from cpp_runner import SOURCES
from pytest_gate import Audit, check_backend
from module_manifest import BACKENDS
from registry import MODULES, PYTEST_ONLY, inventory, required_ids

ROOT = Path(__file__).resolve().parents[1]


def check_files(root):
    tools, tests = root / "tools", root / "tests"
    folders = {s.folder for s in MODULES.values()}
    pending = {p["folder"] for p in PYTEST_ONLY.values()}
    for path, pattern, expected in (
        (tools / "adapters", "*.py", {"__init__.py"} | {f"{f}.py" for f in folders}),
        (tools / "coverage", "*.json", {f"{f}-{b}.json" for f in folders for b in BACKENDS}),
    ):
        files = list(path.glob(pattern))
        if {p.name for p in files} != expected or any(p.is_symlink() for p in files):
            raise ValueError(f"Unexpected or missing files in {path}")
    packages = {s.package.split(".")[0] for s in MODULES.values()}
    packages.update(p["package"].split(".")[0] for p in PYTEST_ONLY.values())
    src = root / "src/srsran_cupy"
    if {p.name for p in src.iterdir() if (p / "__init__.py").is_file()} != packages | {"common"}:
        raise ValueError("Undeclared or absent source package")
    discovered = {p.name for p in tests.iterdir() if p.is_dir() and any(p.rglob("test_*.py"))}
    unexpected = (discovered - {"common", "integration"}) ^ (folders | pending)
    if unexpected:
        raise ValueError(f"Undeclared or absent test directory: {sorted(unexpected)}")
    vectors = {p.stem for p in (tests / "vectors").glob("*.json")}
    roots = {folder for spec in MODULES.values() for folder in spec.vectors}
    present = {p.name for p in (tests / "vectors").iterdir() if p.is_dir() and p.name != "__pycache__"}
    if not roots <= present <= roots | pending:
        raise ValueError("Missing or unknown vector directory")
    if not folders <= vectors <= folders | pending:
        raise ValueError("Missing or unknown vector manifest")
    if set(SOURCES) != {key for key, spec in MODULES.items() if spec.cpp}:
        raise ValueError("C++ support disagrees with the registry")
    for name, spec in MODULES.items():
        if (root / "bench" / spec.folder / "cases.py").is_file() != bool(spec.operations):
            raise ValueError(f"{name}: workload capability mismatch")
        if (tools / "cpp" / name / "main.cpp").is_file() != spec.cpp:
            raise ValueError(f"{name}: native capability mismatch")
        if not (root / "docs/modules" / (spec.folder + ".md")).is_file():
            raise ValueError(f"{name}: missing module contract")
        for backend in BACKENDS:
            required_ids(root, spec, backend)
        actual = inventory(root, spec)
        print(name, len(actual["files"]), actual["sha256"], flush=True)


def check_selection(root, selected, backend):
    if not selected or len(selected) != len(set(selected)):
        raise ValueError("Empty or duplicate full selection")
    for key, spec in MODULES.items():
        ids = sorted(i for i in selected if i.startswith(f"tests/{spec.folder}/"))
        if ids != required_ids(root, spec, backend):
            raise ValueError(f"{key}/{backend}: pytest selection differs from coverage")
        for bridge in spec.integration:
            if not any(i.startswith(f"tests/integration/{bridge}.py::") for i in selected):
                raise ValueError(f"{key}/{backend}: missing integration {bridge}")
    for key, spec in PYTEST_ONLY.items():
        if not any(i.startswith("tests/" + spec["folder"] + "/") for i in selected):
            raise ValueError(f"{key}/{backend}: no pytest-only items")


def collect(backend):
    import pytest
    from srsran_cupy.common import backend as actual

    check_backend(actual.xp, backend, {})
    if backend == "cupy" and actual.xp.arange(2).get().tolist() != [0, 1]:
        raise RuntimeError("CuPy device check failed")
    packages = {k: v.package for k, v in MODULES.items()}
    packages.update({k: v["package"] for k, v in PYTEST_ONLY.items()})
    for key, package in packages.items():
        mod = importlib.import_module("srsran_cupy." + package)
        folder = (ROOT / "src/srsran_cupy").joinpath(*package.split("."))
        if Path(mod.__file__).resolve() != folder / "__init__.py":
            raise ImportError(f"{key}: unexpected import path")
        if key in MODULES:
            spec = MODULES[key]
            for entry in spec.entries:
                if not callable(getattr(mod, entry)):
                    raise ValueError(f"{key}: invalid public entry {entry}")
            if not callable(importlib.import_module("adapters." + spec.folder).check):
                raise ValueError(f"{key}: invalid adapter")
            if spec.operations and not callable(importlib.import_module(f"bench.{spec.folder}.cases").workloads):
                raise ValueError(f"{key}: invalid workloads")
    audit = Audit()
    marker = "not gpu" if backend == "numpy" else "not cpu"
    rc = pytest.main(["--collect-only", "-qq", "-p", "no:cacheprovider", "-m", marker], plugins=[audit])
    if rc or audit.problems:
        raise ValueError(f"{backend}: pytest collection failed")
    check_selection(ROOT, audit.selected, backend)
    print(backend, len(audit.selected), "pytest items; registered", *MODULES,
          "pytest only (pending)", *PYTEST_ONLY)


def check(backend):
    check_files(ROOT)
    for key in BACKENDS if backend == "both" else [backend]:
        env = dict(os.environ, SRSRAN_CUPY_BACKEND=key, PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
                   PYTHONPATH=os.pathsep.join(map(str, (ROOT / "src", ROOT))), PYTHONNOUSERSITE="1")
        for flag in ("PYTEST_ADDOPTS", "PYTEST_PLUGINS", "PYTHONOPTIMIZE", "OFDM_SKIP_GRAPH"):
            env.pop(flag, None)
        subprocess.run([sys.executable, "-B", __file__, key], cwd=ROOT, env=env, check=True)


if __name__ == "__main__":
    collect(sys.argv[1])
