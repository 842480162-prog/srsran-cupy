"""Execute one adapter in its project directory, with bytecode writes disabled."""
import importlib
import json
from argparse import Namespace
from pathlib import Path
import sys
from time import perf_counter
import traceback

from registry import MODULES
from pytest_gate import verify_tests
from benchmark import measure, pool_peak, synchronized
from records import environment, provenance, write_json


def verify(result, directory):
    args = Namespace(**result["options"])
    result["environment"] = env = environment()
    if result["requested"] == "cpp":
        from cpp_runner import run_cpp
        run_cpp(result, directory, args)
        return
    spec = MODULES[result["module"]]
    result.update(provenance(Path.cwd(), spec))
    print("Git:", result["git_commit"], "source:", result["source"]["sha256"])
    print("Vectors:", result["vectors"]["sha256"])
    print("Options:", args)
    import numpy as np
    env["numpy"] = np.__version__
    xp = importlib.import_module(args.backend)
    if args.backend == "cupy":
        xp.show_config()
        runtime = xp.cuda.runtime
        idx = runtime.getDevice()
        props = runtime.getDeviceProperties(idx)
        env.update(cupy=xp.__version__, cuda_driver=runtime.driverGetVersion(),
                   cuda_runtime=runtime.runtimeGetVersion(), device_id=idx,
                   device=props["name"].decode(), capability=xp.cuda.Device().compute_capability)
        if (xp.arange(4) ** 2).get().tolist() != [0, 1, 4, 9]:
            raise RuntimeError("GPU smoke test failed")
        print("GPU smoke test: OK")
    print("Environment:", env)
    with pool_peak(xp, result):
        start = perf_counter()
        try:
            verify_tests(spec, result, directory)
            synchronized(xp)
        finally:
            result["test_seconds"] = round(perf_counter() - start, 6)
    if args.backend == "cupy":
        from srsran_cupy.common.resources import pool_usage
        result["pool_after_tests"] = pool_usage()
    print("Test seconds:", result["test_seconds"], "CuPy pool peak bytes:", result["pool_peak_bytes"])
    if args.check_stages and result["module"] == "group9":
        from adapters.channel_processors import verify_stages
        verify_stages(result, directory)
    if not args.no_bench and spec.operations:
        result["benchmark"] = "FAIL"
        fixtures = directory / ".inputs" if result.get("export_inputs") else None
        workloads = importlib.import_module(f"bench.{spec.folder}.cases").workloads
        result["timings"] = measure(xp, args, workloads(xp), fixtures)
        if args.backend == "cupy":
            result["pool_after_bench"] = pool_usage()
        if len(result["timings"]) != spec.operations:
            raise ValueError("Incomplete benchmark coverage")
        result["benchmark"] = "PASS"
    result["status"] = "PASS"


if __name__ == "__main__":
    path = Path(sys.argv[1])
    result = json.loads(path.read_text(encoding="utf-8"))
    try:
        verify(result, path.parent)
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
    write_json(path, result)
    sys.exit(int(result["status"] != "PASS"))
