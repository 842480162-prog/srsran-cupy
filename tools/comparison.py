"""Pair CPU and GPU runs using the operation and its actual input."""
from math import isfinite


def index_samples(result):
    samples = {}
    for item in result["timings"]:
        key = (item["case"], item["operation"])
        if key in samples:
            raise ValueError(f"Duplicate benchmark {key}")
        if not isfinite(item["ms"]) or item["ms"] <= 0:
            raise ValueError(f"Invalid latency for {key}")
        samples[key] = item
    return samples


def compare(cpu, gpu):
    """Only publish ratios for complete runs with matching inputs."""
    for result, backend in ((cpu, "numpy"), (gpu, "cupy")):
        if result["status"] != "PASS" or result.get("backend") != backend:
            raise ValueError(f"{backend} verification failed or backend mismatch")
    for key in ("module", "run", "framework_sha256"):
        if cpu[key] != gpu[key]:
            raise ValueError(f"Different {key}")
    for key in ("source", "vectors", "common"):
        if key == "common" and key not in cpu and key not in gpu:
            continue
        if cpu[key]["sha256"] != gpu[key]["sha256"]:
            raise ValueError(f"Different {key} SHA-256")
    if cpu["vectors"].get("manifest") != gpu["vectors"].get("manifest"):
        raise ValueError("Different vector inventories")
    coverage_keys = ("unit", "coverage") if "coverage" in cpu["tests"] else ("unit", "total")
    for key in coverage_keys:
        if cpu["tests"].get(key) != gpu["tests"].get(key):
            raise ValueError(f"Different test coverage: {key}")
    for key in ("no_bench", "warmup", "repeats"):
        if cpu["options"][key] != gpu["options"][key]:
            raise ValueError(f"Different benchmark setting: {key}")
    if cpu.get("benchmark") != gpu.get("benchmark"):
        raise ValueError("Different benchmark capability")
    if cpu.get("stages", {}).get("status") != gpu.get("stages", {}).get("status"):
        raise ValueError("Different stage verification")
    if cpu["options"]["no_bench"] or cpu.get("benchmark") == "unavailable":
        return []
    left, right = index_samples(cpu), index_samples(gpu)
    if not left or left.keys() != right.keys():
        raise ValueError("Incomplete benchmark pairs")
    rows = []
    for key, a in left.items():
        b = right[key]
        if any(a[field] != b[field] for field in ("input_sha256", "shape", "dtype", "parameters")):
            raise ValueError(f"Different benchmark input: {key}")
        rows.append(dict(module=cpu["module"], case=key[0], operation=key[1],
                         cpu_ms=a["ms"], gpu_ms=b["ms"], speedup=a["ms"] / b["ms"],
                         input_sha256=a["input_sha256"]))
    return rows


def compare_cpp(results, cpp):
    """Compute ratios only after matching C++ against every selected Python run."""
    if len(results) == 2:
        compare(*results)
    if cpp["status"] != "PASS" or cpp.get("backend") != "cpp":
        raise ValueError(cpp.get("error", "C++ benchmark failed"))
    native = index_samples(cpp)
    if not native:
        raise ValueError("No C++ measurements")
    python = {}
    for result in results:
        backend = result["requested"]
        if result["status"] != "PASS" or result.get("backend") != backend:
            raise ValueError(f"{backend} verification failed or backend mismatch")
        if any(result[key] != cpp[key] for key in ("module", "run", "framework_sha256")):
            raise ValueError("Different C++ benchmark run")
        if any(result["options"][k] != cpp["options"][k] for k in ("warmup", "repeats")):
            raise ValueError("Different C++ timing parameters")
        samples = index_samples(result)
        if samples.keys() != native.keys():
            raise ValueError("Incomplete C++ coverage")
        python[backend] = samples
    rows = []
    for key, sample in native.items():
        for samples in python.values():
            if any(samples[key][k] != sample[k] for k in ("input_sha256", "shape", "dtype", "parameters")):
                raise ValueError(f"Different C++ input: {key}")
        cpu = python["numpy"][key]["ms"] if "numpy" in python else None
        gpu = python["cupy"][key]["ms"] if "cupy" in python else None
        ms = sample["ms"]
        rows.append(dict(module=cpp["module"], case=key[0], operation=key[1],
                         cpp_ms=ms, cpu_ms=cpu, gpu_ms=gpu,
                         cpp_over_numpy=ms / cpu if cpu else None,
                         cpp_over_cupy=ms / gpu if gpu else None,
                         speedup=cpu / gpu if cpu and gpu else None,
                         implementation=sample["implementation"], input_sha256=sample["input_sha256"]))
    return rows
