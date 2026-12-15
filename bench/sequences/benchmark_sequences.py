"""Benchmark Gold and Low-PAPR NumPy/CuPy implementations."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import sys
import time
from typing import Any, Callable

import numpy as np


from srsran_cupy.sequences.gold import gold_generate_cpu, gold_generate_gpu
from srsran_cupy.sequences.low_papr import low_papr_generate_cpu, low_papr_generate_gpu


def _stats(samples_ms: list[float]) -> dict[str, float]:
    values = np.asarray(samples_ms, dtype=np.float64)
    return {
        "mean_ms": float(values.mean()),
        "median_ms": float(np.median(values)),
        "p95_ms": float(np.percentile(values, 95)),
        "min_ms": float(values.min()),
        "max_ms": float(values.max()),
    }


def _cpu_timing(call: Callable[[], Any], warmup: int, repeats: int) -> tuple[dict[str, float], Any]:
    result = None
    for _ in range(warmup):
        result = call()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter_ns()
        result = call()
        samples.append((time.perf_counter_ns() - start) / 1e6)
    return _stats(samples), result


def _gpu_timings(
    cp: Any, call: Callable[[], Any], warmup: int, repeats: int
) -> tuple[dict[str, float], dict[str, float], np.ndarray]:
    """Measure paired GPU-device-path and host end-to-end latency.

    The CUDA-event interval surrounds the public GPU call, so it may include
    transfers, allocation and multiple kernels submitted by that call.  It is
    deliberately named a *device path*, not a kernel-only measurement.  The
    wall-clock interval additionally includes the output transfer to the host.
    """

    host_result = np.empty(0)
    stream = cp.cuda.get_current_stream()
    for _ in range(warmup):
        host_result = cp.asnumpy(call())
    stream.synchronize()

    device_samples = []
    end_to_end_samples = []
    for _ in range(repeats):
        start_event, stop_event = cp.cuda.Event(), cp.cuda.Event()
        wall_start = time.perf_counter_ns()
        start_event.record()
        result = call()
        stop_event.record()
        host_result = cp.asnumpy(result)
        stream.synchronize()
        end_to_end_samples.append((time.perf_counter_ns() - wall_start) / 1e6)
        device_samples.append(float(cp.cuda.get_elapsed_time(start_event, stop_event)))
    return _stats(device_samples), _stats(end_to_end_samples), host_result


def _cpu_name() -> str:
    """Return a useful CPU label without adding a platform dependency."""

    candidates = [platform.processor(), os.environ.get("PROCESSOR_IDENTIFIER", "")]
    if sys.platform == "win32":
        try:
            import winreg

            key_path = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key_path) as key:
                candidates.insert(0, str(winreg.QueryValueEx(key, "ProcessorNameString")[0]))
        except OSError:
            pass
    return next((value.strip() for value in candidates if value and value.strip()), "unknown")


def _environment(cp: Any | None) -> dict[str, Any]:
    info: dict[str, Any] = {
        "python": platform.python_version(), "platform": platform.platform(),
        "cpu_name": _cpu_name(), "numpy": np.__version__, "pid": os.getpid(),
    }
    if cp is not None:
        device = cp.cuda.Device()
        properties = cp.cuda.runtime.getDeviceProperties(device.id)
        raw_name = properties.get("name", "unknown")
        if isinstance(raw_name, bytes):
            raw_name = raw_name.decode(errors="replace")
        info.update({
            "cupy": cp.__version__, "cuda_runtime": int(cp.cuda.runtime.runtimeGetVersion()),
            "cuda_driver": int(cp.cuda.runtime.driverGetVersion()), "gpu_id": int(device.id),
            "gpu_name": str(raw_name),
        })
    return info


def _throughput(batch: int, length: int, timing: dict[str, float]) -> float:
    seconds = timing["mean_ms"] / 1000.0
    return float(batch * length / seconds) if seconds else float("inf")


def _speedup(cpu_timing: dict[str, float], gpu_timing: dict[str, float]) -> float:
    return float(cpu_timing["mean_ms"] / gpu_timing["mean_ms"])


def benchmark_gold(batch: int, length: int, warmup: int, repeats: int, backend: str, cp: Any | None) -> dict[str, Any]:
    seeds = ((np.arange(batch, dtype=np.uint64) * 1103515245 + 12345) & 0x7FFFFFFF).astype(np.uint32)
    result: dict[str, Any] = {
        "module": "gold", "batch": batch, "length": length, "offset": 7,
        "input_dtype": "uint32", "output_dtype": "uint8",
    }
    cpu_timing = None
    cpu_values = None
    if backend in {"cpu", "both"}:
        cpu_timing, cpu_values = _cpu_timing(lambda: gold_generate_cpu(seeds, length, offset=7, output="bits"), warmup, repeats)
        result["cpu"] = cpu_timing | {"throughput_bits_per_s": _throughput(batch, length, cpu_timing)}
    if backend in {"gpu", "both"}:
        if cp is None:
            result["gpu_skipped"] = "CuPy/CUDA unavailable"
        else:
            gpu_call = lambda: gold_generate_gpu(seeds, length, offset=7, output="bits")
            device_timing, e2e_timing, host_values = _gpu_timings(cp, gpu_call, warmup, repeats)
            result["gpu_device_path"] = device_timing | {"throughput_bits_per_s": _throughput(batch, length, device_timing)}
            result["gpu_end_to_end"] = e2e_timing | {"throughput_bits_per_s": _throughput(batch, length, e2e_timing)}
            if cpu_values is None:
                cpu_values = gold_generate_cpu(seeds, length, offset=7, output="bits")
            result["cpu_gpu_equal"] = bool(np.array_equal(cpu_values, host_values))
            if cpu_timing is not None:
                result["speedup"] = {
                    "gpu_device_path_vs_cpu": _speedup(cpu_timing, device_timing),
                    "gpu_end_to_end_vs_cpu": _speedup(cpu_timing, e2e_timing),
                }
    return result


def benchmark_low_papr(batch: int, m_zc: int, warmup: int, repeats: int, backend: str, cp: Any | None) -> dict[str, Any]:
    indices = np.arange(batch, dtype=np.int64)
    u, v, n_cs = indices % 30, indices % 2, indices % 8
    n_cs_max = np.full(batch, 8, dtype=np.int64)
    result: dict[str, Any] = {
        "module": "low_papr", "batch": batch, "m_zc": m_zc,
        "parameter_dtype": "int64", "output_dtype": "complex64",
    }
    cpu_timing = None
    cpu_values = None
    if backend in {"cpu", "both"}:
        cpu_timing, cpu_values = _cpu_timing(lambda: low_papr_generate_cpu(u, v, n_cs, n_cs_max, m_zc), warmup, repeats)
        result["cpu"] = cpu_timing | {"throughput_samples_per_s": _throughput(batch, m_zc, cpu_timing)}
    if backend in {"gpu", "both"}:
        if cp is None:
            result["gpu_skipped"] = "CuPy/CUDA unavailable"
        else:
            gpu_call = lambda: low_papr_generate_gpu(u, v, n_cs, n_cs_max, m_zc)
            device_timing, e2e_timing, host_values = _gpu_timings(cp, gpu_call, warmup, repeats)
            result["gpu_device_path"] = device_timing | {"throughput_samples_per_s": _throughput(batch, m_zc, device_timing)}
            result["gpu_end_to_end"] = e2e_timing | {"throughput_samples_per_s": _throughput(batch, m_zc, e2e_timing)}
            if cpu_values is None:
                cpu_values = low_papr_generate_cpu(u, v, n_cs, n_cs_max, m_zc)
            result["max_abs_error"] = float(np.max(np.abs(cpu_values - host_values)))
            if cpu_timing is not None:
                result["speedup"] = {
                    "gpu_device_path_vs_cpu": _speedup(cpu_timing, device_timing),
                    "gpu_end_to_end_vs_cpu": _speedup(cpu_timing, e2e_timing),
                }
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("cpu", "gpu", "both"), default="both")
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 32, 128, 1024])
    parser.add_argument("--gold-length", type=int, default=768)
    parser.add_argument("--low-papr-length", type=int, default=144)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if any(batch <= 0 for batch in args.batches):
        parser.error("all batch sizes must be positive")
    if args.gold_length <= 0 or args.low_papr_length <= 0:
        parser.error("sequence lengths must be positive")
    if args.warmup < 0 or args.repeats <= 0:
        parser.error("warmup must be non-negative and repeats must be positive")
    return args


def main() -> int:
    args = parse_args()
    cp, gpu_error = None, None
    if args.backend in {"gpu", "both"}:
        try:
            import cupy as imported_cupy
            imported_cupy.cuda.runtime.getDeviceCount()
            cp = imported_cupy
        except Exception as exc:
            gpu_error = f"{type(exc).__name__}: {exc}"
            if args.backend == "gpu":
                print(f"GPU backend unavailable: {gpu_error}", file=sys.stderr)
                return 2
    report: dict[str, Any] = {
        "schema_version": 2, "srsran_release": "release_25_10", "environment": _environment(cp),
        "settings": {
            "backend": args.backend, "batches": args.batches,
            "gold_length": args.gold_length, "low_papr_length": args.low_papr_length,
            "warmup": args.warmup, "repeats": args.repeats,
        },
        "gpu_unavailable": gpu_error, "benchmarks": [],
    }
    for batch in args.batches:
        print(f"Gold: batch={batch}, length={args.gold_length}")
        report["benchmarks"].append(benchmark_gold(batch, args.gold_length, args.warmup, args.repeats, args.backend, cp))
        print(f"Low-PAPR: batch={batch}, M_zc={args.low_papr_length}")
        report["benchmarks"].append(benchmark_low_papr(batch, args.low_papr_length, args.warmup, args.repeats, args.backend, cp))
    output_text = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        output = args.output.resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(output_text, encoding="utf-8")
        print(f"Saved report: {output}")
    else:
        print(output_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
