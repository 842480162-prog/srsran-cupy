"""Time DM-RS generation + mapping and mapping alone on identical grids."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from benchmark_sequences import _cpu_timing, _environment, _gpu_timings, _speedup
from srsran_cupy.sequences import (
    dmrs_generate_cpu, dmrs_generate_gpu, map_reference_cpu, map_reference_gpu,
)


# Grid, channel and exact input configuration for one call. No channel data
# is generated. Both backends pay for zeroing and validating a fresh grid.
CASES = [
    ("pbch", (1, 4, 240), dict(phys_cell_id=42, ssb_idx=1, l_max=4)),
    ("pdcch", (1, 14, 576), dict(slot=1, n_id=42, start_symbol=0, duration=2,
                                rbs=[*range(12), *range(24, 48)])),
    ("pdsch", (1, 14, 12), dict(slot=0, n_id=42, symbols=[2], rbs=[0])),
    ("pdsch", (4, 14, 3276), dict(slot=8, n_id=42, n_scid=1, layers=4, dmrs_type=1,
                                  symbols=[2, 5, 8, 11], rbs=list(range(273)))),
    ("pusch", (2, 14, 1200), dict(slot=3, n_id=77, symbols=[2, 11], layers=2,
                                  dmrs_type=1, rbs=list(range(100)))),
    ("pusch", (1, 14, 1200), dict(slot=3, n_rs_id=77, symbols=[2, 11], rbs=list(range(100)))),
    ("pucch", (1, 14, 624), dict(pucch_format=2, slot=6, n_id=42, duration=2,
                                 start_symbol=10, start_rb=2, n_rbs=12, second_hop_rb=32)),
    ("pucch", (1, 14, 624), dict(pucch_format=3, slot=1, n_id=42, duration=12,
                                 start_symbol=1, start_rb=2, n_rbs=6, additional_dmrs=True)),
    ("pucch", (1, 14, 624), dict(pucch_format=4, slot=1, n_id=42, duration=8,
                                 start_symbol=1, start_rb=2, second_hop_rb=16)),
]


def run(cp, channel, shape, config, stage, warmup, repeats):
    cpu_refs = dmrs_generate_cpu(channel, **config)
    gpu_refs = dmrs_generate_gpu(channel, **config)
    cp.cuda.get_current_stream().synchronize()

    def cpu():
        refs = cpu_refs if stage == "mapping" else dmrs_generate_cpu(channel, **config)
        return map_reference_cpu(refs, np.zeros(shape, dtype=np.complex64))

    def gpu():
        refs = gpu_refs if stage == "mapping" else dmrs_generate_gpu(channel, **config)
        return map_reference_gpu(refs, cp.zeros(shape, dtype=cp.complex64))

    cpu_stats, expected = _cpu_timing(cpu, warmup, repeats)
    device, end_to_end, actual = _gpu_timings(cp, gpu, warmup, repeats)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-6)
    return {
        "channel": channel, "stage": stage, "shape": shape, "pilot_count": len(cpu_refs),
        "config": config, "dtype": "complex64", "cpu": cpu_stats,
        "gpu_device_path": device, "gpu_end_to_end": end_to_end,
        "max_abs_error": float(np.max(np.abs(actual - expected))),
        "speedup_end_to_end_vs_cpu": _speedup(cpu_stats, end_to_end),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--output", type=Path, default=Path("artifacts/dmrs_benchmark.json"))
    args = parser.parse_args()
    if args.warmup < 1 or args.repeats < 1:
        parser.error("warmup and repeats must both be positive")
    import cupy as cp
    if not cp.cuda.runtime.getDeviceCount():
        raise RuntimeError("This benchmark requires a CUDA GPU")
    report = {
        "srsran_release": "release_25_10", "environment": _environment(cp),
        "warmup": args.warmup, "repeats": args.repeats,
        "timing": "Both include fresh zero grid + checked scatter. Mapping reuses resident pilots. "
                  "GPU end-to-end includes synchronization and full complex64 grid download.",
        "benchmarks": [],
    }
    for channel, shape, config in CASES:
        for stage in ("generate_and_map", "mapping"):
            result = run(cp, channel, shape, config, stage, args.warmup, args.repeats)
            report["benchmarks"].append(result)
            print(f"{channel} {stage} {result['pilot_count']} RE: "
                  f"CPU {result['cpu']['mean_ms']:.4f} ms, "
                  f"GPU E2E {result['gpu_end_to_end']['mean_ms']:.4f} ms, "
                  f"{result['speedup_end_to_end_vs_cpu']:.3f}x")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("Saved", args.output)


if __name__ == "__main__":
    main()
