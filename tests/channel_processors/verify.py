"""运行全部处理器向量和两个同方向闭环，按需保存逐阶段结果。"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "src"), str(HERE)]
from fixtures9 import COUNTS, fixture
from oracle import check, compare, crc_bits
from srsran_cupy.common.backend import xp, to_host
from srsran_cupy import channel_processors as sch


def host_stages(stages):
    for key, value in stages.items():
        check(isinstance(value, xp.ndarray), "wrong stage backend: " + key)
    return {key: to_host(value) for key, value in stages.items()}


def save_trace(folder, name, arrays):
    path = folder / (name + ".npz")
    with path.open("xb") as stream:
        np.savez_compressed(stream, **arrays)
    with np.load(path, allow_pickle=False) as saved:
        check(set(saved.files) == set(arrays), "stage inventory")
        for key, value in arrays.items():
            read = saved[key]
            check(
                read.dtype == value.dtype
                and read.shape == value.shape
                and read.tobytes() == value.tobytes(),
                "stage mismatch: " + key,
            )
    return hashlib.sha256(path.read_bytes()).hexdigest()


def official(direction, index, folder=None):
    dl = direction == "pdsch"
    cfg, x, expected = fixture(direction, index)
    name = f"{direction}_{index:02d}"
    original = x.copy()
    result = (sch.pdsch_tx if dl else sch.pusch_rx)(xp.asarray(x.copy()), cfg)
    arrays = host_stages(dict(result.stages, output=result.grid if dl else result.tb_bytes))
    if not dl:
        check(result.tb_crc_ok == result.diagnostics["coding"]["tb_crc_ok"], "CRC binding")
        check(result.status == result.diagnostics["uci"]["status"], "status binding")
        for key in ("harq", "csi1", "csi2"):
            check(np.array_equal(arrays[key], to_host(getattr(result, key))), "UCI binding")
    row = compare(direction, cfg, original, expected, arrays, result.diagnostics)
    row.update(name=name, stages=len(arrays), config=cfg)
    if folder:
        row["sha256"] = save_trace(folder, name, arrays)
    check(row["passed"], name + ": " + str(row["checks"]))
    return row


def loopback(direction, folder=None):
    dl = direction == "pdsch"
    cfg = fixture(direction, 1 if dl else 0)[0]
    tb = ((xp.arange(cfg["tbs_bits"] // 8, dtype=xp.int32) * 37 + 19) % 256).astype(xp.uint8)
    original = to_host(tb).copy()
    tx = (sch.pdsch_tx if dl else sch.pusch_tx_offline)(tb, cfg)
    n = 1 << (12 * cfg["grid_n_rb"]).bit_length()
    link = sch.OfflineSlot(cfg["numerology"], cfg["grid_n_rb"], n)
    trace = link.roundtrip(tx.grid, cfg["slot_index"])
    xp.testing.assert_allclose(trace.rx_grid, tx.grid, rtol=1e-5, atol=1e-5)
    rx = (sch.pdsch_rx_offline if dl else sch.pusch_rx)(trace.rx_grid, cfg)
    check(rx.tb_crc_ok and np.array_equal(original, to_host(rx.tb_bytes)), direction + " TB/CRC")
    check(
        np.array_equal(
            np.r_[np.unpackbits(original), crc_bits(original)], to_host(rx.stages["tb_with_crc"])
        ),
        direction + " independent CRC",
    )
    row = dict(direction=direction, passed=True, bits=cfg["tbs_bits"], fft=n, config=cfg,
               tb_crc_ok=bool(rx.tb_crc_ok), input_sha256=hashlib.sha256(original.tobytes()).hexdigest())
    if folder:
        stages = {"tx_" + k: v for k, v in tx.stages.items()}
        stages.update({"rx_" + k: v for k, v in rx.stages.items()})
        stages.update(
            samples=trace.samples, restored=trace.rx_grid, input_tb=tb, output_tb=rx.tb_bytes
        )
        row["sha256"] = save_trace(folder, direction + "_loop", host_stages(stages))
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    rows = []
    for direction, count in COUNTS.items():
        for i in range(count):
            row = official(direction, i, args.output)
            print(row["name"], "PASS", flush=True)
            rows.append(row)
    loops = [loopback(d, args.output) for d in COUNTS]
    report = dict(
        backend=xp.__name__,
        version=xp.__version__,
        python=sys.version.split()[0],
        device=xp.cuda.runtime.getDeviceProperties(xp.cuda.Device().id)["name"].decode()
        if xp.__name__ == "cupy" else "CPU",
        hashes={
            p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted([*ROOT.glob("src/srsran_cupy/**/*.py"),
                             *ROOT.glob("src/srsran_cupy/**/*.json"), *HERE.glob("*.py"),
                             ROOT / "tests/vectors/channel_processors.json"])
        },
        release="release_25_10",
        cases=rows,
        loops=loops,
        stages=sum(row["stages"] for row in rows),
    )
    (args.output / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf8"
    )
    print(
        xp.__name__,
        len(rows),
        "official cases,",
        len(loops),
        "loopbacks,",
        report["stages"],
        "official arrays",
    )


if __name__ == "__main__":
    main()
