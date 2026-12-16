"""Audit public processor calls. Full stage export is a separate acceptance check."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

CASES = {f"{direction}_{i:02d}" for direction, count in (("pdsch", 24), ("pusch", 27))
         for i in range(count)}
LOOPS = {"pdsch", "pusch", "cross"}


def check(audit, result):
    prefix = "tests/channel_processors/test_processor_vectors.py::TestProcessors::test_"
    selected = {i.removeprefix(prefix) for i in audit.selected if i.startswith(prefix)}
    required = CASES | {"pdsch_peer", "pusch_peer", "cross_direction_identity_channel"}
    if not required <= selected:
        raise ValueError("Missing processor vectors or loopbacks")
    result["tests"]["coverage"] = dict(pdsch=24, pusch=27, peer_loops=2, identity_cross=1)


def verify_stages(result, directory):
    backend = result["requested"]
    out = directory / f"stages-{backend}"
    result["stages"] = {"status": "FAIL", "directory": out.name}
    subprocess.run([sys.executable, "-B", "tests/channel_processors/verify.py",
                    "--output", str(out)], check=True)
    report = json.loads((out / "summary.json").read_bytes())
    cases, loops = report["cases"], report["loops"]
    if (report["backend"] != backend or report["release"] != "release_25_10"
            or len(cases) != len(CASES) or {r["name"] for r in cases} != CASES
            or len(loops) != len(LOOPS) or {r["direction"] for r in loops} != LOOPS
            or any(r["tb_crc_ok"] is not True for r in loops)
            or report["stages"] != 2939 or sum(r["stages"] for r in cases) != report["stages"]):
        raise ValueError("Incomplete stage inventory")
    # The original verifier already reloads each NPZ and compares dtype, shape and bytes.
    if len(list(out.glob("*.npz"))) != len(cases) + len(loops):
        raise ValueError("Stage file count mismatch")
    total = 0
    for row in cases + loops:
        name = row["name"] if "name" in row else row["direction"] + "_loop"
        path = out / (name + ".npz")
        if row["passed"] is not True or hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError("Invalid stage result")
        total += path.stat().st_size
    result["stages"].update(status="PASS", official_arrays=report["stages"],
                            loops=len(loops), files=len(cases) + len(loops), bytes=total,
                            summary_sha256=hashlib.sha256((out / "summary.json").read_bytes()).hexdigest())
