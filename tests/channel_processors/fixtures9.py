"""逐组验证官方原件，在测试端展开稀疏网格。"""

from copy import deepcopy
from functools import lru_cache
from pathlib import Path
import json
import re
import tarfile
import hashlib
import numpy as np

from declarations import parse_dl, parse_ul
from oracle import check, sparse

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "tests/vectors/channel_processors"
COUNTS = {"pdsch": 24, "pusch": 27}


@lru_cache(None)
def inventory():
    raw = BASE.with_suffix(".json").read_bytes()
    check(
        hashlib.sha256(raw).hexdigest()
        == "6635c91bc77a920bf449e5b44b894ca8ed1471b548abd61fcd898c38cf4bab30",
        "inventory digest",
    )
    files = json.loads(raw)["files"]
    expected = {ROOT / r["path"] for r in files}
    check(
        len(expected) == len(files) == 4 and expected == set(BASE.iterdir()),
        "unexpected vector inventory",
    )
    for record in files:
        data = (ROOT / record["path"]).read_bytes()
        check(
            len(data) == record["bytes"] and hashlib.sha256(data).hexdigest() == record["sha256"],
            record["path"],
        )
    return files


@lru_cache(None)
def load(direction):
    inventory()
    stem = BASE / (direction + "_processor_test_data")
    lines = [
        s.strip()
        for s in stem.with_suffix(".h").read_text(encoding="utf8").splitlines()
        if "test_data/" in s
    ]
    check(len(lines) == COUNTS[direction], "incomplete processor cases")
    raw = {}
    with tarfile.open(stem.with_suffix(".tar.gz")) as archive:
        for entry in archive:
            if entry.isdir():
                continue
            name = Path(entry.name).name
            check(
                entry.isfile() and name not in raw and name.endswith(".dat"),
                "unexpected archive entry",
            )
            raw[name] = archive.extractfile(entry).read()
    names = [re.findall(r'"test_data/([^"/]+\.dat)"', line) for line in lines]
    flat = [n for group in names for n in group]
    check(len(flat) == len(raw) and set(flat) == set(raw), "archive/header mismatch")
    cases = []
    for i, (line, keys) in enumerate(zip(lines, names)):
        dl = direction == "pdsch"
        roles = (
            ("input_transport_block", "output_grid")
            if dl
            else ("input_grid", "tb", "harq", "csi1", "csi2")
        )
        check(
            keys == [f"{direction}_processor_test_{role}{i}.dat" for role in roles],
            "case numbering or role",
        )
        parts = [raw[k] for k in keys]
        cfg = parse_dl(line, len(parts[0]))[0] if dl else parse_ul(line, len(parts[1]) * 8)
        cases.append((cfg, parts))
    return cases


def fixture(direction, index):
    cfg, parts = load(direction)[index]
    cfg = deepcopy(cfg)
    dl = direction == "pdsch"
    ports = cfg["nof_layers"] if dl else len(cfg["rx_ports"])
    grid = sparse(parts[1 if dl else 0], (ports, 14, cfg["grid_n_rb"] * 12))
    if dl:
        return cfg, np.frombuffer(parts[0], np.uint8), grid
    return cfg, grid, [np.frombuffer(b, np.uint8) for b in parts[1:]]
