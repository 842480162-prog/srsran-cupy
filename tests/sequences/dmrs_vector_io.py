"""Read original srsRAN DM-RS test headers and resource-grid records.

No generated symbols or production helpers are used here. Downlink records
are transmitter outputs. Uplink records are ideal estimator inputs, including
the explicit zero samples in the four-layer PUSCH cases.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re

import numpy as np


VECTOR_DIR = Path(__file__).resolve().parents[1] / "vectors" / "sequences" / "dmrs"
COUNTS = {"pbch": 38, "pdcch": 60, "pdsch": 192, "pusch": 144, "pucch": 24}
MANIFEST_SHA256 = "e00a27f247247d664f7133f9c2b9c4d11159842be0779e356f8585780d282311"
# tests/unittests/phy/support/resource_grid_test_doubles.h, expected_entry_t
ENTRY_DTYPE = np.dtype([
    ("port", "u1"), ("symbol", "u1"), ("subcarrier", "<u2"), ("value", "<c8"),
])


@dataclass(frozen=True)
class DmrsCase:
    channel: str
    filename: str
    kwargs: dict
    path: Path


def read_dmrs_entries(path: str | Path) -> np.ndarray:
    """Read the raw record order, with no sorting or amplitude conversion."""
    path = Path(path)
    size = path.stat().st_size
    if not size or size % ENTRY_DTYPE.itemsize:
        raise ValueError(f"Invalid grid file size: {path} ({size} bytes)")
    return np.fromfile(path, dtype=ENTRY_DTYPE)


def validate_dmrs_manifest(vector_dir: Path = VECTOR_DIR) -> dict:
    """Validate the pinned list itself and the exact bytes of all 463 files."""
    directory = Path(vector_dir)
    data = (directory / "manifest.json").read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(data).hexdigest() != MANIFEST_SHA256:
        raise ValueError("DM-RS manifest does not match release_25_10")
    manifest = json.loads(data)
    for record in manifest["headers"] + manifest["vectors"]:
        path = directory / record["file"]
        payload = path.read_bytes()
        if len(payload) != record["bytes"] or hashlib.sha256(payload).hexdigest() != record["sha256"]:
            raise ValueError(f"Corrupt DM-RS test file: {path}")
    return manifest


def _enabled(mask: str) -> tuple[int, ...]:
    return tuple(i for i, bit in enumerate(mask.split(",")) if bit == "1")


# Match only the literal initializer forms used by this release. Mask index
# zero corresponds to the first element, including any leading unallocated RBs.
_SLOT = r"\{(\d+),\d+,(\d+),(\d+)\},"
_MASK = r"\{([01,]+)\}"
_PBCH = r"(\d+),(\d+),(\d+),(\d+),(\d+),([01]),([\d.]+),\{([\d,]+)\}"
_PDCCH = (
    _SLOT + r"cyclic_prefix::(NORMAL|EXTENDED),(\d+)," + _MASK
    + r",(\d+),(\d+),(\d+),([\d.]+),default_precoding"
)
_PDSCH = (
    _SLOT + r"(\d+),dmrs_type::TYPE([12]),(\d+),([01]),([\d.]+),"
    + _MASK + "," + _MASK
    + r",precoding_configuration::make_wideband\(make_identity\((\d+)\)\)"
)
_PUSCH = (
    _SLOT + r"dmrs_pusch_estimator::(?:"
    r"pseudo_random_sequence_configuration\(\{dmrs_type::TYPE([12]),(\d+),(\d+),([01])\}\)"
    r"|low_papr_sequence_configuration\(\{(\d+)\}\)),([\d.]+),cyclic_prefix::NORMAL,"
    + _MASK + "," + _MASK + r",1,13,(\{0\}|\{\{0,1\}\}|\{\{0,1,2,3\}\})"
)
_PATTERNS = {"pbch": _PBCH, "pdcch": _PDCCH, "pdsch": _PDSCH, "pusch": _PUSCH}


def _parse_config(channel: str, config: str) -> dict:
    match = re.fullmatch(_PATTERNS[channel], config)
    if not match:
        raise ValueError(f"Unsupported {channel} test configuration: {config}")
    if channel == "pbch":
        pci, index, limit, sc, sym, hrf, amp, ports = match.groups()
        return dict(phys_cell_id=int(pci), ssb_idx=int(index), l_max=int(limit),
                    first_symbol=int(sym), first_subcarrier=int(sc), half_frame=int(hrf),
                    amplitude=float(amp), ports=tuple(map(int, ports.split(","))))

    # slot_point(mu, SFN, subframe, slot_within_subframe) -> slot in frame.
    mu, subframe, intra, *rest = match.groups()
    slot = (int(subframe) << int(mu)) + int(intra)
    if channel == "pdcch":
        cp, rb0, rbs, start, duration, nid, amp = rest
        return dict(slot=slot, n_id=int(nid), rbs=_enabled(rbs), start_symbol=int(start),
                    duration=int(duration), reference_rb=int(rb0), amplitude=float(amp),
                    symbols_per_slot=14 if cp == "NORMAL" else 12)

    extra = {}
    if channel == "pdsch":
        rb0, kind, nid, scid, amp, symbols, rbs, layers = rest
    else:
        kind, layers, nid, scid, rs_id, amp, symbols, rbs, rx_ports = rest
        rb0 = "0"
        if rs_id is not None:
            kind, layers, scid = "1", "1", "0"
            extra["n_rs_id"] = int(rs_id)
        if tuple(map(int, rx_ports.strip("{}").split(","))) != tuple(range(int(layers))):
            raise ValueError(f"Unexpected PUSCH receive ports: {rx_ports}")
    return dict(slot=slot, n_id=int(nid) if nid is not None else None, n_scid=int(scid),
                symbols=_enabled(symbols), rbs=_enabled(rbs), reference_rb=int(rb0),
                amplitude=float(amp), dmrs_type=int(kind), layers=int(layers), **extra)


def _parse_header(channel: str, header: Path) -> list[tuple[str, dict]]:
    if channel == "pucch":
        from .pucch_vector_io import parse_pucch_header
        return parse_pucch_header(header)
    rows = []
    for line in header.read_text(encoding="utf-8").splitlines():
        if ".dat" not in line:
            continue
        match = re.fullmatch(r'\{\{(.+)\},\{"test_data/(\w+\.dat)"\}\},?', "".join(line.split()))
        if match is None:
            raise ValueError(f"Malformed entry in {header}: {line}")
        config, filename = match.groups()
        rows.append((filename, _parse_config(channel, config)))
    return rows


def load_dmrs_cases(vector_dir: Path = VECTOR_DIR) -> list[DmrsCase]:
    """Parse all pinned headers, in channel order and original header order."""
    directory = Path(vector_dir).resolve()
    manifest = validate_dmrs_manifest(directory)
    cases = []
    for record in manifest["headers"]:
        channel = record["channel"]
        for filename, kwargs in _parse_header(channel, directory / record["file"]):
            cases.append(DmrsCase(channel, filename, kwargs, directory / filename))
    expected = [(v["channel"], v["file"]) for v in manifest["vectors"]]
    if ([(c.channel, c.filename) for c in cases] != expected
            or Counter(c.channel for c in cases) != COUNTS):
        raise ValueError("DM-RS headers do not match the original vector list")
    return cases
