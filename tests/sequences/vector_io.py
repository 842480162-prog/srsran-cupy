"""Readers for official srsRAN vector-test files."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re

import numpy as np


LOW_PAPR_CASE_RE = re.compile(
    r"\{\{\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\}\s*,"
    r"\s*\{\s*\"(?:test_data/)?([^\"]+\.dat)\"\s*\}\s*\}"
)


@dataclass(frozen=True)
class LowPaprCase:
    u: int
    v: int
    n_cs: int
    n_cs_max: int
    m_zc: int
    filename: str


def parse_low_papr_header(path: str | Path) -> list[LowPaprCase]:
    """Parse cases from the official ``*_test_data.h`` without executing C++."""

    text = Path(path).read_text(encoding="utf-8")
    cases = [LowPaprCase(*(int(value) for value in match.groups()[:5]), match.group(6)) for match in LOW_PAPR_CASE_RE.finditer(text)]
    if not cases:
        raise ValueError(f"No Low-PAPR test cases found in {path}")
    return cases


def read_complex64(path: str | Path, expected_count: int | None = None) -> np.ndarray:
    """Read srsRAN ``cf_t`` output as little-endian complex64."""

    values = np.fromfile(Path(path), dtype=np.dtype("<c8"))
    if expected_count is not None and values.size != expected_count:
        raise ValueError(
            f"Unexpected complex element count for {path}: expected {expected_count}, got {values.size}"
        )
    return values.astype(np.complex64, copy=False)


def validate_extracted_manifest(vector_dir: str | Path) -> dict:
    """Validate sizes and SHA-256 digests recorded by the extraction tool."""

    import hashlib

    vector_dir = Path(vector_dir)
    manifest = json.loads((vector_dir / "manifest.json").read_text(encoding="utf-8"))
    for record in manifest["vectors"]:
        path = vector_dir / record["file"]
        data = path.read_bytes()
        actual = hashlib.sha256(data).hexdigest()
        if len(data) != record["bytes"] or actual != record["sha256"]:
            raise ValueError(f"Vector integrity check failed: {path}")
    header = manifest.get("test_data_header")
    if header:
        path = vector_dir / header["file"]
        data = path.read_bytes()
        actual = hashlib.sha256(data).hexdigest()
        if len(data) != header["bytes"] or actual != header["sha256"]:
            raise ValueError(f"Header integrity check failed: {path}")
    return manifest
