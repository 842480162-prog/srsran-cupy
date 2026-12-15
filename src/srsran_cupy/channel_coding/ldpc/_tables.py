"""Pinned srsRAN release_25_10 LDPC protocol tables.

The JSON contains only lifting-size mappings and base graph matrices generated
from the upstream ldpc_luts_impl.cpp recorded in its ``_provenance`` field.
"""

from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path


@lru_cache(maxsize=1)
def _document() -> dict:
    return json.loads(Path(__file__).with_name("_tables.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def lifting_index() -> dict[int, int]:
    return {int(size): int(index) for size, index in _document()["lifting_index"].items()}


def lifting_sizes() -> tuple[int, ...]:
    return tuple(sorted(lifting_index()))


def provenance() -> dict:
    return dict(_document()["_provenance"])


@lru_cache(maxsize=16)
def base_graph_rows(base_graph: int, lifting_size: int) -> tuple[tuple[int, ...], ...]:
    """Return an immutable host matrix for one base graph and lifting size."""

    if base_graph not in (1, 2):
        raise ValueError("base_graph must be 1 or 2")
    if lifting_size not in lifting_index():
        raise ValueError(f"unsupported lifting size {lifting_size}")
    rows = _document()[f"BG{base_graph}"][lifting_index()[lifting_size]]
    return tuple(tuple(int(value) for value in row) for row in rows)
