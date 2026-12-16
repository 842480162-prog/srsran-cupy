"""Closed module inventories. Digests are pinned to the supplied bytes."""
from dataclasses import dataclass
import json
from pathlib import Path

from records import fingerprint


@dataclass(frozen=True)
class Module:
    folder: str
    package: str
    vectors: tuple[str, ...]
    operations: int


MODULES = {
    "group3": Module("lower_phy", "lower_phy", ("ofdm_mod", "ofdm_dem"), 4),
    "group4": Module("sequences", "sequences", ("sequences",), 9),
    "group6": Module("ldpc", "channel_coding.ldpc", ("ldpc",), 6),
    "group7": Module("channel_coding", "channel_coding", ("channel_coding",), 16),
}


def inventory(root, spec):
    base = root / "tests/vectors"
    manifest = base / (spec.folder + ".json")
    rows = json.loads(manifest.read_bytes())["files"]
    expected = {r["path"]: r["sha256"] for r in rows}
    paths = [p for folder in spec.vectors for p in (base / folder).rglob("*") if p.is_file()]
    actual = fingerprint(root, paths)
    if len(rows) != len(expected) or actual["files"] != expected:
        changed = set(expected.items()) ^ set(actual["files"].items())
        raise ValueError(f"Vector inventory mismatch (duplicate, missing, extra or corrupt): {sorted(changed)[:3]}")
    for row in rows:
        if (root / row["path"]).stat().st_size != row["bytes"]:
            raise ValueError(f"Incorrect vector size: {row['path']}")
    actual["manifest"] = fingerprint(root, [manifest])["sha256"]
    return actual
