"""Build the closed srsRAN LDPC vector inventory used by the test framework."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
VECTOR_ROOT = PROJECT_ROOT / "tests" / "vectors" / "ldpc"
DEFAULT_MANIFEST = PROJECT_ROOT / "tests" / "vectors" / "ldpc.json"
UPSTREAM_TEST_ROOT = "tests/unittests/phy/upper/channel_coding/ldpc"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_MANIFEST)
    args = parser.parse_args()
    rows = []
    for path in sorted(item for item in VECTOR_ROOT.rglob("*") if item.is_file()):
        relative = path.relative_to(VECTOR_ROOT).as_posix()
        if relative.startswith("headers/"):
            original = f"{UPSTREAM_TEST_ROOT}/{path.name}"
        else:
            original = f"{UPSTREAM_TEST_ROOT}/test_data/{path.name}"
        rows.append(
            {
                "original": original,
                "path": path.relative_to(PROJECT_ROOT).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": _sha256(path),
            }
        )
    manifest = {
        "upstream": "srsRAN Project release_25_10",
        "license": "AGPL-3.0-or-later (see LICENSE)",
        "delivery": "release_25_10",
        "description": (
            "srsRAN LDPC release_25_10 test data and parameter headers. "
            "The 276 .dat files cover 102 encoder/decoder, 11 segmenter and "
            "25 rate-matcher cases; see docs/modules/ldpc.md."
        ),
        "files": rows,
    }
    args.output.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.output} with {len(rows)} files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
