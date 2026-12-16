"""Extract LDPC lifting tables from the pinned srsRAN release source.

The upstream source is an external, read-only input. Only protocol tables are
written to the package: no test payload, C++ source, or local reference code is
copied into the repository.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re


SOURCE_SHA256 = "e8b0ad6560ca32d9dd50c05e59f04fa1553ab6c6c465a8b064fac5f4dda55919"
SOURCE_RELATIVE = "lib/phy/upper/channel_coding/ldpc/ldpc_luts_impl.cpp"
DEFAULT_OUTPUT = (
    Path(__file__).resolve().parents[3]
    / "src"
    / "srsran_cupy"
    / "channel_coding"
    / "ldpc"
    / "_tables.json"
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    return re.sub(r"//[^\n]*", "", text)


def _integers(region: str, expected: int) -> list[int]:
    values = [-1 if token == "NO_EDGE" else int(token) for token in re.findall(r"NO_EDGE|\d+", region)]
    if len(values) < expected:
        raise ValueError(f"expected {expected} table entries, found {len(values)}")
    return values[-expected:]


def _matrix_block(tokens: list[int], rows: int, cols: int) -> list[list[list[int]]]:
    if len(tokens) != 8 * rows * cols:
        raise ValueError("unexpected lifting matrix size")
    matrices = []
    for index in range(8):
        matrix = []
        for row in range(rows):
            start = (index * rows + row) * cols
            matrix.append(tokens[start : start + cols])
        matrices.append(matrix)
    return matrices


def extract(source: Path, output: Path) -> Path:
    source = source.resolve()
    actual_sha = _sha256(source)
    if actual_sha != SOURCE_SHA256:
        raise ValueError(
            "srsRAN source SHA-256 mismatch:\n"
            f"expected={SOURCE_SHA256}\nactual={actual_sha}"
        )

    original = source.read_text(encoding="utf-8")
    header_match = re.match(r"\s*/\*.*?\*/", original, flags=re.DOTALL)
    header = header_match.group(0).strip() if header_match else ""
    clean = _strip_comments(original)

    ls_start = clean.index("LSindex =") + len("LSindex =")
    ls_end = clean.index("BG1_matrices =")
    ls_pairs = re.findall(r"\{\s*([A-Z_]+|\d+)\s*,\s*([A-Z_]+|\d+)\s*\}", clean[ls_start:ls_end])
    if len(ls_pairs) != 385:
        raise ValueError(f"expected 385 LSindex entries, found {len(ls_pairs)}")
    lifting_index = {
        str(size): int(index)
        for size, (index, position) in enumerate(ls_pairs)
        if index.isdigit() and position.isdigit()
    }
    if len(lifting_index) != 51 or set(lifting_index.values()) != set(range(8)):
        raise ValueError("LSindex did not produce the expected 51 lifting sizes and 8 indices")

    bg1_start = clean.index("BG1_matrices =") + len("BG1_matrices =")
    bg2_start = clean.index("BG2_matrices =")
    bg1_tokens = _integers(clean[bg1_start:bg2_start], 8 * 46 * 68)
    bg2_end = clean.index("BG1_adjacency_matrix")
    bg2_start += len("BG2_matrices =")
    bg2_tokens = _integers(clean[bg2_start:bg2_end], 8 * 42 * 52)

    payload = {
        "_provenance": {
            "project": "srsRAN_Project",
            "release": "release_25_10",
            "commit": "d2f4b70",
            "source": SOURCE_RELATIVE,
            "source_sha256": actual_sha,
            "copyright_and_license": header,
            "license": "AGPL-3.0-or-later",
            "transformation": (
                "Parse LSindex, BG1_matrices and BG2_matrices from ldpc_luts_impl.cpp; "
                "store row-major integer protocol tables with NO_EDGE mapped to -1. "
                "No test payload or upstream implementation code is included."
            ),
        },
        "lifting_index": lifting_index,
        "BG1": _matrix_block(bg1_tokens, 46, 68),
        "BG2": _matrix_block(bg2_tokens, 42, 52),
    }
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, separators=(",", ":")) + "\n", encoding="utf-8")
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    output = extract(args.source, args.output)
    print(f"Wrote {output} ({output.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
