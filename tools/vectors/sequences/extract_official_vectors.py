"""Extract only Low-PAPR vectors from the official PHY vector bundle.

``phy_testvectors.tar`` contains a nested
``low_papr_sequence_generator_test_data.tar.gz``.  This script never performs
an unrestricted extraction: it reads the nested archive in memory and writes
only files whose basename matches the official Low-PAPR output pattern.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import sys
import tarfile
import zipfile


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_ARCHIVE = PROJECT_ROOT / "artifacts" / "rebuild" / "sequences" / "phy_testvectors.tar"
DEFAULT_OUTPUT = PROJECT_ROOT / "artifacts" / "rebuild" / "sequences" / "low_papr"
OUTER_SHA256 = "816d75db7c0d175ea906cae1c515a6ea5295d91e1db14b5285a950c452fa70b5"
OUTER_URL = (
    "https://github.com/srsran/srsRAN_Project/releases/download/"
    "release_25_10/phy_testvectors.tar"
)
SOURCE_URL = "https://github.com/srsran/srsRAN_Project/archive/refs/tags/release_25_10.zip"
OUTER_CANONICAL_FILE = "phy_testvectors.tar"
SOURCE_CANONICAL_FILE = "srsRAN_Project-release_25_10.zip"
NESTED_BASENAME = "low_papr_sequence_generator_test_data.tar.gz"
VECTOR_PATTERN = re.compile(r"^low_papr_sequence_generator_test_output\d+\.dat$")
HEADER_RELATIVE_PATH = (
    "tests/unittests/phy/upper/sequence_generators/"
    "low_papr_sequence_generator_test_data.h"
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_nested_archive(outer_archive: Path) -> tuple[str, bytes]:
    with tarfile.open(outer_archive, mode="r:*") as outer:
        candidates = [
            member
            for member in outer.getmembers()
            if member.isfile() and PurePosixPath(member.name).name == NESTED_BASENAME
        ]
        if len(candidates) != 1:
            names = [member.name for member in candidates]
            raise RuntimeError(
                f"Expected exactly one {NESTED_BASENAME!r}; found {len(candidates)}: {names}"
            )
        member = candidates[0]
        stream = outer.extractfile(member)
        if stream is None:
            raise RuntimeError(f"Cannot read nested archive {member.name}")
        return member.name, stream.read()


def _read_header_from_source(source_archive: Path) -> tuple[str, bytes]:
    """Read the one official Low-PAPR case header from a release source ZIP."""

    with zipfile.ZipFile(source_archive) as source:
        candidates = [
            name
            for name in source.namelist()
            if name == HEADER_RELATIVE_PATH or name.endswith("/" + HEADER_RELATIVE_PATH)
        ]
        if len(candidates) != 1:
            raise RuntimeError(
                f"Expected exactly one {HEADER_RELATIVE_PATH!r} in {source_archive}; "
                f"found {len(candidates)}: {candidates}"
            )
        name = candidates[0]
        return name, source.read(name)


def extract(
    archive: Path,
    output: Path,
    verify_outer: bool = True,
    source_archive: Path | None = None,
) -> Path:
    archive = archive.resolve()
    output = output.resolve()
    if not archive.is_file():
        raise FileNotFoundError(f"Official vector archive not found: {archive}")

    outer_digest = sha256_file(archive)
    if verify_outer and outer_digest != OUTER_SHA256:
        raise RuntimeError(
            "Official vector bundle SHA-256 mismatch:\n"
            f"expected={OUTER_SHA256}\nactual={outer_digest}"
        )

    nested_name, nested_data = _read_nested_archive(archive)
    selected: list[tuple[str, bytes]] = []
    with tarfile.open(fileobj=io.BytesIO(nested_data), mode="r:*") as nested:
        for member in nested.getmembers():
            basename = PurePosixPath(member.name).name
            if not member.isfile() or not VECTOR_PATTERN.fullmatch(basename):
                continue
            stream = nested.extractfile(member)
            if stream is None:
                raise RuntimeError(f"Cannot read vector {member.name}")
            selected.append((basename, stream.read()))

    if not selected:
        raise RuntimeError("No official Low-PAPR .dat files were found in the nested archive.")
    if len({name for name, _ in selected}) != len(selected):
        raise RuntimeError("The nested archive contains duplicate Low-PAPR basenames.")

    output.mkdir(parents=True, exist_ok=True)
    records = []
    for name, data in sorted(selected):
        destination = output / name
        destination.write_bytes(data)
        records.append({"file": name, "bytes": len(data), "sha256": sha256_bytes(data)})

    header_record = None
    source_archive_record = None
    if source_archive is not None:
        source_archive = source_archive.resolve()
        if not source_archive.is_file():
            raise FileNotFoundError(f"srsRAN source archive not found: {source_archive}")
        source_member, header_data = _read_header_from_source(source_archive)
        header_name = PurePosixPath(HEADER_RELATIVE_PATH).name
        (output / header_name).write_bytes(header_data)
        header_record = {
            "file": header_name,
            "source_member": source_member,
            "bytes": len(header_data),
            "sha256": sha256_bytes(header_data),
        }
        source_archive_record = {
            "file": SOURCE_CANONICAL_FILE,
            "url": SOURCE_URL,
            "sha256": sha256_file(source_archive),
        }

    manifest = {
        "srsran_release": "release_25_10",
        "srsran_commit": "d2f4b70",
        "outer_archive": {"file": OUTER_CANONICAL_FILE, "url": OUTER_URL},
        "outer_sha256": outer_digest,
        "nested_member": nested_name,
        "nested_sha256": sha256_bytes(nested_data),
        "vector_count": len(records),
        "vectors": records,
        "source_archive": source_archive_record,
        "test_data_header": header_record,
    }
    manifest_path = output / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Extracted {len(records)} official Low-PAPR vectors to {output}")
    print(f"Manifest: {manifest_path}")
    return manifest_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--source-archive",
        type=Path,
        help=(
            "Optional release_25_10 source ZIP. The official Low-PAPR case "
            "header is copied into the vector directory and hashed."
        ),
    )
    parser.add_argument(
        "--skip-outer-hash-check",
        action="store_true",
        help="Allow a non-standard bundle; extracted files are still individually hashed.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        extract(
            args.archive,
            args.output,
            not args.skip_outer_hash_check,
            args.source_archive,
        )
    except (OSError, RuntimeError, tarfile.TarError, zipfile.BadZipFile) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
