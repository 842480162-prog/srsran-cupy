"""Rebuild the five official DM-RS data sets from pinned srsRAN archives.

Keep upstream headers and binary records byte for byte. Only regular files
listed by the corresponding release test header are written to disk.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import tarfile
import zipfile


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUTPUT = ROOT / "artifacts" / "rebuild" / "sequences" / "dmrs"
TAR_SHA256 = "816d75db7c0d175ea906cae1c515a6ea5295d91e1db14b5285a950c452fa70b5"
ZIP_SHA256 = "621e4a3fe562208c11eb431a946737483cc95ebe2c75c795271f26d3a3818aba"
BASE = "tests/unittests/phy/upper/signal_processors"
# channel -> source subdirectory, test executable stem, number of cases
DATASETS = {
    "pbch": ("ssb", "dmrs_pbch_processor_test", 38),
    "pdcch": ("pdcch", "dmrs_pdcch_processor_test", 60),
    "pdsch": ("pdsch", "dmrs_pdsch_processor_test", 192),
    "pusch": ("pusch", "dmrs_pusch_estimator_test", 144),
    "pucch": ("pucch", "dmrs_pucch_estimator_test", 24),
}


def check_digest(path: Path, expected: str) -> None:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {path}: {digest.hexdigest()} != {expected}")


def record(channel: str, name: str, payload: bytes) -> dict:
    return {"channel": channel, "file": name, "bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest()}


def extract(archive: Path, source_archive: Path, output: Path = DEFAULT_OUTPUT) -> Path:
    check_digest(archive, TAR_SHA256)
    check_digest(source_archive, ZIP_SHA256)
    headers, nested_archives, vectors = [], [], []
    output.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(source_archive) as source, tarfile.open(archive, "r:") as outer:
        for channel, (directory, stem, count) in DATASETS.items():
            base = f"{BASE}/{directory}/{stem}_data"
            header = source.read("srsRAN_Project-release_25_10/" + base + ".h")
            names = re.findall(r'"test_data/(' + stem + r'_(?:input|output)\d+\.dat)"',
                               header.decode("utf-8"))
            if len(names) != count or len(set(names)) != count:
                raise ValueError(f"Unexpected case list in {base}.h")
            nested = outer.extractfile("./" + base + ".tar.gz").read()
            nested_archives.append(record(channel, base + ".tar.gz", nested))
            files = {}
            with tarfile.open(fileobj=io.BytesIO(nested), mode="r:gz") as data:
                for member in data:
                    name = PurePosixPath(member.name).name
                    if member.isfile() and name.endswith(".dat"):
                        if name in files:
                            raise ValueError(f"Duplicate {name}")
                        files[name] = data.extractfile(member).read()
            if set(names) != set(files):
                raise ValueError(f"Vector list disagrees with {base}.h")
            header_name = stem + "_data.h"
            (output / header_name).write_bytes(header)
            headers.append({**record(channel, header_name, header), "source_member": base + ".h"})
            for name in names:
                (output / name).write_bytes(files[name])
                vectors.append(record(channel, name, files[name]))
            print(f"{channel.upper()}: {count} original .dat files")
    manifest = {
        "srsran_release": "release_25_10", "srsran_commit": "d2f4b70",
        "outer_sha256": TAR_SHA256, "source_sha256": ZIP_SHA256,
        "nested_archives": nested_archives, "headers": headers,
        "vector_count": len(vectors), "vectors": vectors,
    }
    path = output / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True, help="Official phy_testvectors.tar")
    parser.add_argument("--source-archive", type=Path, required=True, help="release_25_10 source ZIP")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    print(extract(args.archive, args.source_archive, args.output))
