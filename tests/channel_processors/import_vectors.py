"""从已下载的上游 PHY tar 和同版头文件导入处理器向量。"""

import argparse
import hashlib
import json
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VECTORS = ROOT / "tests/vectors"
TAR_SHA = "816d75db7c0d175ea906cae1c515a6ea5295d91e1db14b5285a950c452fa70b5"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument(
        "headers", type=Path, help="directory containing both *_processor_test_data.h"
    )
    args = parser.parse_args()
    if digest(args.archive.read_bytes()) != TAR_SHA:
        raise ValueError("release_25_10 PHY archive SHA-256 mismatch")
    records = []
    base = VECTORS / "channel_processors"
    base.mkdir(exist_ok=True)
    with tarfile.open(args.archive) as archive:
        for d in ("pdsch", "pusch"):
            prefix = f"tests/unittests/phy/upper/channel_processors/{d}/{d}_processor_test_data"
            for ext in (".h", ".tar.gz"):
                source = prefix + ext
                path = base / Path(source).name
                data = (
                    (args.headers / path.name).read_bytes()
                    if ext == ".h"
                    else archive.extractfile("./" + source).read()
                )
                path.write_bytes(data)
                records.append(
                    dict(
                        original=source,
                        path=path.relative_to(ROOT).as_posix(),
                        bytes=len(data),
                        sha256=digest(data),
                    )
                )
    meta = dict(
        upstream="srsRAN Project release_25_10",
        license="AGPL-3.0-or-later (see LICENSE)",
        archive_sha256=TAR_SHA,
        files=records,
    )
    (VECTORS / "channel_processors.json").write_bytes((json.dumps(meta, indent=2) + "\n").encode())


if __name__ == "__main__":
    main()
