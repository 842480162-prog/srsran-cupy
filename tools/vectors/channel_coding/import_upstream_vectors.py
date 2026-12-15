"""Bundle only the relevant, unmodified srsRAN data archives and test metadata."""

import argparse
import hashlib
import shutil
import tarfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
ARCHIVE_SHA256 = "816d75db7c0d175ea906cae1c515a6ea5295d91e1db14b5285a950c452fa70b5"
UPPER = "tests/unittests/phy/upper"
ARCHIVES = {
    "short_block_encoder": f"{UPPER}/channel_coding/short",
    "short_block_detector": f"{UPPER}/channel_coding/short",
    "uci_decoder": f"{UPPER}/channel_processors/uci",
}


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="srsRAN Project release_25_10 source root")
    parser.add_argument("archive", type=Path, help="original phy_testvectors.tar")
    args = parser.parse_args()
    if digest(args.archive) != ARCHIVE_SHA256:
        parser.error("The input vector archive does not match the recorded SHA-256")
    output = ROOT / "artifacts" / "rebuild" / "channel_coding"
    output.mkdir(parents=True, exist_ok=True)
    with tarfile.open(args.archive) as outer:
        entries = {Path(entry.name).as_posix(): entry for entry in outer if entry.isfile()}
        for name, directory in ARCHIVES.items():
            base = f"{name}_test_data"
            filename = f"{base}.tar.gz"
            with outer.extractfile(entries[f"{directory}/{filename}"]) as source:
                with (output / filename).open("wb") as stream:
                    shutil.copyfileobj(source, stream)
            shutil.copyfile(args.source / directory / f"{base}.h", output / f"{base}.h")
    for name in ("crc_calculator_test.cpp", "polar/polar_interleaver_test.cpp"):
        reference = Path(name)
        shutil.copyfile(args.source / UPPER / "channel_coding" / reference, output / reference.name)
    shutil.copyfile(args.source / "LICENSE", output / "LICENSE")


if __name__ == "__main__":
    main()
