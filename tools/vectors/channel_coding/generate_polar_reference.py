"""Compile the fixed-version upstream Polar sources and regenerate the JSON fixture."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path


POLAR = Path("lib/phy/upper/channel_coding/polar")
COMPONENTS = ("allocator", "code", "deallocator", "decoder", "encoder", "rate_dematcher", "rate_matcher")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="srsRAN_Project-release_25_10 source directory")
    parser.add_argument("--cxx", default="g++")
    parser.add_argument("--mingw-quick-exit", action="store_true", help="compatibility with old MSVCRT MinGW")
    parser.add_argument("--temp-dir", type=Path, help="ASCII path if using an older Windows compiler")
    here = Path(__file__).resolve().parent
    parser.add_argument("--output", type=Path, default=here.parents[2] / "artifacts/rebuild/channel_coding/polar_release_25_10.json")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="group7-polar-", dir=args.temp_dir) as build:
        build = Path(build).resolve()
        harness = build / "polar_reference.cpp"
        harness.write_bytes((here / harness.name).read_bytes())
        executable = build / "polar_reference.exe"
        compiler = [args.cxx, "-std=gnu++17", "-O2", "-DASSERTS_ENABLED", "-DNOMINMAX"]
        if args.mingw_quick_exit:
            shim = build / "mingw_quick_exit.h"
            shim.write_text(
                "#include <cstdlib>\n"
                "namespace std { [[noreturn]] inline void quick_exit(int status) noexcept { ::_Exit(status); } }\n",
                encoding="ascii",
            )
            compiler.extend(("-include", str(shim)))
        subprocess.run(
            compiler + [
                "-ffunction-sections", "-fdata-sections", "-Wl,--gc-sections",
                "-Iinclude", "-Iexternal/fmt/include", f"-I{POLAR.as_posix()}",
                "-Ilib/phy/upper/channel_coding", str(harness),
                *(str(POLAR / f"polar_{component}_impl.cpp") for component in COMPONENTS),
                "lib/phy/upper/channel_coding/crc_calculator_generic_impl.cpp",
                "lib/phy/upper/log_likelihood_ratio.cpp", "lib/srsvec/compare.cpp",
                "external/fmt/src/format.cc",
                "-o", str(executable),
            ],
            cwd=args.source.resolve(),
            check=True,
        )
        generated = subprocess.check_output([str(executable)], cwd=build)
        json.loads(generated)
        args.output.write_bytes(generated.replace(b"\r\n", b"\n"))


if __name__ == "__main__":
    main()
