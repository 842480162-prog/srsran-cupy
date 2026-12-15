"""Build the upstream subset and drive standalone, single-threaded C++ benchmarks."""
from concurrent.futures import ThreadPoolExecutor
import os
import hashlib
import json
from math import isfinite
from pathlib import Path
import platform
import shutil
import statistics
import subprocess
from tempfile import TemporaryDirectory

from records import fingerprint

HERE = Path(__file__).resolve().parent / "cpp"

CODING = "phy/upper/channel_coding"
SOURCES = {
    "group3": [
        "phy/lower/modulation/ofdm_modulator_impl", "phy/lower/modulation/ofdm_demodulator_impl",
        "phy/generic_functions/dft_processor_generic_impl", "phy/support/resource_grid_impl",
        "phy/support/resource_grid_writer_impl", "phy/support/resource_grid_reader_impl",
        "srsvec/sc_prod", "srsvec/prod", "srsvec/conversion",
    ],
    "group4": [
        "phy/upper/sequence_generators/pseudo_random_generator_impl",
        "phy/upper/sequence_generators/low_papr_sequence_generator_impl",
        "phy/upper/signal_processors/ssb/dmrs_pbch_processor_impl",
        "support/math_utils", "srsvec/bit", "srsvec/prod", "srsvec/sc_prod", "srsvec/conversion",
        "phy/support/resource_grid_impl", "phy/support/resource_grid_writer_impl",
        "phy/support/resource_grid_reader_impl",
    ],
    "group7": [
        "phy/upper/channel_processors/uci/uci_decoder_impl", "phy/upper/log_likelihood_ratio",
        f"{CODING}/crc_calculator_generic_impl", f"{CODING}/short/short_block_encoder_impl",
        f"{CODING}/short/short_block_detector_impl", "srsvec/compare", "srsvec/bit", "srsvec/dot_prod",
        *(f"{CODING}/polar/polar_{stage}_impl" for stage in (
            "allocator", "code", "deallocator", "decoder", "encoder", "rate_dematcher", "rate_matcher")),
    ],
}


def build(module):
    compiler = shutil.which("g++")
    if not compiler:
        raise RuntimeError("g++ not found")
    if not os.getenv("SRSRAN_UPSTREAM_ROOT"):
        raise RuntimeError("Set SRSRAN_UPSTREAM_ROOT for C++ or use --no-cpp")
    UPSTREAM = Path(os.environ["SRSRAN_UPSTREAM_ROOT"]).resolve(strict=True)
    version = subprocess.check_output([compiler, "--version"], text=True).splitlines()[0]
    machine = platform.machine()
    flags = ["-std=gnu++17", "-O3", "-DNDEBUG", "-ffunction-sections", "-fdata-sections",
             "-mcpu=native" if machine == "aarch64" else "-march=native",
             "-Iinclude", "-Ilib", "-Iexternal/fmt/include", f"-I{HERE / 'common'}"]
    sources = [UPSTREAM / f"lib/{part}.cpp" for part in SOURCES[module]]
    if module == "group4":
        flags.append("-Iexternal")
    sources.append(UPSTREAM / "external/fmt/src/format.cc")
    headers = [p for folder in ("include", "lib", "external/fmt/include")
               for p in (UPSTREAM / folder).rglob("*") if p.suffix in (".h", ".hpp", ".inl")]
    if module == "group4":
        headers.append(UPSTREAM / "external/TartanLlama/expected.hpp")
    if not headers:
        raise FileNotFoundError(f"Missing srsRAN release_25_10 headers under {UPSTREAM}")
    harness = HERE / module / "main.cpp"
    metadata = dict(release=UPSTREAM.name, compiler=version, machine=machine, flags=flags,
                    upstream_sha256=fingerprint(UPSTREAM, sources + headers)["sha256"],
                    harness=fingerprint(HERE, [harness, *(HERE / "common").glob("*.h")]),
                    sources=[str(p.relative_to(UPSTREAM)) for p in sources])
    key = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()
    cache = HERE.parents[1] / "artifacts" / ".cpp"
    cache.mkdir(parents=True, exist_ok=True)
    binary = cache / f"{module}-{key}"
    metadata.update(cache_key=key, cache_hit=binary.is_file())
    print("C++ build:", version, machine, flags, "cache_hit=", metadata["cache_hit"], flush=True)
    if not binary.is_file():
        with TemporaryDirectory(dir=cache) as temp:
            def compile_object(source):
                obj = Path(temp) / (source.name + ".o")
                subprocess.run([compiler, *flags, "-c", source, "-o", obj], cwd=UPSTREAM, check=True)
                return obj

            with ThreadPoolExecutor(max_workers=2 if machine == "aarch64" else 5) as pool:
                objects = list(pool.map(compile_object, [harness, *sources]))
            exe = Path(temp) / "bench"
            subprocess.run([compiler, *objects, "-Wl,--gc-sections", "-o", exe], check=True)
            exe.replace(binary)
    metadata["binary_sha256"] = hashlib.sha256(binary.read_bytes()).hexdigest()
    return binary, metadata


def validate_output(operation, expected, path):
    import numpy as np
    actual = np.fromfile(path, dtype=expected.dtype)
    if actual.size != expected.size:
        raise ValueError(f"{operation}: unexpected C++ output length")
    actual = actual.reshape(expected.shape)
    if operation in ("encode", "decode", "gold_bits"):
        if not np.array_equal(actual, expected):
            raise ValueError(f"{operation}: C++ and Python bits differ")
        return 0.0

    # Timing sanity check only. Demodulation writes cbf16 to the upstream grid.
    error = float(np.max(np.abs(actual - expected)))
    if operation == "pbch_generate_map":
        words = expected.view(np.uint32)
        quantized = ((words + 0x7fff + ((words >> 16) & 1)) & 0xffff0000).view(np.complex64)
        if not np.array_equal(actual, quantized):
            raise ValueError("PBCH grid differs after cbf16 quantization")
        return error
    if operation == "low_papr":
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-5, equal_nan=False)
        return error
    limit = max(1e-6, float(np.max(np.abs(expected))) *
                (1 / 128 if operation == "demodulate" else 1 / 4096))
    if not isfinite(error) or error > limit:
        raise ValueError(f"{operation}: C++ error {error} exceeds {limit}")
    return error


def run_case(binary, item, stem, args):
    import numpy as np
    data = stem.with_suffix(".bin")
    output = stem.with_suffix(".out")
    expected = np.load(stem.with_suffix(".npy"), allow_pickle=False)
    digest = hashlib.sha256(data.read_bytes()).hexdigest()
    if digest != item["input_sha256"]:
        raise ValueError(f"Input hash mismatch: {data}")
    op = item["operation"]
    command = [binary, op, data, output, *map(str, item["parameters"])]
    with subprocess.Popen(command, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        if proc.stdout.readline().strip() != "READY":
            raise RuntimeError(f"C++ preflight failed for {item['case']} {op}")
        error = validate_output(op, expected, output)
        stdout, _ = proc.communicate(f"{args.warmup} {args.repeats}\n")
        if proc.returncode:
            raise subprocess.CalledProcessError(proc.returncode, command)
    samples = [float(line) for line in stdout.splitlines()]
    if len(samples) != args.repeats or not all(isfinite(x) and x > 0 for x in samples):
        raise ValueError("Invalid C++ samples")
    implementation = {"modulate": "ofdm_slot_modulator (generic DFT)",
                      "gold_bits": "pseudo_random_generator_impl + bit_unpack (offset 7)",
                      "low_papr": "low_papr_sequence_generator_impl",
                      "pbch_generate_map": "dmrs_pbch_processor_impl + cbf16 resource grid",
                      "demodulate": "ofdm_slot_demodulator (generic DFT)",
                      "decode": "uci_decoder",
                      "encode": ("short_block_encoder" if item["parameters"][0] <= 11
                                 else "composed CRC + Polar + rate matching")}
    return dict(item, ms=statistics.median(samples), samples_ms=samples, input_sha256=digest,
                implementation=implementation[op], max_abs_error=error)


def run_cpp(result, directory, args):
    name = result["module"]
    result["backend"] = "cpp"
    baseline = "cupy" if args.backend == "cupy" else "numpy"
    reference = json.loads((directory / f"{baseline}.json").read_text(encoding="utf-8"))
    if reference["status"] != "PASS" or reference.get("backend") != baseline:
        raise ValueError(f"Cannot verify C++ without successful {baseline} reference")
    print("srsRAN release_25_10 | single thread | steady_clock | one complete batch per call")
    binary, result["build"] = build(name)
    print("Upstream source hash:", result["build"]["upstream_sha256"])
    print("C++ executable hash:", result["build"]["binary_sha256"])
    print(f"Reference: {baseline} | warmup={args.warmup} repeats={args.repeats}")
    if name == "group3":
        print("OFDM: 1 port, mu=1, normal CP, slot=0, 3.5 GHz, cbf16 grid; Python complex64")
    elif name == "group4":
        print("Gold unpacked offset 7, Low-PAPR M=144, PBCH clear + generate + map to cbf16 grid")
    else:
        print("UCI: QPSK, sequential batch; long payload encoder assembled from upstream components")
    result["reference"] = baseline
    result["timings"] = []
    for i, item in enumerate(reference["timings"]):
        timing = run_case(binary, item, directory / ".inputs" / str(i), args)
        result["timings"].append(timing)
        print(f"{item['case']} {item['operation']} [{timing['implementation']}] "
              f"check=PASS error={timing['max_abs_error']:.3g} median={timing['ms']:.6f} ms")
    result["status"] = "PASS"
