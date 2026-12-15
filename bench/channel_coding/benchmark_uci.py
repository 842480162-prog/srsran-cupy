"""Measure warmed UCI calls for one payload and a batch of equal-size payloads."""

import argparse
from srsran_cupy.common import backend
import platform
import statistics
from time import perf_counter

import numpy as np

from srsran_cupy.channel_coding import uci_decode, uci_encode


def measure(call, synchronize, warmup, repeats):
    for _ in range(warmup):
        call()
        synchronize()
    samples = []
    for _ in range(repeats):
        start = perf_counter()
        call()
        synchronize()
        samples.append((perf_counter() - start) * 1000)
    return statistics.median(samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args()
    if args.batch < 2 or min(args.warmup, args.repeats) < 1:
        parser.error("batch must be at least 2, warmup and repeats must be positive")
    xp = backend.xp
    print(f"{platform.platform()}, {platform.machine()}, Python {platform.python_version()}")
    print(f"{xp.__name__} {xp.__version__}, warmup={args.warmup}, repeats={args.repeats}")
    if xp is np:
        def synchronize():
            pass
    else:
        xp.show_config()
        synchronize = xp.cuda.get_current_stream().synchronize

    print("payload,E,Qm,batch,encode_median_ms,decode_median_ms,decode_words_per_second")
    rng = np.random.default_rng(7007)
    for a, e, qm in ((11, 58, 2), (20, 312, 2), (360, 1200, 2), (1013, 3000, 2)):
        for batch in (1, args.batch):
            shape = (a,) if batch == 1 else (batch, a)
            bits = xp.asarray(rng.integers(0, 2, shape, dtype=np.uint8))
            encoded = uci_encode(bits, e, qm)
            llr = ((1 - 2 * encoded.astype(xp.int16)) * 100).astype(xp.int8)
            decoded, valid = uci_decode(llr, a, qm)
            if not bool(xp.all(valid)) or not bool(xp.array_equal(bits, decoded)):
                raise RuntimeError(f"Benchmark roundtrip failed for A={a}, E={e}, batch={batch}")
            encode = measure(lambda: uci_encode(bits, e, qm), synchronize, args.warmup, args.repeats)
            decode = measure(lambda: uci_decode(llr, a, qm), synchronize, args.warmup, args.repeats)
            print(f"{a},{e},{qm},{batch},{encode:.4f},{decode:.4f},{batch * 1000 / decode:.1f}", flush=True)


if __name__ == "__main__":
    main()
