from functools import partial


def workloads(xp):
    import numpy as np
    from srsran_cupy.channel_coding import uci_decode, uci_encode
    rng = np.random.default_rng(7007)
    for a, e in [(11, 58), (20, 312), (360, 1200), (1013, 3000)]:
        for batch in (1, 32):
            shape = (a,) if batch == 1 else (batch, a)
            data = rng.integers(0, 2, shape, dtype=np.uint8)
            bits = xp.asarray(data)
            encoded = uci_encode(bits, e, 2)
            llr = ((1 - 2 * encoded.astype(xp.int16)) * 100).astype(xp.int8)
            decoded, valid = uci_decode(llr, a, 2)
            if not bool(xp.all(valid)) or not bool(xp.array_equal(decoded, bits)):
                raise RuntimeError(f"UCI roundtrip failed for A={a}, E={e}, batch={batch}")
            yield f"A={a}, E={e}, batch={batch}", [a, e, batch], {
                "encode": (bits, partial(uci_encode, bits, e, 2)),
                "decode": (llr, partial(uci_decode, llr, a, 2))}
