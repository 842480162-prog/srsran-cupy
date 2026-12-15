from functools import partial


def workloads(xp):
    import numpy as np
    from srsran_cupy import sequences as seq
    device = "gpu" if xp.__name__ == "cupy" else "cpu"
    gold = seq.gold_bits
    xor = seq.gold_xor
    low = seq.low_papr_generate
    generate = seq.dmrs_generate
    scatter = seq.map_reference
    gather = seq.extract_reference
    message = xp.asarray(np.random.default_rng(4004).integers(2, size=768, dtype=np.uint8))
    xp.testing.assert_array_equal(xor(xor(message, 42, 7), 42, 7), message)
    for batch in (1, 32, 128, 1024):
        i = np.arange(batch, dtype=np.int64)
        seeds = ((i * 1103515245 + 12345) & 0x7fffffff).astype(np.uint32)
        params = np.stack((i % 30, i % 2, i % 8, np.full_like(i, 8)))
        # Both public APIs accept host parameters, as in the member benchmark.
        for name, n, data, call, reference in (
            ("gold_bits", 768, seeds, partial(gold, seeds, 768, 7), partial(seq.gold_bits_cpu, seeds, 768, 7)),
            ("low_papr", 144, params, partial(low, *params, 144), partial(seq.low_papr_generate_cpu, *params, 144))
        ):
            out = call()
            if not isinstance(out, xp.ndarray) or out.shape != (batch, n):
                raise ValueError(f"Wrong {name} output")
            host = out.get() if device == "gpu" else out
            if name == "gold_bits":
                np.testing.assert_array_equal(host, reference())
            else:
                np.testing.assert_allclose(host, reference(), rtol=0, atol=1e-5)
            yield f"B={batch}, N={n}", [batch, n], {name: (xp.asarray(data), call)}

    config = np.array([42, 1, 4], dtype=np.uint32)
    options = dict(zip(("phys_cell_id", "ssb_idx", "l_max"), map(int, config)))
    def map_pbch():
        return scatter(generate("pbch", **options), xp.zeros((1, 4, 240), dtype=xp.complex64))

    grid = map_pbch()
    refs = generate("pbch", **options)
    xp.testing.assert_array_equal(gather(refs, grid), refs.value)
    expected = seq.map_reference_cpu(seq.dmrs_generate_cpu("pbch", **options),
                                     np.zeros((1, 4, 240), dtype=np.complex64))
    xp.testing.assert_array_equal(grid, xp.asarray(expected))
    yield "PBCH PCI=42 SSB=1 Lmax=4", [1, 240], {"pbch_generate_map": (xp.asarray(config), map_pbch)}
