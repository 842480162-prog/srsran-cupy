from functools import partial


def workloads(xp):
    import numpy as np
    from srsran_cupy.lower_phy import OfdmModulator, OfdmDemodulator
    rng = np.random.default_rng(3003)
    for rb, n, vector in [(24, 512, 6), (192, 4096, 9)]:
        mod = OfdmModulator(1, rb, n, center_freq_hz=3.5e9)
        dem = OfdmDemodulator(1, rb, n, scale=1/n, center_freq_hz=3.5e9)
        shape = (mod.nsymb, mod.nsubc)
        data = (rng.standard_normal(shape) + 1j*rng.standard_normal(shape)).astype(np.complex64)
        # Match the upstream resource grid's round-to-nearest-even cbf16 storage.
        words = data.view(np.uint32)
        words[:] = (words + 0x7fff + ((words >> 16) & 1)) & 0xffff0000
        grid = xp.asarray(data)
        tx = mod.modulate_slot(grid, 0)
        rx = dem.demodulate_slot(tx, 0)
        if not bool(xp.allclose(rx, grid, atol=1e-5, rtol=1e-5)):
            raise RuntimeError(f"OFDM roundtrip failed for N={n}")
        # Keep backend-specific FFT rounding out of the timed demodulator input.
        path = f"tests/vectors/ofdm_dem/ofdm_demodulator_test_input{vector}.dat"
        waveform = xp.asarray(np.fromfile(path, dtype="<c8"))
        if waveform.shape != tx.shape:
            raise ValueError(f"Unexpected slot length in {path}")
        yield f"RB={rb}, N={n}", [rb, n], {
            "modulate": (grid, partial(mod.modulate_slot, grid, 0)),
            "demodulate": (waveform, partial(dem.demodulate_slot, waveform, 0))}
