import pytest

from srsran_cupy.common.backend import xp
from srsran_cupy.lower_phy import OfdmModulator, OfdmDemodulator, modulate_grid, demodulate_grid


@pytest.mark.parametrize("ports", (1, 2))
def test_ports(ports):
    mod = OfdmModulator(1, 12, 256)
    dem = OfdmDemodulator(1, 12, 256, scale=1 / 256)
    grid = xp.zeros((ports, 14, 144), dtype=xp.complex64)
    grid[:, 2, 13] = xp.arange(1, ports + 1) * 1j
    samples = modulate_grid(mod, grid, 1)
    assert isinstance(samples, xp.ndarray) and samples.dtype == xp.complex64
    assert samples.shape == (ports, mod.get_slot_size(1))
    for port in range(ports):
        xp.testing.assert_allclose(samples[port], mod.modulate_slot(grid[port], 1), rtol=1e-5, atol=1e-5)
    restored = demodulate_grid(dem, samples, 1)
    assert restored.shape == grid.shape and restored.dtype == grid.dtype
    xp.testing.assert_allclose(restored, grid, rtol=1e-5, atol=1e-5)
    with pytest.raises(ValueError):
        modulate_grid(mod, grid[0], 1)
