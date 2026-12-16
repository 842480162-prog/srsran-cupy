"""Explicit layer, port and RE order at the public precoder boundary."""
import pytest

from srsran_cupy import precoding
from srsran_cupy.common.backend import xp


@pytest.mark.integration
def test_complex_nondiagonal_precoder():
    word = xp.asarray([1, 2j, 3, -1j, -2, 1 + 1j], dtype=xp.complex64)
    layers = precoding.map_layers([word], num_layers=2)
    assert isinstance(layers, xp.ndarray) and layers.dtype == xp.complex64
    xp.testing.assert_array_equal(layers, xp.asarray([[1, 3, -2], [2j, -1j, 1 + 1j]]))
    weights = precoding.PrecodingWeightMatrix(2, 2, [[1, 1j], [2, -1]])
    ports = precoding.apply_precoding(layers, weights)
    assert isinstance(ports, xp.ndarray) and ports.dtype == xp.complex64
    xp.testing.assert_array_equal(ports, xp.asarray([[1 + 4j, 3 - 2j, 2j], [-1j, 4j, -1 - 3j]]))
    recovered, = precoding.demap_layers(layers, num_codewords=1, input_layout="layer_first")
    xp.testing.assert_array_equal(recovered, word)


@pytest.mark.integration
def test_precoded_ports_through_ofdm():
    from srsran_cupy.lower_phy import OfdmDemodulator, OfdmModulator, demodulate_grid, modulate_grid

    index = xp.arange(2 * 14 * 144, dtype=xp.int32)
    word = ((index % 5 - 2) + 1j * (index % 7 - 3)).astype(xp.complex64)
    layers = precoding.map_layers([word], num_layers=2)
    weights = precoding.PrecodingWeightMatrix(2, 2, [[1, 1j], [2, -1]])
    ports = precoding.apply_precoding(layers, weights)
    assert ports.shape == (2, 14 * 144)
    grid = ports.reshape(2, 14, 144)
    wave = modulate_grid(OfdmModulator(1, 12, 256), grid, slot_idx=1)
    assert isinstance(wave, xp.ndarray) and wave.shape[0] == 2 and wave.dtype == xp.complex64
    restored = demodulate_grid(OfdmDemodulator(1, 12, 256, scale=1 / 256), wave, slot_idx=1)
    assert isinstance(restored, xp.ndarray) and restored.shape == grid.shape and restored.dtype == grid.dtype
    xp.testing.assert_allclose(restored, grid, rtol=1e-5, atol=1e-5)
