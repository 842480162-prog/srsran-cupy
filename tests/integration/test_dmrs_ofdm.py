"""Verify the port, symbol and subcarrier axes through both public packages."""
import pytest

from srsran_cupy import sequences
from srsran_cupy.common.backend import xp
from srsran_cupy.lower_phy import OfdmDemodulator, OfdmModulator, demodulate_grid, modulate_grid


@pytest.mark.integration
def test_pdsch_dmrs_ofdm_roundtrip():
    refs = sequences.dmrs_generate("pdsch", slot=1, n_id=42, n_scid=0, layers=1,
                                   rbs=[0, 11], symbols=[2, 10], dmrs_type=1)
    grid = xp.zeros((1, 14, 144), dtype=xp.complex64)
    assert len(refs) == 24 and isinstance(refs.value, xp.ndarray)
    sequences.map_reference(refs, grid)
    samples = modulate_grid(OfdmModulator(1, 12, 256), grid, slot_idx=1)
    restored = demodulate_grid(OfdmDemodulator(1, 12, 256, scale=1 / 256), samples, slot_idx=1)
    assert isinstance(restored, xp.ndarray) and restored.dtype == xp.complex64
    assert restored.shape == grid.shape
    xp.testing.assert_allclose(restored, grid, rtol=1e-5, atol=1e-5)
    pilots = sequences.extract_reference(refs, restored)
    xp.testing.assert_allclose(pilots, refs.value, rtol=1e-5, atol=1e-5)
