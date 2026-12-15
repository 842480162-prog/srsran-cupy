import numpy as np

from srsran_cupy import sequences as seq
from srsran_cupy.common import backend
from .test_gold import official_reference_gold
from .test_low_papr import _reference_long


def test_offset_and_batch():
    xp = backend.xp
    expected = official_reference_gold(0x1ACE1, 255, offset=7)
    for seed, shape in [(0x1ACE1, (255,)), ([0x1ACE1], (1, 255))]:
        bits = seq.gold_bits(seed, 255, offset=7)
        assert isinstance(bits, xp.ndarray) and bits.dtype == xp.uint8 and bits.shape == shape
        np.testing.assert_array_equal(backend.to_host(bits), expected.reshape(shape))
        xp.testing.assert_array_equal(seq.gold_xor(bits, seed, 7), xp.zeros_like(bits))


def test_low_papr():
    x = seq.low_papr_generate(5, 1, 2, 8, 48)
    assert isinstance(x, backend.xp.ndarray) and x.dtype == np.complex64 and x.shape == (48,)
    np.testing.assert_allclose(backend.to_host(x), _reference_long(5, 1, 2, 8, 48), rtol=0, atol=2e-6)


def test_one_rb():
    xp = backend.xp
    allocation = dict(rbs=[0], symbols=[2], dmrs_type=1)
    refs = seq.dmrs_generate("pdsch", slot=0, n_id=42, n_scid=0, layers=1, **allocation)
    reserved = seq.sch_reserved_mask(n_rbs=1, cdm_groups_without_data=1, **allocation)
    assert isinstance(reserved, xp.ndarray) and reserved.dtype == xp.bool_
    grid = xp.zeros((1, 14, 12), dtype=xp.complex64)
    grid[0, 2, ~reserved[2]] = 2j
    assert seq.map_reference(refs, grid) is grid
    assert len(refs) == 6
    xp.testing.assert_array_equal(refs.subcarrier, xp.arange(0, 12, 2))
    xp.testing.assert_array_equal(seq.extract_reference(refs, grid), refs.value)
    xp.testing.assert_array_equal(grid[0, 2, 1::2], xp.full(6, 2j))
