from srsran_cupy.common import backend
from srsran_cupy import sequences as seq

xp = backend.xp
allocation = dict(rbs=[0], symbols=[2], dmrs_type=1)
refs = seq.dmrs_generate("pdsch", slot=0, n_id=42, n_scid=0, layers=1, **allocation)
reserved = seq.sch_reserved_mask(n_rbs=1, cdm_groups_without_data=1, **allocation)
grid = xp.zeros((1, 14, 12), dtype=xp.complex64)
grid[0, 2, ~reserved[2]] = 2j
mapped = seq.map_reference(refs, grid)
assert mapped is grid
received = seq.extract_reference(refs, grid)
assert len(refs) == 6
xp.testing.assert_array_equal(refs.subcarrier, xp.arange(0, 12, 2))
xp.testing.assert_array_equal(received, refs.value)
xp.testing.assert_array_equal(grid[0, 2, 1::2], xp.full(6, 2j))
