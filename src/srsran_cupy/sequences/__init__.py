"""Group 4 sequence generators, selected by the common backend."""
from srsran_cupy.common import backend
from .gold import gold_bits_cpu, gold_bits_gpu, gold_xor_cpu, gold_xor_gpu
from .low_papr import (
    SUPPORTED_SEQUENCE_SIZES, low_papr_generate_cpu, low_papr_generate_gpu,
)
from .dmrs import (
    dmrs_generate_cpu, dmrs_generate_gpu, sch_reserved_mask_cpu, sch_reserved_mask_gpu,
)
from .grid import (
    ReferenceSignals, map_reference_cpu, map_reference_gpu,
    extract_reference_cpu, extract_reference_gpu,
)

__all__ = [
    "ReferenceSignals", "SUPPORTED_SEQUENCE_SIZES", "gold_bits", "gold_xor",
    "low_papr_generate", "dmrs_generate", "sch_reserved_mask",
    "map_reference", "extract_reference",
]


def gold_bits(c_init, length, offset=0):
    generate = gold_bits_gpu if backend.GPU else gold_bits_cpu
    return generate(c_init, length, offset=offset)


def low_papr_generate(u, v, n_cs, n_cs_max, m_zc):
    generate = low_papr_generate_gpu if backend.GPU else low_papr_generate_cpu
    return generate(u, v, n_cs, n_cs_max, m_zc)


def dmrs_generate(channel, **config):
    generate = dmrs_generate_gpu if backend.GPU else dmrs_generate_cpu
    return generate(channel, **config)


def sch_reserved_mask(**config):
    reserve = sch_reserved_mask_gpu if backend.GPU else sch_reserved_mask_cpu
    return reserve(**config)


def map_reference(refs, grid, *, overwrite=False):
    scatter = map_reference_gpu if backend.GPU else map_reference_cpu
    return scatter(refs, grid, overwrite=overwrite)


def extract_reference(refs, grid):
    gather = extract_reference_gpu if backend.GPU else extract_reference_cpu
    return gather(refs, grid)


def gold_xor(data, c_init, offset=0):
    apply = gold_xor_gpu if backend.GPU else gold_xor_cpu
    return apply(data, c_init, offset=offset)
