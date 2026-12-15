"""5G NR channel coding for the shared array backend."""

from .crc import crc_append, crc_bits, crc_check, crc_remainder
from .polar import (
    polar_allocate,
    polar_decode,
    polar_decode_allocated,
    polar_deallocate,
    polar_encode_allocated,
    polar_interleave,
    polar_rate_dematch,
    polar_rate_match,
)
from .short_block import short_block_detect, short_block_encode
from .uci import uci_decode, uci_encode

__all__ = [
    "crc_append",
    "crc_bits",
    "crc_check",
    "crc_remainder",
    "polar_allocate",
    "polar_decode",
    "polar_decode_allocated",
    "polar_deallocate",
    "polar_encode_allocated",
    "polar_interleave",
    "polar_rate_dematch",
    "polar_rate_match",
    "short_block_detect",
    "short_block_encode",
    "uci_decode",
    "uci_encode",
]
