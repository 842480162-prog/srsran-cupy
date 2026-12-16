"""Frozen Python contracts for srsRAN LDPC CPU and GPU backends.

The contracts deliberately avoid importing NumPy or CuPy. Backends may use
different array implementations, but must preserve the semantics documented in
``docs/modules/ldpc.md``.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, IntEnum
from typing import Any, Protocol, runtime_checkable

from ._errors import ContractError

ArrayLike = Any

FILLER_BIT = 254
LLR_UNKNOWN = 0
LLR_FINITE_MAX = 120
LLR_INFINITY = 127

VALID_LIFTING_SIZES = (
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    9,
    10,
    11,
    12,
    13,
    14,
    15,
    16,
    18,
    20,
    22,
    24,
    26,
    28,
    30,
    32,
    36,
    40,
    44,
    48,
    52,
    56,
    60,
    64,
    72,
    80,
    88,
    96,
    104,
    112,
    120,
    128,
    144,
    160,
    176,
    192,
    208,
    224,
    240,
    256,
    288,
    320,
    352,
    384,
)


class BaseGraph(IntEnum):
    """3GPP LDPC base graph selector."""

    BG1 = 1
    BG2 = 2


class ModulationScheme(str, Enum):
    """Modulation schemes that define the rate-matching interleaver order."""

    BPSK = "BPSK"
    QPSK = "QPSK"
    QAM16 = "QAM16"
    QAM64 = "QAM64"
    QAM256 = "QAM256"

    @property
    def q_m(self) -> int:
        """Return the number of coded bits per modulation symbol."""

        return {
            ModulationScheme.BPSK: 1,
            ModulationScheme.QPSK: 2,
            ModulationScheme.QAM16: 4,
            ModulationScheme.QAM64: 6,
            ModulationScheme.QAM256: 8,
        }[self]


def _normalise_base_graph(value: BaseGraph | int) -> BaseGraph:
    try:
        return BaseGraph(value)
    except (TypeError, ValueError) as exc:
        raise ContractError(f"base_graph must be BG1(1) or BG2(2), got {value!r}") from exc


def _normalise_modulation(value: ModulationScheme | str) -> ModulationScheme:
    try:
        return value if isinstance(value, ModulationScheme) else ModulationScheme(value.upper())
    except (AttributeError, TypeError, ValueError) as exc:
        choices = ", ".join(item.value for item in ModulationScheme)
        raise ContractError(f"modulation must be one of {choices}, got {value!r}") from exc


def _validate_lifting_size(value: int) -> None:
    if value not in VALID_LIFTING_SIZES:
        raise ContractError(f"unsupported LDPC lifting size Zc={value!r}")


def _validate_non_negative(name: str, value: int) -> None:
    if not isinstance(value, int) or value < 0:
        raise ContractError(f"{name} must be a non-negative integer, got {value!r}")


@dataclass(frozen=True, slots=True)
class SegmenterConfig:
    """Parameters required by transmit and receive codeblock segmentation."""

    base_graph: BaseGraph | int
    nof_ch_symbols: int
    nof_layers: int = 1
    rv: int = 0
    modulation: ModulationScheme | str = ModulationScheme.QPSK
    nref: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "base_graph", _normalise_base_graph(self.base_graph))
        object.__setattr__(self, "modulation", _normalise_modulation(self.modulation))
        if self.nof_ch_symbols <= 0:
            raise ContractError("nof_ch_symbols must be positive")
        if self.nof_layers <= 0:
            raise ContractError("nof_layers must be positive")
        if self.rv not in (0, 1, 2, 3):
            raise ContractError(f"rv must be in 0..3, got {self.rv!r}")
        _validate_non_negative("nref", self.nref)


@dataclass(frozen=True, slots=True)
class CodeBlockMetadata:
    """Metadata shared by encoding, rate matching, dematching, and decoding."""

    base_graph: BaseGraph | int
    lifting_size: int
    rv: int = 0
    modulation: ModulationScheme | str = ModulationScheme.BPSK
    nref: int = 0
    cw_length: int = 0
    full_length: int = 0
    rm_length: int = 0
    nof_filler_bits: int = 0
    cw_offset: int = 0
    nof_crc_bits: int = 16

    def __post_init__(self) -> None:
        object.__setattr__(self, "base_graph", _normalise_base_graph(self.base_graph))
        object.__setattr__(self, "modulation", _normalise_modulation(self.modulation))
        _validate_lifting_size(self.lifting_size)
        if self.rv not in (0, 1, 2, 3):
            raise ContractError(f"rv must be in 0..3, got {self.rv!r}")
        for name in (
            "nref",
            "cw_length",
            "full_length",
            "rm_length",
            "nof_filler_bits",
            "cw_offset",
            "nof_crc_bits",
        ):
            _validate_non_negative(name, getattr(self, name))
        if self.nof_crc_bits not in (0, 16, 24):
            raise ContractError("nof_crc_bits must be 0, 16, or 24")


@dataclass(frozen=True, slots=True)
class EncoderConfig:
    """LDPC encoder configuration."""

    base_graph: BaseGraph | int
    lifting_size: int
    nref: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "base_graph", _normalise_base_graph(self.base_graph))
        _validate_lifting_size(self.lifting_size)
        _validate_non_negative("nref", self.nref)


@dataclass(frozen=True, slots=True)
class DecoderConfig:
    """LDPC decoder configuration."""

    base_graph: BaseGraph | int
    lifting_size: int
    nof_filler_bits: int = 0
    nof_crc_bits: int = 16
    max_iterations: int = 6
    min_iterations: int = 1
    early_termination: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "base_graph", _normalise_base_graph(self.base_graph))
        _validate_lifting_size(self.lifting_size)
        _validate_non_negative("nof_filler_bits", self.nof_filler_bits)
        if self.nof_crc_bits not in (0, 16, 24):
            raise ContractError("nof_crc_bits must be 0, 16, or 24")
        if self.max_iterations <= 0:
            raise ContractError("max_iterations must be positive")
        if not 0 <= self.min_iterations <= self.max_iterations:
            raise ContractError("min_iterations must be in 0..max_iterations")


@dataclass(frozen=True, slots=True)
class TransmitCodeBlock:
    """One segmented transmit codeblock."""

    bits: ArrayLike
    metadata: CodeBlockMetadata


@dataclass(frozen=True, slots=True)
class SegmentationResult:
    """Transmit-side segmentation result."""

    codeblocks: tuple[TransmitCodeBlock, ...]
    tb_crc_bits: int
    zero_pad_bits: int
    segment_length: int
    cw_length: int


@dataclass(frozen=True, slots=True)
class RxCodeBlock:
    """One receive codeblock view and its metadata."""

    llrs: ArrayLike
    metadata: CodeBlockMetadata


@dataclass(frozen=True, slots=True)
class EncodedCodeBlock:
    """Full encoded codeblock before rate matching."""

    bits: ArrayLike
    metadata: CodeBlockMetadata


@dataclass(frozen=True, slots=True)
class RateMatchedCodeBlock:
    """Rate-matched codeblock and trace information."""

    bits: ArrayLike
    metadata: CodeBlockMetadata
    buffer_start_index: int


@dataclass(frozen=True, slots=True)
class DematchedCodeBlock:
    """Full-length codeblock LLRs after rate dematching."""

    llrs: ArrayLike
    metadata: CodeBlockMetadata
    combined_with_previous: bool


@dataclass(frozen=True, slots=True)
class DecodeResult:
    """LDPC decoding result, including failure and iteration semantics."""

    bits: ArrayLike
    success: bool
    converged: bool
    iterations: int
    crc_ok: bool | None = None


@runtime_checkable
class CrcAdapter(Protocol):
    """Minimal CRC adapter expected to be supplied by module 7."""

    def compute(self, bits: ArrayLike, width: int) -> ArrayLike:
        """Return unpacked CRC bits for the supplied information bits."""

    def verify(self, bits_with_crc: ArrayLike, width: int) -> bool:
        """Return whether the trailer of the supplied bit sequence is a valid CRC."""


@runtime_checkable
class ChannelCodingBackend(Protocol):
    """Backend interface shared by NumPy and pure-CuPy implementations."""

    @property
    def backend_name(self) -> str:
        """Return ``numpy`` or ``cupy``."""

    @property
    def device_name(self) -> str:
        """Return a stable CPU/GPU device description for result manifests."""

    def segment_tx(self, transport_block: ArrayLike, config: SegmenterConfig) -> SegmentationResult:
        """Segment one transport block on the transmit side."""

    def segment_rx(
        self, codeword_llrs: ArrayLike, tbs: int, config: SegmenterConfig
    ) -> tuple[RxCodeBlock, ...]:
        """Split one codeword LLR sequence into described receive codeblocks."""

    def encode(self, codeblock_bits: ArrayLike, config: EncoderConfig) -> EncodedCodeBlock:
        """LDPC-encode one codeblock."""

    def rate_match(self, encoded_bits: ArrayLike, metadata: CodeBlockMetadata) -> RateMatchedCodeBlock:
        """Apply bit selection, filler skipping, RV, and Qm interleaving."""

    def rate_dematch(
        self,
        rate_matched_llrs: ArrayLike,
        metadata: CodeBlockMetadata,
        *,
        new_data: bool = True,
    ) -> DematchedCodeBlock:
        """Recover a full codeblock and optionally combine a retransmission."""

    def decode(self, codeword_llrs: ArrayLike, config: DecoderConfig) -> DecodeResult:
        """Decode one full-length codeblock."""
