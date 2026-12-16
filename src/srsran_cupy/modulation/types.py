from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum

from srsran_cupy.common.backend import xp


class ModulationScheme(IntEnum):
    PI_2_BPSK = 0
    BPSK = 1
    QPSK = 2
    QAM16 = 4
    QAM64 = 6
    QAM256 = 8

    @property
    def bits_per_symbol(self) -> int:
        if self in (ModulationScheme.PI_2_BPSK, ModulationScheme.BPSK):
            return 1
        return int(self.value)

    @property
    def label(self) -> str:
        labels = {
            ModulationScheme.PI_2_BPSK: "pi/2-BPSK",
            ModulationScheme.BPSK: "BPSK",
            ModulationScheme.QPSK: "QPSK",
            ModulationScheme.QAM16: "16QAM",
            ModulationScheme.QAM64: "64QAM",
            ModulationScheme.QAM256: "256QAM",
        }
        return labels[self]

    @classmethod
    def from_name(cls, name: str) -> ModulationScheme:
        normalized = name.strip().lower().replace("-", "").replace("_", "").replace("/", "").replace(" ", "")
        mapping = {
            "pi2bpsk": cls.PI_2_BPSK,
            "bpsk": cls.BPSK,
            "qpsk": cls.QPSK,
            "16qam": cls.QAM16,
            "qam16": cls.QAM16,
            "64qam": cls.QAM64,
            "qam64": cls.QAM64,
            "256qam": cls.QAM256,
            "qam256": cls.QAM256,
        }
        if normalized not in mapping:
            raise ValueError(f"Unsupported modulation scheme: {name}")
        return mapping[normalized]


@dataclass(frozen=True)
class LlrSpec:
    max_finite: int = 120
    min_finite: int = -120
    infinity: int = 127
    neg_infinity: int = -127
    near_zero_threshold: float = 1e-9
    bpsk_qpsk_range_limit: float = 24.0
    qam_range_limit: float = 20.0

    def range_limit_for(self, scheme: ModulationScheme) -> float:
        if scheme in (ModulationScheme.PI_2_BPSK, ModulationScheme.BPSK, ModulationScheme.QPSK):
            return self.bpsk_qpsk_range_limit
        return self.qam_range_limit


@dataclass(frozen=True)
class GoldSequenceSpec:
    nc_skip: int = 1600
    register_bits: int = 31
    state_mask: int = 0x7FFFFFFF
    max_jump_pow2: int = 24
    bits_per_thread: int = 32


@dataclass(frozen=True)
class ChannelModulationConfig:
    llr: LlrSpec = field(default_factory=LlrSpec)
    gold: GoldSequenceSpec = field(default_factory=GoldSequenceSpec)
    device_id: int = 0


@dataclass(frozen=True)
class QuantizedModulationResult:
    symbols_ci8: xp.ndarray
    scaling: float


@dataclass(frozen=True)
class HardDecisionResult:
    bits: xp.ndarray
    length_bits: int
    has_no_zeros: bool
