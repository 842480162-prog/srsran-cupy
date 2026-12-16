from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import tarfile
from typing import Tuple

import numpy as np

from srsran_cupy.modulation import ModulationScheme


@dataclass(frozen=True)
class OfficialVectorCase:
    index: int
    nsymbols: int
    scheme: ModulationScheme


VECTOR_DIR = Path(__file__).resolve().parents[1] / "vectors" / "modulation"
VECTOR_ARCHIVES = {
    "modulation": VECTOR_DIR / "modulation_mapper_test_data.tar.gz",
    "demodulation": VECTOR_DIR / "demodulation_mapper_test_data.tar.gz",
}


@dataclass(frozen=True)
class OfficialVectorLayout:
    root: Path

    @property
    def modulation_dir(self) -> Path:
        return self.root / "modulation"

    @property
    def demodulation_dir(self) -> Path:
        return self.root / "demodulation"


def extract_official_vectors(root: Path) -> OfficialVectorLayout:
    for kind, archive in VECTOR_ARCHIVES.items():
        target = root / kind
        target.mkdir(parents=True, exist_ok=True)
        with tarfile.open(archive, "r:gz") as tar:
            for member in tar.getmembers():
                if member.isfile():
                    data = tar.extractfile(member).read()
                    (target / Path(member.name).name).write_bytes(data)
    return OfficialVectorLayout(root)


def official_modulation_cases() -> Tuple[OfficialVectorCase, ...]:
    return (
        OfficialVectorCase(0, 257, ModulationScheme.BPSK),
        OfficialVectorCase(1, 257, ModulationScheme.QPSK),
        OfficialVectorCase(2, 257, ModulationScheme.QAM16),
        OfficialVectorCase(3, 257, ModulationScheme.QAM64),
        OfficialVectorCase(4, 257, ModulationScheme.QAM256),
        OfficialVectorCase(5, 997, ModulationScheme.BPSK),
        OfficialVectorCase(6, 997, ModulationScheme.QPSK),
        OfficialVectorCase(7, 997, ModulationScheme.QAM16),
        OfficialVectorCase(8, 997, ModulationScheme.QAM64),
        OfficialVectorCase(9, 997, ModulationScheme.QAM256),
    )


def official_demodulation_cases() -> Tuple[OfficialVectorCase, ...]:
    return (
        OfficialVectorCase(0, 257, ModulationScheme.BPSK),
        OfficialVectorCase(1, 257, ModulationScheme.PI_2_BPSK),
        OfficialVectorCase(2, 257, ModulationScheme.QPSK),
        OfficialVectorCase(3, 257, ModulationScheme.QAM16),
        OfficialVectorCase(4, 257, ModulationScheme.QAM64),
        OfficialVectorCase(5, 257, ModulationScheme.QAM256),
        OfficialVectorCase(6, 997, ModulationScheme.BPSK),
        OfficialVectorCase(7, 997, ModulationScheme.PI_2_BPSK),
        OfficialVectorCase(8, 997, ModulationScheme.QPSK),
        OfficialVectorCase(9, 997, ModulationScheme.QAM16),
        OfficialVectorCase(10, 997, ModulationScheme.QAM64),
        OfficialVectorCase(11, 997, ModulationScheme.QAM256),
    )


def load_uint8_vector(path: Path) -> np.ndarray:
    return np.fromfile(path, dtype=np.uint8)


def load_int8_vector(path: Path) -> np.ndarray:
    return np.fromfile(path, dtype=np.int8)


def load_float32_vector(path: Path) -> np.ndarray:
    return np.fromfile(path, dtype=np.float32)


def load_complex64_vector(path: Path) -> np.ndarray:
    raw = np.fromfile(path, dtype=np.float32)
    return (raw[0::2] + 1j * raw[1::2]).astype(np.complex64)
