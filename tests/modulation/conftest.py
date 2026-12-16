from __future__ import annotations

import pytest

from srsran_cupy.modulation import (
    DemodulationMapper,
    Descrambler,
    EvmCalculator,
    GoldSequenceGenerator,
    ModulationMapper,
    Scrambler,
)

from .vector_io import OfficialVectorLayout, extract_official_vectors


@pytest.fixture(scope="session")
def vector_layout(tmp_path_factory) -> OfficialVectorLayout:
    return extract_official_vectors(tmp_path_factory.mktemp("modulation_vectors"))


@pytest.fixture(scope="session")
def modulation_mapper() -> ModulationMapper:
    return ModulationMapper()


@pytest.fixture(scope="session")
def demodulation_mapper() -> DemodulationMapper:
    return DemodulationMapper()


@pytest.fixture(scope="session")
def evm_calculator() -> EvmCalculator:
    return EvmCalculator()


@pytest.fixture(scope="session")
def gold_generator() -> GoldSequenceGenerator:
    return GoldSequenceGenerator()


@pytest.fixture(scope="session")
def scrambler() -> Scrambler:
    return Scrambler()


@pytest.fixture(scope="session")
def descrambler() -> Descrambler:
    return Descrambler()
