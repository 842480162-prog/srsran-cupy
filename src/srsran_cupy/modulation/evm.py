from __future__ import annotations

from srsran_cupy.common.backend import xp

from .llr_tools import hard_decision
from .modulation import ModulationMapper
from .types import ChannelModulationConfig, ModulationScheme


class EvmCalculator:
    def __init__(
        self,
        modulator: ModulationMapper | None = None,
        config: ChannelModulationConfig | None = None,
    ) -> None:
        self._modulator = modulator if modulator is not None else ModulationMapper(config=config)

    def calculate(
        self,
        soft_bits: xp.ndarray,
        symbols: xp.ndarray,
        scheme: ModulationScheme,
    ) -> float:
        soft_arr = xp.asarray(soft_bits, dtype=xp.int8).ravel()
        sym_arr = xp.asarray(symbols, dtype=xp.complex64).ravel()
        nof_symbols = int(sym_arr.size)
        expected_bits = nof_symbols * scheme.bits_per_symbol

        if int(soft_arr.size) != expected_bits:
            raise ValueError(
                f"Soft bit length {int(soft_arr.size)} does not match {nof_symbols} symbols * {scheme.bits_per_symbol}."
            )

        if nof_symbols == 0:
            return 0.0

        decision = hard_decision(soft_arr, packed=False)
        remodulated = self._modulator.modulate(decision.bits, scheme)
        return self.calculate_against_reference(sym_arr, remodulated)

    def calculate_against_reference(
        self,
        rx_symbols: xp.ndarray,
        ref_symbols: xp.ndarray,
    ) -> float:
        rx = xp.asarray(rx_symbols, dtype=xp.complex64).ravel()
        ref = xp.asarray(ref_symbols, dtype=xp.complex64).ravel()

        if int(rx.size) != int(ref.size):
            raise ValueError(
                f"Symbol length mismatch: rx_symbols has {int(rx.size)}, ref_symbols has {int(ref.size)}."
            )

        if int(rx.size) == 0:
            return 0.0

        diff = rx - ref
        err_power = diff.real * diff.real + diff.imag * diff.imag
        mean_power = xp.mean(err_power, dtype=xp.float64)
        return float(xp.sqrt(mean_power).item())
