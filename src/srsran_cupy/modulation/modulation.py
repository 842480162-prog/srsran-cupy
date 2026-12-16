from __future__ import annotations

from dataclasses import dataclass
import math

from srsran_cupy.common.backend import xp
import numpy as np

from .bit_tools import BitBuffer, bits_to_uint
from .types import ChannelModulationConfig, ModulationScheme, QuantizedModulationResult


@dataclass(frozen=True)
class ModulationTable:
    cf_table: xp.ndarray
    ci8_table: xp.ndarray
    scaling: float


class ModulationMapper:
    def __init__(self, config: ChannelModulationConfig | None = None) -> None:
        self._config = config if config is not None else ChannelModulationConfig()
        self._tables: dict[ModulationScheme, ModulationTable] = self._build_all_tables()

    def _build_all_tables(self) -> dict[ModulationScheme, ModulationTable]:
        sqrt_half = np.float32(1.0 / math.sqrt(2.0))

        bpsk_ci8 = np.array([[1, 1], [-1, -1]], dtype=np.int8)
        bpsk_cf = np.empty(2, dtype=np.complex64)
        bpsk_cf.real = bpsk_ci8[:, 0].astype(np.float32) * sqrt_half
        bpsk_cf.imag = bpsk_ci8[:, 1].astype(np.float32) * sqrt_half

        pi_2_ci8 = np.array([[1, 1], [-1, -1], [-1, 1], [1, -1]], dtype=np.int8)
        pi_2_cf = np.empty(4, dtype=np.complex64)
        pi_2_cf.real = pi_2_ci8[:, 0].astype(np.float32) * sqrt_half
        pi_2_cf.imag = pi_2_ci8[:, 1].astype(np.float32) * sqrt_half

        tables: dict[ModulationScheme, ModulationTable] = {
            ModulationScheme.PI_2_BPSK: ModulationTable(
                cf_table=xp.asarray(pi_2_cf),
                ci8_table=xp.asarray(pi_2_ci8),
                scaling=float(sqrt_half),
            ),
            ModulationScheme.BPSK: ModulationTable(
                cf_table=xp.asarray(bpsk_cf),
                ci8_table=xp.asarray(bpsk_ci8),
                scaling=float(sqrt_half),
            ),
        }

        for scheme in (
            ModulationScheme.QPSK,
            ModulationScheme.QAM16,
            ModulationScheme.QAM64,
            ModulationScheme.QAM256,
        ):
            tables[scheme] = self._build_qam_table(scheme.bits_per_symbol)

        return tables

    def _build_qam_table(self, bits_per_symbol: int) -> ModulationTable:
        table_size = 1 << bits_per_symbol
        indices = np.arange(table_size, dtype=np.uint32)
        real = np.zeros(table_size, dtype=np.float32)
        imag = np.zeros(table_size, dtype=np.float32)
        offset = np.float32(-1.0)

        for bit_pair in range(bits_per_symbol // 2):
            real = real + offset
            imag = imag + offset
            offset = np.float32(offset * np.float32(2.0))
            real_mask = (indices & np.uint32(1 << (2 * bit_pair + 1))) != 0
            imag_mask = (indices & np.uint32(1 << (2 * bit_pair))) != 0
            real = np.where(real_mask, real, -real)
            imag = np.where(imag_mask, imag, -imag)

        avg_power = np.float32(np.mean(real * real + imag * imag, dtype=np.float32))
        scaling = np.float32(np.sqrt(np.float32(1.0) / avg_power))

        ci8_host = np.stack([real.astype(np.int8), imag.astype(np.int8)], axis=1)
        cf_host = np.empty(table_size, dtype=np.complex64)
        cf_host.real = real * scaling
        cf_host.imag = imag * scaling

        return ModulationTable(
            cf_table=xp.asarray(cf_host),
            ci8_table=xp.asarray(ci8_host),
            scaling=float(scaling),
        )

    def _prepare_indices(self, bits: xp.ndarray | BitBuffer, scheme: ModulationScheme) -> tuple[xp.ndarray, int]:
        if isinstance(bits, BitBuffer):
            unpacked = bits.to_unpacked()
        else:
            unpacked = xp.asarray(bits, dtype=xp.uint8).ravel()

        nof_bits = int(unpacked.size)
        bits_per_symbol = scheme.bits_per_symbol
        if nof_bits % bits_per_symbol != 0:
            raise ValueError(
                f"Input bit length {nof_bits} is not a multiple of bits_per_symbol {bits_per_symbol} for {scheme.label}."
            )

        nof_symbols = nof_bits // bits_per_symbol
        if nof_symbols == 0:
            return xp.empty(0, dtype=xp.int32), 0

        if scheme == ModulationScheme.PI_2_BPSK:
            bit_vals = unpacked.astype(xp.int32) & xp.int32(1)
            parity = xp.arange(nof_symbols, dtype=xp.int32) & xp.int32(1)
            return (parity << xp.int32(1)) | bit_vals, nof_symbols

        if scheme == ModulationScheme.BPSK:
            return unpacked.astype(xp.int32) & xp.int32(1), nof_symbols

        return bits_to_uint(unpacked, bits_per_symbol).astype(xp.int32), nof_symbols

    def modulate(self, bits: xp.ndarray | BitBuffer, scheme: ModulationScheme) -> xp.ndarray:
        indices, nof_symbols = self._prepare_indices(bits, scheme)
        if nof_symbols == 0:
            return xp.empty(0, dtype=xp.complex64)
        table = self._tables[scheme]
        return table.cf_table[indices]

    def modulate_ci8(self, bits: xp.ndarray | BitBuffer, scheme: ModulationScheme) -> QuantizedModulationResult:
        indices, nof_symbols = self._prepare_indices(bits, scheme)
        table = self._tables[scheme]
        if nof_symbols == 0:
            return QuantizedModulationResult(
                symbols_ci8=xp.empty((0, 2), dtype=xp.int8),
                scaling=table.scaling,
            )
        return QuantizedModulationResult(
            symbols_ci8=table.ci8_table[indices],
            scaling=table.scaling,
        )

    def get_constellation(self, scheme: ModulationScheme) -> xp.ndarray:
        table = self._tables[scheme]
        if scheme == ModulationScheme.PI_2_BPSK:
            return table.cf_table[:2].copy()
        return table.cf_table.copy()

    def get_pi_2_bpsk_constellations(self) -> tuple[xp.ndarray, xp.ndarray]:
        table = self._tables[ModulationScheme.PI_2_BPSK]
        return table.cf_table[:2].copy(), table.cf_table[2:4].copy()

    def get_ci8_constellation(self, scheme: ModulationScheme) -> xp.ndarray:
        table = self._tables[scheme]
        if scheme == ModulationScheme.PI_2_BPSK:
            return table.ci8_table[:2].copy()
        return table.ci8_table.copy()

    def get_scaling(self, scheme: ModulationScheme) -> float:
        return self._tables[scheme].scaling
