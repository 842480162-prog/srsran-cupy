# -*- coding: utf-8 -*-
"""
Precoding Weight Matrix & Precoding Configuration (NumPy / CuPy).

Reference C++ sources (srsRAN_Project release_25_10, AGPL-3.0-or-later):
- include/srsran/ran/precoding/precoding_weight_matrix.h
- include/srsran/phy/support/precoding_configuration.h
- include/srsran/adt/tensor.h

Orientation contract (RFC 0001):
- `self.data` has logical and storage shape `(nof_layers, nof_ports)`, dtype `complex64`.
- `self.data[i_layer, i_port]` matches C++ `get_coefficient(i_layer, i_port)`.
- C++ flat initializer lists use column-major (Fortran) order `[P0_L0, P0_L1, ..., P1_L0, ...]`,
  imported via `from_cpp_flat_list(..., order="F")`.
- Precoding uses `Y[p, r] = sum_l W[l, p] * X[l, r]` via plain transpose `to_port_by_layer()` (no conjugate).
"""

from enum import IntEnum
from typing import Any, Iterable, List, Optional
import numpy as np

from srsran_cupy.common.backend import to_host, xp

from .precoding_constants import (
    MAX_NOF_LAYERS,
    MAX_NOF_PORTS,
    MAX_NOF_PRBS,
    MAX_NOF_PRG,
    MIN_PRG_SIZE,
)


class PrecodingWeightMatrixDims(IntEnum):
    """Dimension indices matching srsran::precoding_weight_matrix::dims."""

    LAYER = 0
    PORT = 1
    ALL = 2


class PrecodingWeightMatrix:
    """Backend-resident precoding weight matrix of shape (nof_layers, nof_ports), dtype complex64."""

    def __init__(
        self,
        nof_layers: int = 0,
        nof_ports: int = 0,
        weights: Optional[Any] = None,
    ) -> None:
        if nof_layers < 0 or nof_ports < 0:
            raise ValueError("Dimensions must be non-negative, got ({}, {})".format(nof_layers, nof_ports))
        if nof_layers > MAX_NOF_LAYERS:
            raise ValueError(
                "Number of layers ({}) exceeds maximum ({})".format(nof_layers, MAX_NOF_LAYERS)
            )
        if nof_ports > MAX_NOF_PORTS:
            raise ValueError(
                "Number of ports ({}) exceeds maximum ({})".format(nof_ports, MAX_NOF_PORTS)
            )

        self.nof_layers = int(nof_layers)
        self.nof_ports = int(nof_ports)

        if weights is None:
            self.data = xp.zeros((self.nof_layers, self.nof_ports), dtype=xp.complex64)
        else:
            arr = xp.asarray(weights, dtype=xp.complex64)
            if arr.shape != (self.nof_layers, self.nof_ports):
                raise ValueError(
                    "Weight matrix shape {} does not match expected ({}, {})".format(
                        arr.shape, self.nof_layers, self.nof_ports
                    )
                )
            self.data = xp.ascontiguousarray(arr, dtype=xp.complex64)

    @classmethod
    def from_cpp_flat_list(
        cls,
        weights: Iterable[complex],
        nof_layers: int,
        nof_ports: int,
    ) -> "PrecodingWeightMatrix":
        """Construct from a flat srsRAN C++ initializer list (Fortran/port-major order)."""
        host_arr = np.asarray(list(weights), dtype=np.complex64)
        if host_arr.size != nof_layers * nof_ports:
            raise ValueError(
                "Number of weights ({}) does not match {} x {}".format(host_arr.size, nof_layers, nof_ports)
            )
        reshaped = np.ascontiguousarray(host_arr.reshape((nof_layers, nof_ports), order="F"))
        return cls(nof_layers, nof_ports, xp.asarray(reshaped, dtype=xp.complex64))

    @classmethod
    def from_row_major_list(
        cls,
        weights: Iterable[complex],
        nof_layers: int,
        nof_ports: int,
    ) -> "PrecodingWeightMatrix":
        """Construct from a row-major (layer-major) flat list `[L0_P0, L0_P1, ..., L1_P0, ...]`."""
        arr = xp.asarray(list(weights), dtype=xp.complex64)
        if arr.size != nof_layers * nof_ports:
            raise ValueError(
                "Number of weights ({}) does not match {} x {}".format(arr.size, nof_layers, nof_ports)
            )
        return cls(nof_layers, nof_ports, arr.reshape((nof_layers, nof_ports)))

    def get_nof_layers(self) -> int:
        return self.nof_layers

    def get_nof_ports(self) -> int:
        return self.nof_ports

    def get_port_coefficients(self, i_port: int) -> Any:
        """Return 1D view of shape (nof_layers,) for transmit port `i_port`."""
        if not (0 <= i_port < self.nof_ports):
            raise IndexError("Port index {} out of range [0, {})".format(i_port, self.nof_ports))
        return self.data[:, i_port]

    def get_coefficient(self, i_layer: int, i_port: int) -> complex:
        """Return scalar complex coefficient at (i_layer, i_port)."""
        if not (0 <= i_layer < self.nof_layers):
            raise IndexError("Layer index {} out of range [0, {})".format(i_layer, self.nof_layers))
        if not (0 <= i_port < self.nof_ports):
            raise IndexError("Port index {} out of range [0, {})".format(i_port, self.nof_ports))
        return complex(np.asarray(to_host(self.data[i_layer, i_port])).item())

    def set_coefficient(self, coefficient: complex, i_layer: int, i_port: int) -> None:
        if not (0 <= i_layer < self.nof_layers):
            raise IndexError("Layer index {} out of range [0, {})".format(i_layer, self.nof_layers))
        if not (0 <= i_port < self.nof_ports):
            raise IndexError("Port index {} out of range [0, {})".format(i_port, self.nof_ports))
        self.data[i_layer, i_port] = np.complex64(coefficient)

    def to_layer_by_port(self) -> Any:
        """Return array of shape (nof_layers, nof_ports)."""
        return self.data

    def to_port_by_layer(self) -> Any:
        """Return array of shape (nof_ports, nof_layers) for Y = W_pl @ X_lr (no conjugate)."""
        return self.data.T

    def scale(self, factor: float) -> "PrecodingWeightMatrix":
        """In-place real scaling matching `operator*=(float scale)`."""
        self.data *= xp.float32(factor)
        return self

    def __imul__(self, factor: float) -> "PrecodingWeightMatrix":
        return self.scale(factor)

    def total_power(self) -> float:
        """Compute Frobenius norm squared sum_{l,p} |W[l, p]|^2."""
        if self.data.size == 0:
            return 0.0
        val = xp.sum(xp.real(self.data) ** 2 + xp.imag(self.data) ** 2)
        return float(np.asarray(to_host(val)).item())

    def layer_powers(self) -> List[float]:
        """Compute per-layer transmit power sum_p |W[l, p]|^2 for each layer."""
        if self.data.size == 0:
            return []
        p = xp.sum(xp.real(self.data) ** 2 + xp.imag(self.data) ** 2, axis=1)
        return [float(v) for v in np.asarray(to_host(p)).tolist()]

    def copy(self) -> "PrecodingWeightMatrix":
        return PrecodingWeightMatrix(self.nof_layers, self.nof_ports, self.data.copy())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PrecodingWeightMatrix):
            return False
        if self.nof_layers != other.nof_layers or self.nof_ports != other.nof_ports:
            return False
        return bool(np.asarray(to_host(xp.array_equal(self.data, other.data))).item())

    def __repr__(self) -> str:
        return "PrecodingWeightMatrix(nof_layers={}, nof_ports={}, total_power={:.4f})".format(
            self.nof_layers, self.nof_ports, self.total_power()
        )


class PrecodingConfiguration:
    """Per-PRG precoding configuration matching srsran::precoding_configuration."""

    def __init__(
        self,
        nof_layers: int = 0,
        nof_ports: int = 0,
        nof_prg: int = 0,
        prg_size: int = MAX_NOF_PRBS,
    ) -> None:
        if nof_prg == 0 and nof_layers == 0 and nof_ports == 0:
            self.prg_size = MAX_NOF_PRBS
            self.nof_prg = 0
            self.nof_layers = 0
            self.nof_ports = 0
            self.weights_list = []  # type: List[PrecodingWeightMatrix]
            return

        if not (1 <= nof_prg <= MAX_NOF_PRG):
            raise ValueError("nof_prg {} out of range [1, {}]".format(nof_prg, MAX_NOF_PRG))
        if not (MIN_PRG_SIZE <= prg_size <= MAX_NOF_PRBS):
            raise ValueError("prg_size {} out of range [{}, {}]".format(prg_size, MIN_PRG_SIZE, MAX_NOF_PRBS))
        if not (1 <= nof_layers <= MAX_NOF_LAYERS):
            raise ValueError("nof_layers {} out of range [1, {}]".format(nof_layers, MAX_NOF_LAYERS))
        if not (1 <= nof_ports <= MAX_NOF_PORTS):
            raise ValueError("nof_ports {} out of range [1, {}]".format(nof_ports, MAX_NOF_PORTS))

        self.prg_size = int(prg_size)
        self.nof_prg = int(nof_prg)
        self.nof_layers = int(nof_layers)
        self.nof_ports = int(nof_ports)
        self.weights_list = [PrecodingWeightMatrix(self.nof_layers, self.nof_ports) for _ in range(self.nof_prg)]

    @classmethod
    def make_wideband(cls, precoding_matrix: PrecodingWeightMatrix) -> "PrecodingConfiguration":
        cfg = cls(
            precoding_matrix.get_nof_layers(),
            precoding_matrix.get_nof_ports(),
            1,
            MAX_NOF_PRBS,
        )
        cfg.set_prg_coefficients(precoding_matrix.copy(), 0)
        return cfg

    def get_nof_layers(self) -> int:
        return self.nof_layers

    def get_nof_ports(self) -> int:
        return self.nof_ports

    def get_nof_prg(self) -> int:
        return self.nof_prg

    def get_prg_size(self) -> int:
        return self.prg_size

    def get_prg_coefficients(self, i_prg: int) -> PrecodingWeightMatrix:
        if not (0 <= i_prg < self.nof_prg):
            raise IndexError("i_prg {} out of range [0, {})".format(i_prg, self.nof_prg))
        return self.weights_list[i_prg]

    def set_prg_coefficients(self, prg_coefficients: PrecodingWeightMatrix, i_prg: int) -> None:
        if not (0 <= i_prg < self.nof_prg):
            raise IndexError("i_prg {} out of range [0, {})".format(i_prg, self.nof_prg))
        if prg_coefficients.get_nof_layers() != self.nof_layers:
            raise ValueError(
                "Matrix layers {} != config layers {}".format(prg_coefficients.get_nof_layers(), self.nof_layers)
            )
        if prg_coefficients.get_nof_ports() != self.nof_ports:
            raise ValueError(
                "Matrix ports {} != config ports {}".format(prg_coefficients.get_nof_ports(), self.nof_ports)
            )
        self.weights_list[i_prg] = prg_coefficients.copy()

    def set_coefficient(self, coefficient: complex, i_layer: int, i_port: int, i_prg: int) -> None:
        self.get_prg_coefficients(i_prg).set_coefficient(coefficient, i_layer, i_port)

    def get_coefficient(self, i_layer: int, i_port: int, i_prg: int) -> complex:
        return self.get_prg_coefficients(i_prg).get_coefficient(i_layer, i_port)

    def resize(self, nof_prg: int, prg_size: int) -> None:
        if not (1 <= nof_prg <= MAX_NOF_PRG):
            raise ValueError("nof_prg {} out of range [1, {}]".format(nof_prg, MAX_NOF_PRG))
        if not (MIN_PRG_SIZE <= prg_size <= MAX_NOF_PRBS):
            raise ValueError("prg_size {} out of range [{}, {}]".format(prg_size, MIN_PRG_SIZE, MAX_NOF_PRBS))
        if nof_prg <= self.nof_prg:
            self.weights_list = self.weights_list[:nof_prg]
        else:
            for _ in range(nof_prg - self.nof_prg):
                self.weights_list.append(PrecodingWeightMatrix(self.nof_layers, self.nof_ports))
        self.nof_prg = int(nof_prg)
        self.prg_size = int(prg_size)

    def scale(self, factor: float) -> "PrecodingConfiguration":
        for mat in self.weights_list:
            mat.scale(factor)
        return self

    def __imul__(self, factor: float) -> "PrecodingConfiguration":
        return self.scale(factor)

    def as_tensor(self) -> Any:
        """Stack PRG matrices into a single tensor of shape (nof_prg, nof_layers, nof_ports)."""
        if self.nof_prg == 0:
            return xp.zeros((0, self.nof_layers, self.nof_ports), dtype=xp.complex64)
        return xp.stack([m.data for m in self.weights_list], axis=0)

    as_gpu_tensor = as_tensor

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PrecodingConfiguration):
            return False
        if (
            self.nof_prg != other.nof_prg
            or self.nof_layers != other.nof_layers
            or self.nof_ports != other.nof_ports
            or self.prg_size != other.prg_size
        ):
            return False
        return all(a == b for a, b in zip(self.weights_list, other.weights_list))


__all__ = [
    "PrecodingWeightMatrixDims",
    "PrecodingWeightMatrix",
    "PrecodingConfiguration",
]
