"""Scatter and gather ordered NR reference signals on NumPy or CuPy grids.

Grid axes are [port, OFDM symbol, subcarrier], all indexed from zero. All
coordinates refer to the supplied grid. Values at other positions are kept.
CuPy validation reduces predicates on device and reads only scalar flags.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .gold import _require_cupy


@dataclass(frozen=True)
class ReferenceSignals:
    """Four parallel 1-D arrays, in signal order, on the same backend.

    The first three columns are int32, the last is complex64. Each triplet
    denotes one unique grid cell. Validation occurs at use time because
    array contents can still change after construction.
    """

    port: Any
    symbol: Any
    subcarrier: Any
    value: Any

    def __len__(self) -> int:
        return len(self.value)


def _checked_indices(xp, refs: ReferenceSignals, grid):
    if not isinstance(refs, ReferenceSignals):
        raise TypeError("refs must be a ReferenceSignals instance")
    if not isinstance(grid, xp.ndarray) or grid.dtype != xp.complex64:
        raise TypeError(f"grid must be a {xp.__name__} complex64 array")
    if grid.ndim != 3:
        raise ValueError("grid must have shape [port, symbol, subcarrier]")
    indices = (refs.port, refs.symbol, refs.subcarrier)
    for name, array in zip(("port", "symbol", "subcarrier", "value"), (*indices, refs.value)):
        dtype = xp.complex64 if name == "value" else xp.int32
        if not isinstance(array, xp.ndarray) or array.dtype != dtype:
            raise TypeError(f"{name} must be a {xp.__name__} {dtype.__name__} array")
        if xp is not np and array.device.id != grid.device.id:
            raise ValueError("all arrays must be on the same GPU")
        if array.ndim != 1 or array.shape != refs.port.shape:
            raise ValueError("reference arrays must be one-dimensional and equal in length")

    if not len(refs):
        return indices

    # Check all axes before advanced indexing. Negative indices wrap in
    # NumPy, and CuPy also wraps positive indices outside the grid.
    port, symbol, carrier = indices
    ports, symbols, carriers = grid.shape
    invalid = (
        (port < 0) | (port >= ports)
        | (symbol < 0) | (symbol >= symbols)
        | (carrier < 0) | (carrier >= carriers)
    )
    if xp.any(invalid).item():
        raise ValueError("reference coordinate outside grid bounds")

    # Sort a temporary key only. Retain the caller's order even for
    # interleaved multi-port input. Duplicate GPU scatter writes race.
    if len(refs) > 1:
        keys = (port.astype(xp.int64) * symbols + symbol) * carriers + carrier
        keys.sort()
        if xp.any(keys[1:] == keys[:-1]).item():
            raise ValueError("duplicate reference coordinate")
    return indices


def _map(xp, refs: ReferenceSignals, grid, overwrite: bool):
    if not isinstance(overwrite, (bool, np.bool_)):
        raise TypeError("overwrite must be a boolean")
    indices = _checked_indices(xp, refs, grid)
    if any(size > 1 and stride == 0 for size, stride in zip(grid.shape, grid.strides)):
        raise ValueError("cannot write to a broadcast grid")
    if not overwrite and xp.any(grid[indices] != 0).item():
        raise ValueError("reference overlaps a nonzero grid cell, use overwrite=True to replace")
    # Preserve scatter semantics if an input is a view into the same grid:
    # one CUDA thread must not overwrite another thread's unread input.
    indices = tuple(a.copy() if xp.may_share_memory(grid, a) else a for a in indices)
    values = refs.value.copy() if xp.may_share_memory(grid, refs.value) else refs.value
    grid[indices] = values
    return grid


def map_reference_cpu(refs: ReferenceSignals, grid: np.ndarray, *, overwrite: bool = False) -> np.ndarray:
    """Update and return the NumPy grid in place. By default only zeros may be replaced."""
    return _map(np, refs, grid, overwrite)


def map_reference_gpu(refs: ReferenceSignals, grid, *, overwrite: bool = False):
    """Update and return the CuPy grid in place, with the same checks as CPU."""
    return _map(_require_cupy(), refs, grid, overwrite)


def extract_reference_cpu(refs: ReferenceSignals, grid: np.ndarray) -> np.ndarray:
    """Read NumPy samples in reference order, e.g. from a received grid."""
    return grid[_checked_indices(np, refs, grid)]


def extract_reference_gpu(refs: ReferenceSignals, grid):
    """Read CuPy samples in reference order and keep the result on device."""
    return grid[_checked_indices(_require_cupy(), refs, grid)]
