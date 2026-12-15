"""连接同一方向的发送网格和接收网格，保留时域波形供联调。"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..common.backend import to_host, xp
from ..lower_phy import OfdmDemodulator, OfdmModulator


@dataclass(frozen=True)
class SlotTrace:
    tx_grid: xp.ndarray
    samples: xp.ndarray
    rx_grid: xp.ndarray

    def save(self, path):
        """只在显式导出时把各阶段搬回主机，拒绝覆盖已有记录。"""
        with Path(path).open("xb") as stream:
            np.savez(stream, tx_grid=to_host(self.tx_grid), samples=to_host(self.samples),
                     rx_grid=to_host(self.rx_grid))


class OfflineSlot:
    """单时隙、普通 CP、无噪声单位信道。一个实例供同一设备串行复用。"""

    def __init__(self, numerology, grid_n_rb, dft_size):
        self._tx = OfdmModulator(numerology, grid_n_rb, dft_size)
        # 3 号的逆变换未归一化，收端只需补一次 1/N。
        self._rx = OfdmDemodulator(numerology, grid_n_rb, dft_size, scale=1 / dft_size)
        self._width = grid_n_rb * 12

    def roundtrip(self, grid, slot_idx=0):
        """输入 [P,14,K]，返回两个网格及 [P,T] 波形。tx_grid 引用输入。"""
        if not isinstance(grid, xp.ndarray) or grid.dtype != xp.complex64:
            raise TypeError("expected complex64 grid on the selected backend")
        if grid.ndim != 3 or not grid.shape[0] or grid.shape[1:] != (14, self._width):
            raise ValueError("expected [port,14,12*grid_n_rb]")
        samples = self._tx.modulate_batch(grid[None, ...], slot_idx)
        restored = self._rx.demodulate_batch(samples, 1, slot_idx)[0]
        return SlotTrace(grid, samples, restored)
