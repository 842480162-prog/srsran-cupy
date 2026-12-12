# srsran-cupy

**OFDM 快速入口**：[接口、复测和验收说明](docs/ofdm.md) · [一键测试](bench/verify.py) · [新旧版性能对照](bench/ofdm_ab.py)。完整克隆仓库后运行 `python -I bench/verify.py`，无 CUDA 时使用 `--cpu-only`。

基于纯 **CuPy** 实现的 5G NR 物理层（PHY）GPU 转写项目，对照 [srsRAN Project](https://github.com/srsran/srsRAN_Project) 的算法定义与官方单元测试向量，面向边缘 GPU 平台（**Jetson Orin NX 8GB / sm_87**），同时提供无 GPU 环境下的 **NumPy** 自动回退，方便跨平台开发与 CI 验证。

---

## 项目特点

- **参考对照**：依据 TS 38.211 实现 CP 长度、子载波映射、相位补偿和缩放。使用仓库中的 srsRAN OFDM 向量与固定容差，不拟合缩放或事后对齐；另有独立 DFT 数学参考。
- **纯 CuPy + 自动 CPU 回退**：所有模块统一通过 `srsran_cupy.common.backend` 访问数组库 `xp`，默认在 NVIDIA GPU 上运行 CuPy；无 GPU 或设置 `SRSRAN_CUPY_BACKEND=numpy` 时自动回退至 NumPy。
- **轻量依赖与 Python 3.8 兼容**：核心只依赖 CuPy / NumPy。Python 3.8.20 + NumPy 1.24.4 + CuPy 12.3.0 已在 RTX 3050 验证；新版本的 Orin 性能待实机复测。
- **RFC 驱动协作**：跨模块的数组维度顺序、数据类型、比特序和显存预算通过 [`rfcs/`](rfcs/README.md) 统一管理。

---

## 目录结构

```text
.
├── LICENSE                              # GNU AGPLv3 许可证
├── README.md
├── rfcs/                                # 跨模块接口与设计 RFC
│   ├── README.md
│   ├── 0000-template.md                 # RFC 模板
│   └── 0001-common-interface.md         # 公共接口约定（草案）
├── bench/                               # 自动验收、同步 A/B、离线打包和三方复测
├── docs/ofdm.md                         # 测试与 API 说明
├── src/
│   └── srsran_cupy/
│       ├── common/
│       │   └── backend.py               # CuPy/NumPy 后端切换、to_host、Windows CUDA DLL 加载
│       └── lower_phy/
│           ├── __init__.py
│           ├── _cuda.py                 # 融合 kernel、cuFFT 工作区和可选 CUDA Graph
│           └── ofdm.py                  # OFDM 调制器与解调器（对应 srsRAN lower/modulation）
└── tests/
    ├── lower_phy/
    │   ├── test_ofdm.py                 # DFT 独立参考、随机回环、批处理及边界
    │   └── test_ofdm_vectors.py         # 25+25 组 srsRAN OFDM 官方向量测试
    └── vectors/
        ├── ofdm_mod/                    # srsRAN OFDM 调制器测试向量（25 组）
        └── ofdm_dem/                    # srsRAN OFDM 解调器测试向量（25 组）
```

---

## 当前模块与实现细节

### 1. 公共后端（`srsran_cupy.common.backend`）

- 暴露统一数组模块 `xp`、布尔标志 `GPU` 以及主机拷贝辅助函数 `to_host(a)`。
- 支持通过环境变量 `SRSRAN_CUPY_BACKEND=numpy` 强制使用 NumPy 后端；设置为 `cupy` 时严格要求可用 GPU，不静默回退。
- 在 Windows 下自动将通过 pip 安装的 `site-packages/nvidia/*/bin` 加入 DLL 搜索路径，便于在桌面 GPU 上直接开发验证。

### 2. 底层 OFDM 调制 / 解调（`srsran_cupy.lower_phy.ofdm`）

对应 srsRAN Project 的 `phy/lower/modulation`（`ofdm_modulator_impl` / `ofdm_demodulator_impl`），包含：

- **`OfdmModulator` / `OfdmDemodulator`**：保留单时隙接口；新增跨子帧的多时隙、多端口批处理和可选的固定形状 Graph 重放。
- **资源网格与 DFT Bin 映射**：
  - 网格形状为 `[nsymb, nsubc]`，其中 `nsubc = 12 * bw_rb`，下标 `0` 对应最低频率。
  - 前半部分子载波 `grid[:, :nsubc/2]` 映射到 DFT 负频区 `N - nsubc/2 .. N - 1`，后半部分 `grid[:, nsubc/2:]` 映射到正频区 `0 .. nsubc/2 - 1`。
- **循环前缀（CP）长度**（`cp_length`，符合 TS 38.211 5.3）：
  - 普通 CP（`NORMAL`，每时隙 14 符号）：基础单位 `144 >> mu`，子帧内第 `0` 与第 `7 * 2^mu` 个符号额外加 `16` 单位；换算样本数为 `(units * dft_size * 2^mu) // 2048`。
  - 扩展 CP（`EXTENDED`，每时隙 12 符号）：每符号 `512 >> mu` 单位。
- **相位补偿**（TS 38.211 5.4）：
  - 基于子帧起点至当前符号有效体起点（去除 CP 后）的绝对时间 $t_l$ 计算 $\varphi_l = \mp 2\pi f_0 t_l$（发送端取负号，接收端取正号）。
- **缩放与窗口偏移补偿**：
  - 调制端执行不归一化的 IDFT，乘以 `scale` 与发送相位补偿后插入 CP。
  - 解调端按 `window_offset` 截取符号窗口做 DFT，乘以 `scale`、接收相位补偿以及窗口偏移相位补偿 $e^{j 2\pi \cdot \text{window\_offset} \cdot k / N}$ 后提取 RE。

#### 测试向量验证结果

已通过全部 **50 组** srsRAN 官方测试向量（CuPy GPU 后端与 NumPy CPU 后端均全通过）：

| 模块 | 测试用例数 | 覆盖参数 | 校验项 | 结果 |
|---|---|---|---|---|
| `OfdmModulator` | 25 | $\mu \in \{0,1,2,3\}$，RB $\in \{12,24,48,96,192\}$，$N_{\text{DFT}} \in \{256 \dots 4096\}$，Normal / Extended CP | 输出样本长度、CP 长度、数值误差（按 `cbf16` 网格量化并沿用原项目容差） | **25 / 25 PASS** |
| `OfdmDemodulator` | 25 | 同上，含多种 `window_offset` 与 `slot_idx` | 输入样本数、输出 RE 数量与位置、数值误差 | **25 / 25 PASS** |

---

## 环境要求与安装

### 实验室旧版基线实测环境（Jetson Orin NX 8GB）

| 组件 | 版本 |
|---|---|
| Python | 3.10.12 |
| NumPy | 1.24.4 |
| CuPy | 12.3.0 |
| CUDA | 驱动 API 12.6，运行时 12.9（sm_87） |

### 仅 CPU 验证（NumPy）

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install numpy==1.24.4
```

### GPU 环境（以下仅举 CUDA 11.x 示例）

请按设备的 CUDA 版本和架构选用对应 CuPy 包。已配置的 Orin 请直接使用现有虚拟环境，不要混装 CUDA 11/12 两套 CuPy。以下为 CUDA 11.x 且有对应 wheel 时的示例：

```bash
pip install numpy==1.24.4 cupy-cuda11x==12.3.0
```

在未安装完整 CUDA Toolkit 的 Windows Python 3.8 环境下，可通过 pip 安装对应的 NVIDIA CUDA 11 运行库（如 `nvidia-cuda-nvrtc-cu11`、`nvidia-cuda-runtime-cu11`、`nvidia-cufft-cu11`、`nvidia-cublas-cu11`、`nvidia-curand-cu11`、`nvidia-cusolver-cu11`、`nvidia-cusparse-cu11`），`common/backend.py` 会在导入时自动配置 DLL 搜索路径。

---

## 快速开始

### 运行官方测试向量

默认自动使用 CuPy（无 GPU 时自动回退 NumPy）：

```bash
python tests/lower_phy/test_ofdm_vectors.py
```

强制使用 NumPy 后端（适合无 GPU 的开发机与 CI）：

```bash
# Linux / macOS
SRSRAN_CUPY_BACKEND=numpy python tests/lower_phy/test_ofdm_vectors.py

# Windows PowerShell
$env:SRSRAN_CUPY_BACKEND="numpy"; python tests/lower_phy/test_ofdm_vectors.py
```

预期输出末尾：

```text
modulator 25/25  demodulator 25/25
```

### 代码调用示例

```python
import sys
sys.path.insert(0, "src")

import numpy as np
from srsran_cupy.lower_phy import (
    NORMAL,
    OfdmDemodulator,
    OfdmModulator,
    to_host,
)

# 配置：mu=1 (30 kHz SCS), 24 RB (288 subcarriers), 512-point DFT
mod = OfdmModulator(
    numerology=1,
    bw_rb=24,
    dft_size=512,
    cp=NORMAL,
    scale=1.0,
    center_freq_hz=3.5e9,
)
dem = OfdmDemodulator(
    numerology=1,
    bw_rb=24,
    dft_size=512,
    cp=NORMAL,
    scale=1.0 / 512,
    center_freq_hz=3.5e9,
    window_offset=0,
)

# 构造随机单端口单时隙资源网格 [nsymb, nsubc]
rng = np.random.default_rng(0)
grid_tx = (
    rng.standard_normal((mod.nsymb, mod.nsubc))
    + 1j * rng.standard_normal((mod.nsymb, mod.nsubc))
).astype(np.complex64)

# GPU 上执行 OFDM 调制与解调（返回值均为设备数组）
tx_samples = mod.modulate_slot(grid_tx, slot_idx=0)
grid_rx = dem.demodulate_slot(tx_samples, slot_idx=0)

max_err = np.max(np.abs(to_host(grid_rx) - grid_tx))
print(f"tx samples: {tx_samples.size}, round-trip max error: {max_err:.2e}")
```

---

## 协作与 RFC

跨模块接口约定、数据类型、数组维度顺序和验收标准均以 RFC 形式维护在 [`rfcs/`](rfcs/README.md) 目录中：

- 流程说明：[`rfcs/README.md`](rfcs/README.md)
- 模板文件：[`rfcs/0000-template.md`](rfcs/0000-template.md)
- 公共接口草案：[`rfcs/0001-common-interface.md`](rfcs/0001-common-interface.md)

---

## 许可证与致谢

本项目基于 [srsRAN Project](https://github.com/srsran/srsRAN_Project) 进行 Python / CuPy 物理层转写，并包含来自 srsRAN Project 的官方单元测试向量。遵循上游协议，本仓库采用 **GNU Affero General Public License v3.0 (AGPL-3.0)** 开源，详见 [`LICENSE`](LICENSE)。
