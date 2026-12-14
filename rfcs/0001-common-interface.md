# RFC 0001: 公共接口约定

- 状态：**草案**（Triwalt 代拟，待 1 号模块负责人修改定稿）
- 起草人：Triwalt（3号）
- 受影响模块：全部（1–9号）
- 合并人：1号模块负责人
- 创建日期：2026-11-27

## 1. 动机

9 个模块分头转写，最后由 1 号联调。维度顺序、数据类型、比特顺序、数据放在主机还是显存，只要有一处没对齐，联调时就会出现「各自测试都过、串起来不对」的问题。本 RFC 只定跨模块的约定，模块内部实现不受约束。

## 2. 规定

### 2.1 运行环境

- 目标平台：Jetson Orin NX 8GB（sm_87）。原计划环境为 Python 3.8.20、NumPy 1.24.4、CuPy 12.3.0、CUDA 11.4；实验室 Orin 实机当前为 Python 3.10.12、NumPy 1.24.4、CuPy 12.3.0、CUDA 12.6/12.9。代码同时兼容这两套版本。
- 代码必须能在 Python 3.8 上运行：不用 `match`、`X | Y` 类型写法、`list[int]` 这类内置泛型（用 `typing.List`）。
- 统一通过 `srsran_cupy.common.backend` 拿数组库：`from srsran_cupy.common.backend import xp`。模块里不直接 `import cupy`。环境变量 `SRSRAN_CUPY_BACKEND=numpy` 时退回 NumPy，用于没有 GPU 的 CI。
- 不依赖 CuPy、NumPy、PyYAML 之外的第三方库。自写 CUDA 核函数只用 `cupy.RawKernel` / `ElementwiseKernel`，并且必须有等价的 NumPy 实现，供 CI 使用。

### 2.2 数据放在哪里

- 模块之间传递的数组**必须是设备数组**（NumPy 后端下就是 ndarray）。模块内部不得偷偷拷回主机。
- 只有测试代码和 1 号的入口/出口可以做主机与设备之间的拷贝，统一用 `backend.to_host` / `xp.asarray`。
- 函数可以接收主机数组，但返回值一律是设备数组。

### 2.3 数据类型

| 数据 | 类型 | 说明 |
|---|---|---|
| 复数样本、RE、信道估计 | `complex64` | 对应 srsRAN `cf_t`。资源网格在 srsRAN 里按 `cbf16_t` 存，我们计算用 `complex64`；对比官方向量时由测试代码模拟 bf16 量化 |
| 硬比特 / 信息比特 | `uint8`，每个元素存 1 个比特（0/1） | 不打包 |
| 打包比特（只在入口出口和 CRC 内部用） | `uint8`，MSB 在前 | 对应 srsRAN `dynamic_bit_buffer` |
| 软比特 LLR | `int8`，取值范围 [-120, 120] | 对应 srsRAN `log_likelihood_ratio`；**正值表示比特 0** |
| 噪声方差、功率、缩放 | `float32` | |
| 下标、长度 | Python `int` 或 `int32` 数组 | |

### 2.4 维度顺序

- 资源网格：`[nof_ports, nof_symbols, nof_subcarriers]`，C 顺序，子载波维连续。单端口时可以直接传 `[nof_symbols, nof_subcarriers]`。
- 子载波下标 0 对应最低频率（资源网格的 point A 一侧），和 srsRAN `resource_grid` 一致。DFT bin 的排列只在 3 号模块内部出现，不出现在接口上。
- 符号下标在接口上一律是**时隙内**的下标（0–13，扩展 CP 为 0–11）。需要子帧内下标的模块（例如相位补偿）自己根据 `slot_idx` 换算。
- 时域样本：`[nof_ports, nof_samples]`，单端口时为一维。
- MIMO 信道矩阵：`[nof_rx_ports, nof_layers, nof_symbols, nof_subcarriers]`。
- 层映射输出：`[nof_layers, nof_re]`；预编码权值：`[nof_layers, nof_ports]`。

### 2.5 比特顺序

- 码块、传输块、CRC 内的比特顺序和 TS 38.212 一致：数组下标 0 是第一个送进编码器的比特。
- 调制映射按 TS 38.211 5.1：每 $Q_m$ 个比特组成一个符号，组内下标 0 是 $b(0)$。

### 2.6 配置和接口形式

- 每个处理块是一个类：构造时传配置（`dataclass`，字段名尽量沿用 srsRAN 的命名），预先分配查找表和缓存；处理方法不再分配大块显存。
- 处理方法名和 srsRAN 对应：`modulate` / `demodulate`、`encode` / `decode`、`map` / `extract`、`estimate`、`equalize`、`process`。
- 方法以返回值输出结果，不采用 srsRAN 那种写入调用方给的 span 的方式；如需复用输出缓冲区，可以加一个可选参数 `out=`。
- 参数非法时抛 `ValueError`；不在热路径上做昂贵检查。

### 2.7 缓存与显存（1号负责实现）

- 查找表、序列表等常量在构造时生成并留在显存；同一配置的对象应当可以复用。
- 显存预算：整条链路在 Orin 上常驻显存 ≤ 2 GB（Orin 的 8 GB 内存 CPU 和 GPU 共用）。
- 各模块不得调用 `cupy.get_default_memory_pool().free_all_blocks()`，由 1 号统一管理。

### 2.8 测试向量和测试

- srsRAN 官方向量放在 `tests/vectors/<模块>/`，文件名保持 srsRAN 原名；读取格式写在各模块的 RFC 里。
- 每个模块提供 `tests/<模块>/test_*_vectors.py`，退出码为 0 表示全部通过；用 NumPy 后端也必须能跑，以便 CI 使用。
- 误差阈值沿用 srsRAN 单元测试里的阈值，不得用事后拟合缩放、自动对齐归一化等手段让结果通过。
- 除官方向量外，每个模块至少要有一种独立参考（理论公式、MATLAB 例子或自写的回环），对应分工表里的「独立验证」要求。

### 2.9 Orin 实测记录（1号负责）

每次实测在 `bench/` 下提交一条记录：git 提交号、输入数据哈希、各模块耗时、峰值显存、最大误差。

## 3. 对照 srsRAN

- 入口对应 `include/srsran/phy/upper/upper_phy.h` 和 `phy/lower/modulation`。
- srsRAN 用 span 原地写输出，我们改成返回值，是为了适配 CuPy 的批量运算风格。
- srsRAN 的资源网格是 `cbf16_t`，我们用 `complex64`，在 Orin 上精度更高、实现更简单；代价是显存加倍，按 2.7 的预算看可以接受。

## 4. 验收

- 各模块提交的接口能被 1 号的统一入口直接调用，中间不需要转换维度或类型。
- CI（NumPy 后端）上全部模块的官方向量测试通过。

## 5. 备选方案

- **资源网格用 `[nof_subcarriers, nof_symbols, nof_ports]`（往届代码的写法）**：子载波不连续，按符号做 FFT 时要转置，没采用。
- **LLR 用 `float32`**：更直观，但和 srsRAN 的向量对比要多一步量化，显存也是 4 倍，没采用。

## 6. 未决问题（请 1 号及各模块负责人回复）

1. 统一入口一次处理一个时隙，还是一次处理多个时隙（批量维度放在最前）？这会影响 3、5、9 号模块的性能设计。
2. 多端口时，模块必须一次处理所有端口，还是允许按端口循环调用？
3. LLR 用 `int8` 是否所有模块都能接受？6 号的 LDPC 译码内部要不要用更宽的类型？
4. 显存预算 2 GB 是否合适？
5. 公共类型（配置 dataclass、枚举如 `CyclicPrefix`）放在 `common/` 统一定义，还是各模块自己定义？建议统一定义。
