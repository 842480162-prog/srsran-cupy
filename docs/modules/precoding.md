# 8 号 MIMO 层映射、预编码、变换预编码与选定码本

负责人 8 号 · 关联 [Issue #10](https://github.com/Triwalt/srsran-cupy/issues/10) · 对应上游 `srsRAN Project release_25_10`（commit `d2f4b70dda8e2c557d5b05a0ac5f92dbddda19bc`，AGPL-3.0-or-later）
范围：3GPP TS 38.211 层映射与解层映射（1–2 码字、1–4 层）、信道预编码（单 PRG / 融合交织层映射 / 多 PRG 批量及 `cbf16` 精度量化）、变换预编码与解预编码（DFT/IDFT、合法 PRB 集合与噪声方差均值化）、TS 38.214 Type-I SP 与 TS 38.211 PUSCH TPMI 选定码本及批量 MMSE SINR 选码、与 5 号对接的 2×2 ZF 离线联调链。
上游：2 号调制符号、5 号 2×2 信道估计与均衡器 · 下游：3 号频域资源网格映射、9 号共享信道链路 · 待协商：5 号真实均衡器源码合入后完成双人实代码 2×2 对跑（见 [Issue #7](https://github.com/Triwalt/srsran-cupy/issues/7)、[Issue #10](https://github.com/Triwalt/srsran-cupy/issues/10)）。

## 公共接口

所有公共接口统一从 `srsran_cupy.precoding` 导入，后端通过 `SRSRAN_CUPY_BACKEND=numpy|cupy` 控制，NumPy 与 CuPy 两端输入、输出形状、dtype 与数值语义完全一致。

```python
from srsran_cupy.precoding import (
    LayerMapper,
    ChannelPrecoder,
    TransformPrecoder,
    PrecodingWeightMatrix,
    PrecodingConfiguration,
    get_selected_codebook,
    get_tpmi_select_info,
    run_2x2_joint_chain,
    map_layers,
    demap_layers,
    apply_precoding,
    precode_ofdm_symbol,
    deprecode_ofdm_symbol,
    deprecode_ofdm_symbol_noise,
)
```

| 接口 | 输入类型与形状 | 返回类型与形状 | 关键约定与边界 |
|---|---|---|---|
| `map_layers(codewords, num_layers, output_layout="layer_first")` | `codewords`: 1 或 2 个 1D 数组；`num_layers`: 1–4 | `layer_first`: `[L, RE]`；`interleaved`: 1D `[L*RE]` | 遵循 TS 38.211 Table 7.3.1.3-1（3 层 2 码字：`CW0 -> L0`, `CW1 -> L1/L2`）；保持输入 dtype（支持 `complex64`/`int8` LLR 等） |
| `demap_layers(layers, num_codewords, num_layers=None, input_layout="auto")` | 2D `[L, RE]` 或 1D 交织 `[L0_RE0, L1_RE0, ...]` | `List[ndarray]`（1 或 2 个 1D 码字） | 原生兼容 5 号 ZF 均衡器交织输出；长度不可整除或层数不匹配抛 `ValueError` |
| `ChannelPrecoder.apply_precoding(input_layers, precoding, output=None, quantize_cbf16=None)` | `input_layers`: `complex64[L, RE]`；`precoding`: `PrecodingWeightMatrix(L, P)` | `complex64[P, RE]` | 按 `y[p, r] = sum_l W[l, p] * x[l, r]` 计算（plain transpose，无共轭）；使用逐元素广播乘加规约，避免 Orin NX 上 cuBLAS 小矩阵初始化异常；支持 `cbf16` 舍入 |
| `ChannelPrecoder.apply_layer_map_and_precoding(input_symbols, precoding, ...)` | 1D 交织 `complex64[L*RE]` 或 `ci8` `int8[L*RE, 2]` | `complex64[P, RE]` | 融合交织层映射与预编码，对齐 `channel_precoder_generic.cpp` |
| `ChannelPrecoder.apply_precoding_multi_prg(input_layers, precoding_config, nof_rbs=None, ...)` | `complex64[L, 12*nof_rbs]` + `PrecodingConfiguration` | `complex64[P, 12*nof_rbs]` | 支持 `MAX_NOF_PRG = 69`（`ceil(275 / 4)`），逐元素向量化实现 |
| `TransformPrecoder.precode_ofdm_symbol` / `deprecode_ofdm_symbol` | `complex64[..., 12*M_rb]` 或 1D（指定 `M_rb`） | 同输入形状 `complex64` | 仅接受 `M_rb = 2^a2 * 3^a3 * 5^a5`（1..275）；沿最后一维执行 `norm="ortho"` DFT/IDFT |
| `TransformPrecoder.deprecode_ofdm_symbol_noise` | `float32[..., 12*M_rb]` | 同输入形状 `float32` | 仅对有限正值求符号内均值并回填，非正 / NaN / Inf 项原样保留 |
| `get_selected_codebook(nof_layers, nof_ports, codebook_family="type1_sp", ...)` | 标量参数 | `PrecodingWeightMatrix(L, P)` | `type1_sp` / `identity` 总功率为 `1.0`（正相位）；`pusch` 按 TS 38.211 活动端口缩放；`from_cpp_flat_list` 按 `order="F"` 对齐 C++ 列主序 |
| `get_tpmi_select_info(channel_matrix, noise_variance, max_rank, codebook_subset=...)` | `complex64[Nr, Nt]` + 正实数噪声方差 | `PuschTpmiSelectInfo` | 批量计算全部候选 TPMI 的 MMSE SINR（cuBLAS-free 代数余子式求逆） |
| `run_2x2_joint_chain(codewords, precoding, channel_2x2, ..., equalizer_fn=None)` | 1–2 个码字、`PrecodingWeightMatrix(2, 2)`、`complex64[2, 2]` 或 `[2, 2, RE]` | 包含 `tx_layers`、`tx_ports`、`h_eff`、`recovered_codewords`、`max_mse` 的字典 | 默认使用内置 srsRAN 对齐 ZF 2×2 参考均衡器，可通过 `equalizer_fn` 直接接入 5 号真实均衡器 |

- **数据约定**：`PrecodingWeightMatrix.data` 固定为行主序 `complex64[L, P]`（遵循 RFC 0001）；复数数组默认 `complex64`，噪声方差与功率标量为 `float32`。
- **批处理**：`TransformPrecoder` 支持任意前导批维 `[..., 12*M_rb]`；`ChannelPrecoder` 与 `LayerMapper` 面向单时隙 `[L, RE]` / `[P, RE]` 零循环向量化。
- **后端与内存**：所有计算数组驻留于当前 `srsran_cupy.common.backend.xp` 后端，模块内不调用 `free_all_blocks()`；仅在标量查询（如 `get_coefficient`、`total_power`、`get_tpmi_select_info` 选出标量 TPMI）与测试断言处通过 `to_host` 读回主机。
- **异常**：非法维度、层/端口越界、非法 `M_rb`、码字长度无法整除均显式抛出 `ValueError` 或 `IndexError`。

## 最小调用与自测

```python
from srsran_cupy.common.backend import xp
from srsran_cupy.precoding import (
    ChannelPrecoder,
    LayerMapper,
    get_selected_codebook,
)

cw = xp.asarray([1 + 1j, -1 + 1j, -1 - 1j, 1 - 1j], dtype=xp.complex64)
layers = LayerMapper().map_layers([cw], num_layers=2)           # (2, 2)
w = get_selected_codebook(2, 2, codebook_family="type1_sp", i_codebook=0)
ports = ChannelPrecoder().apply_precoding(layers, w)            # (2, 2)
assert ports.shape == (2, 2)
assert ports.dtype == xp.complex64
```

- **环境与命令**（在仓库根目录执行）：
  - CPU（NumPy）：
    ```bash
    SRSRAN_CUPY_BACKEND=numpy python -B -m pytest --collect-only -q -m "not gpu" tests/precoding/
    SRSRAN_CUPY_BACKEND=numpy python -B -m pytest -q -ra -m "not gpu" tests/precoding/
    ```
  - GPU（CuPy）：
    ```bash
    SRSRAN_CUPY_BACKEND=cupy python -B -m pytest --collect-only -q -m "not cpu" tests/precoding/
    SRSRAN_CUPY_BACKEND=cupy python -B -m pytest -q -ra -m "not cpu" tests/precoding/
    ```
- **参考与向量**：全部官方向量与头文件存放于 `tests/vectors/precoding/`，校验旁表见 [tests/vectors/precoding.json](../../tests/vectors/precoding.json)，包含：
  - `pusch_tpmi_select_test_data.h`：288 组向量（576 个 Rank 检查点）；
  - `transform_precoder_test_data/`：53 组（212 个 `.dat` 文件，`M_rb=1..270`）；
  - `channel_equalizer_test_data/`：126 组（504 个 `.dat` 文件，供 5 号 ZF 1×N/2×N 参考核对）；
  - `pusch_demodulator_test_data/`：70 组（280 个 `.dat` 文件）；
  - `channel_precoder_test.cpp`：复现 `RandomWeightsCft` / `RandomWeightsCi8` 规则与 `1/256` `cbf16` 误差阈值。
- **判定**：
  - 变换预编码数据最大误差 `< 1e-6`，噪声最大误差 `< 1e-5`；
  - PUSCH TPMI 选码 288/288 一致，SINR 偏差 `< 1.0 dB`；
  - 信道预编码 `cbf16` 相对误差 `< 1/256`；
  - 2×2 非对称无噪声闭环 `cbf16` MSE `< 1e-3`，QPSK 硬判决 0 误比特。
- **联调**：与 5 号（[Issue #7](https://github.com/Triwalt/srsran-cupy/issues/7)）按 `LayerMapper.map_layers(..., output_layout="layer_first") -> ChannelPrecoder.apply_precoding -> H_eff = H_ch @ W.T -> equalize_zf_2xn (interleaved) -> LayerMapper.demap_layers(..., input_layout="interleaved")` 对接。
