# Group 5：信道与噪声估计、插值与均衡 (`channel_estimation`)

- **负责人**：5 号（Refs #7）
- **源码路径**：`src/srsran_cupy/channel_estimation/`
- **测试路径**：`tests/channel_estimation/`
- **向量路径**：`tests/vectors/channel_estimation/channel_equalizer_test_data.tar.gz`

## 1. 当前交付范围与公共接口

本阶段完成 `equalization` 与 `channel_estimator` 双后端（NumPy / CuPy）迁入与验证：
- **均衡公共入口**：`srsran_cupy.channel_estimation.equalize(rx_symbols, ch_estimates, noise_var, algorithm="ZF", tx_scaling=1.0)`
  - 返回 `(eq_symbols, eq_noise_vars)`，保留在当前后端设备上（`complex64` 与 `float32`）。
- **估计器公共入口**：`srsran_cupy.channel_estimation.estimate_channel(rx_grid, pilots, cfg, dmrs_subcarriers=None)`
  - 输入 `rx_grid` `[Rx, S, K]` 与 `pilots` `[L, M, W]`（支持 1 层及 2 层 FD-OCC 正交导频）；
  - 输出 `ChannelEstimateResult(channel_estimates=[Rx, L, S, K], noise_variances=[Rx], cfo_normalized=[Rx, L])`。
- **面向对象入口**：`ZFDetector`、`MMSEDetector`、`DetectionConfig`、`DetectionAlgorithm`、`EqualizationResult`。
- **支持维度**：
  - 逐 RE 接口：`rx_symbols` `[Rx, RE]` + `ch_estimates` `[Rx, L, RE]`（或 2D 固定信道 `[Rx, L]`）→ 输出 `[L, RE]`；
  - RFC 0001 网格接口：`rx_symbols` `[Rx, S, K]` + `ch_estimates` `[Rx, L, S, K]` → 输出 `[L, S, K]`。
- **支持拓扑与算法**：
  - SISO / SIMO（`1x1`, `1x2`, `1x4`）：`ZF` 与 `MMSE`；
  - 选定 `2×2` MIMO（含 `2x4`）：`ZF` 解析伪逆；
  - 依据 srsRAN 限制，`MMSE` 仅支持 1 层，`ZF` 仅支持 1–2 层。

## 2. 后端与精度细节

- 严格通过 `srsran_cupy.common.backend.xp` 切换后端，模块导入时不提前加载 `cupy`。
- 向量化实现 `cbf16_t`（7 位尾数、round-to-nearest-even）精度截断，使符号与输出噪声方差在严格 srsRAN 容差（`1/16` 与 `1/64`）内 100% 对齐官方测试向量。
- 边界条件（`0`、负数、`Inf`、`NaN` 噪声方差或非有限信道）统一输出零符号与 `+inf` 等效噪声方差。

## 3. 复现命令

```bash
# CPU (NumPy) 验证
SRSRAN_CUPY_BACKEND=numpy python -B -m pytest -q -ra tests/channel_estimation/

# GPU (CuPy) 验证（需 CUDA 设备）
SRSRAN_CUPY_BACKEND=cupy python -B -m pytest -q -ra tests/channel_estimation/
```

## 4. 待后续跟进事项

- 补充 srsRAN `release_25_10` 官方 `channel_estimator` 测试向量（`port_channel_estimator`）并纳入向量清单；
- 与 8 号（`precoding`）在 `tests/integration/` 完成真实 `2×2` MIMO 跨模块离线闭环联调；
- 在 Jetson Orin NX 上完成 `SRSRAN_CUPY_BACKEND=cupy` 实机 GPU 复测并记录耗时、误差与显存占用；
- 跨模块接口约定（如信道矩阵布局、均衡输出维度）随 Issue #1 讨论定稿后同步更新。
