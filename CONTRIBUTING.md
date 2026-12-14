# 贡献与协作指南（Contributing）

欢迎各位模块负责人参与 **srsran-cupy** 的开发与联调！为保证 9 个模块能够顺畅接入 1 号统一入口，请按以下约定协作。

---

## 1. 开发环境准备

### 仅 CPU（无 NVIDIA 显卡的开发机 / CI 验证）

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install numpy==1.24.4 pyyaml==6.0.2
```

运行时强制使用 NumPy 后端：

```bash
SRSRAN_CUPY_BACKEND=numpy python3 tests/lower_phy/test_ofdm_vectors.py
```

### GPU 环境（本地 NVIDIA 显卡或 Jetson Orin NX）

- **Jetson Orin NX**：直接复用板上已有虚拟环境，不要混装 CUDA 11 与 CUDA 12 的 CuPy 包。
- **桌面 NVIDIA GPU**：按本地 CUDA 版本安装对应 `cupy-cuda11x==12.3.0` 或 `cupy-cuda12x==12.3.0`。

---

## 2. 编码与接口底线（摘自 RFC 0001）

1. **统一后端入口**：模块内一律 `from srsran_cupy.common.backend import xp, GPU, to_host`，不要直接写 `import cupy`。
2. **自定义 CUDA Kernel 必须有 NumPy 回退**：使用 `cupy.RawKernel` / `ElementwiseKernel` 时，必须在 `not GPU` 分支提供等价的 NumPy 实现，确保 GitHub CPU CI 通过。
3. **Python 3.8 语法兼容**：避免使用 `match/case`、`int | None`、`list[int]` 等 3.9+ 语法，统一使用 `typing.Optional`、`typing.List`。
4. **设备驻留**：模块间传递和返回的数组一律保持在设备端（NumPy 后端下为 `ndarray`），热路径不得隐式拷回主机。
5. **严禁伪造对齐**：对比 srsRAN 官方向量时，严禁通过事后拟合缩放因子或自动归一化让误差达标；必须另附至少一种独立数学参考或无噪声闭环单测。

---

## 3. 分支、Issue 与 PR 流程

1. **先认领对应模块 Issue**：在仓库 Issues 中找到自己负责的 `[Group N]` 分管任务，接口有分歧时优先在对应 Issue 或 `[RFC-0001]` 下讨论对齐。
2. **拉取新分支开发**：
   - 功能/模块接入：`feat/group<N>-<topic>`（例如 `feat/group4-dmrs`）
   - 性能优化：`perf/<module>-<topic>`
   - 文档/RFC：`docs/<topic>` 或 `rfc/<number>-<topic>`
3. **本地自测通过后再提 PR**：
   - 运行自己模块的官方向量测试与独立单测（CuPy 与 `SRSRAN_CUPY_BACKEND=numpy` 双后端）；
   - 确保已有模块（如 3 号 OFDM）的回归测试仍然全绿。
4. **提交 PR**：
   - 按 PR 模板填写关联的 Issue 编号（如 `Refs #5` 或 `Closes #5`）；
   - 等待 GitHub Actions **Layer 1 CPU CI** 全部变绿；
   - 由 1 号模块负责人或相关上下游模块负责人 Review 后合并到 `main`。

---

## 4. 开源合规与隐私提醒（必读）

- 本仓库为 **Public 公开仓库**，采用 **GNU AGPL-3.0** 许可证（与上游 srsRAN Project 保持一致）。
- **禁止提交以下内容**：
  - 往届毕设代码、PPT 或其他未获得开源授权的第三方资料；
  - 实验室机器内网地址、账号密码、SSH 私钥、个人 Token；
  - 未经本人同意的同学真实姓名、学号或联系方式（文档与 Issue 中统一使用 GitHub 用户名或「N 号模块负责人」）。
