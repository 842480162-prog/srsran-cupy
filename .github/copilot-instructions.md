# GitHub Copilot Instructions — srsran-cupy

请先遵循仓库根目录 [`AGENTS.md`](../AGENTS.md) 中的全部工程规范。作为本仓库的 Copilot（含 **Copilot Code Review** 与 Copilot Chat），在进行代码生成或 PR 自动审阅时，请按以下清单逐项核查并仅指出具体、可验证的问题（中文回复）：

## PR 自动审阅必查清单

1. **后端隔离与 CPU 可运行性**
   - 检查 `src/srsran_cupy/`（`common/backend.py` 除外）是否出现顶层 `import cupy` / `from cupy ...`。
   - 若新增 `cupy.RawKernel` / `ElementwiseKernel` 或 CuPy 专属 API，检查是否存在等价的 `NumPy` 路径，且 `SRSRAN_CUPY_BACKEND=cupy` 失败时不会静默回退 CPU。
2. **数值严谨性与测试完整性**
   - 严禁通过事后拟合缩放、自动归一化或放宽既有阈值让官方向量测试通过。
   - 检查是否意外修改了已有 `tests/vectors/` 向量或跳过原有断言；新增模块应同时包含官方向量与独立数学参考/无噪声闭环测试。
3. **跨模块接口与设备驻留（对照 `rfcs/0001-common-interface.md`）**
   - 核对数组布局（`[P, S, K]` / `[B, P, S, K]` / `[P, T]`）、dtype（`complex64`、`uint8` 逐位、`int8` LLR 正值表示 0）及热路径是否引入隐式主机拷贝或调用 `free_all_blocks()`。
   - 检查是否误改非本模块目录或破坏现有公共 API 签名。
4. **公开仓库合规、隐私与安全**
   - 拦截本机绝对路径（`/home/...`、`/Users/...`、`C:\...`、`D:\...`）、内网 IP、凭据/Token、未授权往届毕设资料或未经本人同意的真实姓名。
   - 涉及 `.github/workflows/` 时，重点审查权限最小化、禁止在 Self-Hosted Runner 上自动运行外部 fork PR，以及禁止 `pull_request_target` 检出 PR 头分支代码。
5. **实测声明边界**
   - 检查文档或 PR 描述是否将桌面 GPU 性能混同为 Jetson Orin NX 验收结论，或把 CPU 跳过项报成 GPU 通过。
6. **版本与依赖克制**
   - 检查是否引入未评审的第三方依赖，以及 `common/` / `lower_phy/` 改动是否破坏 Python 3.8 语法兼容或 CuPy 12.3.0 兼容（如误用 CuPy 13 私有 API 未做回退）。
