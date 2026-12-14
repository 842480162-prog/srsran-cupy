## 变更摘要

- 所属模块：Group ___
- 关联 Issue：`Refs #___`（或 `Closes #___`）
- 变更说明：

## 自查清单（提交 PR 前请逐项确认）

- [ ] **后端兼容**：未直接硬编码 `import cupy`，通过 `srsran_cupy.common.backend` 访问 `xp`，`SRSRAN_CUPY_BACKEND=numpy` 可完整通过。
- [ ] **Python 3.8 兼容**：未使用 Python 3.9+ 专属语法（`match`、`X | Y`、`list[int]` 等）。
- [ ] **正确性验证**：
  - [ ] srsRAN 官方测试向量通过（无事后缩放/对齐拟合）；
  - [ ] 附带独立数学参考或无噪声闭环单元测试。
- [ ] **接口对齐**：维度顺序、dtype 与比特序符合 `rfcs/0001-common-interface.md`（如有变更已提 RFC 说明）。
- [ ] **合规与隐私**：不含往届未授权代码/PPT、不含隐私路径/密钥、不含未经同意的同学真实姓名。

## 本地验证记录（可选）

- CPU（NumPy）测试结果：
- GPU（CuPy / Orin）测试结果：
