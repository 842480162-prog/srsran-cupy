# 来源与许可说明

本交付固定参考 srsRAN Project `release_25_10`（commit `d2f4b70`）。上游项目由
Software Radio Systems Limited 及其贡献者开发，采用
**GNU Affero General Public License v3.0 or later（AGPL-3.0-or-later）**。

本目录的 Gold、Low-PAPR、DMRS 生成和网格处理参考了上游 C++ 实现及测试。2026-12-15 版增加了
DMRS 的 NumPy/CuPy 实现、网格读写及独立验证。官方测试参数头来自该版本的源码 ZIP，
原始 `.dat` 来自同版本的 `phy_testvectors.tar`。上游路径、下载地址和 SHA-256 见
`upstream_manifest.json`、`test_vectors/official/low_papr/manifest.json` 与
`test_vectors/official/dmrs/manifest.json`。

随附的 `LICENSE-AGPL-3.0.txt` 是上游版本中的完整许可证文本。对外复制、修改或分发这些衍生内容时，
应同时保留本说明、许可证和相应源码来源。

上游仓库：https://github.com/srsran/srsRAN_Project

