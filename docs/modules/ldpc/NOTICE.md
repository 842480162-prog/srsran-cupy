# LDPC 来源与许可

本模块固定对齐 srsRAN Project `release_25_10`（`d2f4b70`），代码按仓库
AGPL-3.0-or-later 许可提供。上游版权归 Software Radio Systems Limited 及贡献者。

## 静态提升表

`src/srsran_cupy/channel_coding/ldpc/_tables.json` 由
`tools/vectors/ldpc/extract_lifting_tables.py` 从以下只读上游文件提取：

- 文件：`lib/phy/upper/channel_coding/ldpc/ldpc_luts_impl.cpp`
- SHA-256：`e8b0ad6560ca32d9dd50c05e59f04fa1553ab6c6c465a8b064fac5f4dda55919`
- 内容：51 个 lifting-size 的索引映射、BG1/BG2 各 8 张基图矩阵。
- 变换：行优先保存整数矩阵，`NO_EDGE` 转为 `-1`；不包含测试载荷或上游 C++ 实现。

JSON 的 `_provenance.copyright_and_license` 保留原文件版权和许可证头。

## 官方测试数据

`tests/vectors/ldpc/` 中 276 个 `.dat` 和三份参数头来自 release_25_10 的
`phy_testvectors.tar` 与同版源码，逐文件路径、字节数与 SHA-256 见
`tests/vectors/ldpc.json`。这些文件只用于正确性测试，运行时代码不读取向量。

## 独立实现边界

NumPy 与 CuPy 后端均为本模块独立实现，不导入旧参考工程。CRC 由 7号公共
`srsran_cupy.channel_coding.crc` 提供；本模块不保留第二套生产 CRC。
