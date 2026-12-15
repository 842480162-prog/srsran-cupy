# 来源与替换边界

本包迁移自 `channel_processors_交付/src/rfai_sch/coding.py`、
`_coding_kernels.py` 和 `_coding_tables.json`。NumPy 核是旧 CUDA 核的等价实现，
用于公共 6/7 号模块尚未集成时的本地兼容。公共后端由 `common.backend` 选择。
`channel_coding` 存在时，CRC 生成调用 7 号的 `crc_bits(bits, 'CRC16' 等, xp=...)`；
仅整个公共包缺失时回退到本地实现，公共包的导入和执行错误不被隐藏。
译码批量 CRC 校验继续保留原核，固定约束仍按原始观测重新编码核对。
载荷、bit 数组和 LLR 的 dtype 分别保持 uint8、uint8 和 int8；恢复后的 LLR
为 float32，译码后验累加为 float64，校验消息为 float32。

LDPC 静态表取自 srsRAN Project release_24_10：

- 上游提交：`9d5dd742a70e82c0813c34f57982f9507f1b6d5d`
- 文件：`lib/phy/upper/channel_coding/ldpc/ldpc_luts_impl.cpp`
- SHA-256：`77d58f45ffbf8723913d0c6378e473efb3b3a8524c0ffb10cfe389d30ef3bc83`
- Copyright 2021-2024 Software Radio Systems Limited
- 许可证：GNU Affero General Public License v3.0 or later，全文见本目录 LICENSE。

JSON 的 `_provenance` 完整保留原版权声明和变换过程；表是算法数据，不含测试载荷。
编码、分段、CRC 和速率匹配以该版本及 3GPP TS 38.212 为依据。
测试归档只用于离线断言，运行模块不读取归档或 oracle。
