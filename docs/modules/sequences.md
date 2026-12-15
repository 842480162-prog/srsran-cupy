# 4 号序列与参考信号移交

4 号维护 Gold、低 PAPR、DMRS 与网格算法、原测试及模块内 GPU 内核。1 号从交付 `0.2.0` 保留算法实现，将 Gold 的 CuPy 导入延后到 GPU 调用，调整公共分发、pytest 参数标记、统计、抽取路径和基准调度。原包名 `srsran_gpu_sequences` 改为 `srsran_cupy.sequences`。上游 release_25_10，见[来源](sequences/NOTICE.md)、[上游清单](sequences/upstream_manifest.json)和[许可](sequences/LICENSE-AGPL-3.0.txt)。

[标准范例](../srsran-cupy标准模块接入范例-4号序列与DMRS.md)列出所有公共参数、形状、数据类型、配置、异常与测试映射。`gold_bits` 从预热结束后计 offset，返回逐位 uint8。`gold_xor` 仅处理 0/1。`low_papr_generate` 的输出末轴为序列长度。`dmrs_generate` 生成端口、符号、子载波和 complex64 值。`sch_reserved_mask` 返回无端口维的布尔掩码。`map_reference` 就地写 [P,S,K]，默认拒绝覆盖，`extract_reference` 按原顺序提取。配置可以在主机，网格及导频值应保持同一设备。

```python
from srsran_cupy.sequences import gold_bits, gold_xor
from srsran_cupy.common.backend import xp

x = gold_bits([42], 255, offset=7)
assert x.shape == (1, 255) and x.dtype == xp.uint8
xp.testing.assert_array_equal(gold_xor(x, [42], 7), xp.zeros_like(x))
```

[向量旁表](../../tests/vectors/sequences.json)列 585 个原始文件，含 576 个数据文件、6 个参数头、两份原清单和 Gold 依据。按文件及信道核查 458 组 DMRS、118 组低 PAPR、60 组 Gold。逐位检查 Gold，低 PAPR 官方向量绝对误差上限 1e-5，DMRS 坐标严格相等，基准绝对误差 1e-6，保留原 PUSCH 增益与精确 √2 双检。原正式入口每端 745、511 项，新增同一组 3 项公共验证。

原说明中的 test_vectors/official 与 tests/test_gold.py 分别映射至 tests/vectors/sequences 与 tests/sequences/test_gold.py，保留原文件字节。[与 OFDM 的联调](../../tests/integration/test_dmrs_ofdm.py)另计。

作者接管前请确认参数兼容、PUSCH 增益、Gold 偏移和重复写保护。与扰码方约定占位值，与估计和链路方核对端口及预留位置。GPU 内核由模块复用，设备数组归调用方，标量检查可能同步。

## 独立复核

在根目录准备 [Python 3.10 环境](../../README.md)，按可用设备执行。必测项不允许跳过。覆盖、设备检查和三方计时见[统一框架](../../tools/README.md)，本轮实测见[迁移记录](../migration.md)。

~~~bash
SRSRAN_CUPY_BACKEND=numpy python -m pytest -q -ra -m 'not gpu' tests/sequences
SRSRAN_CUPY_BACKEND=cupy python -m pytest -q -ra -m 'not cpu' tests/sequences
python -B tools/run_tests.py --modules group4 --backend both --no-bench
~~~
