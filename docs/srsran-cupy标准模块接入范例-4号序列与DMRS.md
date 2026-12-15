# 标准模块接入范例 · 4 号序列生成与 DMRS 映射

**配套 [交付规范 v0.7](srsran-cupy项目结构与交付规范-v0.7.md) · 2026-12-15**

以 4 号 `0.2.0` 为例，展示首轮迁移的实际代码、测试和覆盖。算法及原测试由 4 号提供，1 号集成后交回原作者复核。

| 阅读对象 | 重点 |
|---|---|
| 首次提交的成员 | 按第 1、2 节列出原交付物与目标位置，用第 3、4 节示例编写自己的接口和测试 |
| 1 号及评审人 | 按第 5 节检查向量与覆盖，按第 6、7 节分别登记迁移前后的结果 |
| 上下游调用者 | 直接看第 3 节的接口表和单 RB 示例 |

## 1. 先固定迁移前基线

| 记录 | 可以引用的结论 |
|---|---|
| 原交付 `0.2.0` | 对应 srsRAN Project `release_25_10`，提交 `d2f4b70`。原包无 Git 提交记录，使用 `checks/delivery.sha256` 追踪 621 个文件 |
| 成员 PC | 原 pytest 双端合计 1,256 项。迁移后须另存新收集清单 |
| Orin 归档 `group4-orin-20261215-125826` | **已完成并归档**。`stdlib-direct` 分进程调用原测试函数及夹具，NumPy 745 项、CuPy 511 项，合计 1,256 项通过，0 失败，0 跳过 |
| 历史原版 `run_acceptance.py` | 前次缺少 pytest。此前补测时原环境已有 pytest 9.2.0，正式入口通过 745 + 511，0 失败、0 跳过。保留 `orin_acceptance.json` |
| 补充验证 | 两份原性能脚本及 CPU、GPU 单 RB 示例均运行成功。C++ 对照 9/9，仅覆盖 Gold 4 项、低 PAPR 4 项和 PBCH 生成并映射 1 项 |
| 迁移版 | 见[迁移核对](migration.md)。保留原 6 文件，新增 3 项公共调用，每端分别核对。合入后须另记实际 SHA、Orin 自动回归、正式验收 和联调状态 |


原交付记录只作历史基线。读者可在公共检出中通过 [统一框架](../tools/README.md) 核对 585 份原文件和实际执行覆盖，无需交付目录或运行归档。

## 2. 一个迁移 PR 里放什么

首次由 1 号集中接入。下表用于复核文件去向，也可供新模块拆分提交，分支和 PR 参照[协作指南](srsran-cupy-Git协作指南.md)。性能优化另开任务。

| 提交 | 原交付位置 | 目标位置与改动 |
|---|---|---|
| 1 · 源码与来源 | `src/srsran_gpu_sequences/` | `src/srsran_cupy/sequences/` 保留 `gold.py`、`low_papr.py`、`dmrs.py`、`pucch.py`、`grid.py` 及包内相对导入 |
| 1 · 来源 | `README.md`、`docs/转写说明.md`、`NOTICE.md`、`LICENSE-AGPL-3.0.txt`、`upstream_manifest.json` | `docs/modules/sequences.md` 说明范围和调用方式。原始来源与许可材料可归入 `docs/modules/sequences/` 并从说明链接，核对与仓库现有声明的关系 |
| 2 · 公共入口 | 原 `__init__.py` 的分后端导出、`examples/pdsch_one_rb.py` | 在新子包 `__init__.py` 统一分发，示例放 `examples/sequences/pdsch_one_rb.py`。清理旧包导入、手动插入路径及示例自选后端逻辑 |
| 3 · 正确性 | `tests/` 六份测试与 `vector_io.py`、`dmrs_vector_io.py`、`pucch_vector_io.py` | 放 `tests/sequences/`，增加 `__init__.py`，读取器改为包内相对导入。移除旧 `conftest.py` 和 `test_low_papr.py` 中指向个人工程的路径注入 |
| 3 · 数据 | `test_vectors/official/{dmrs,low_papr}/`、`test_vectors/gold/README.md` | 迁到 `tests/vectors/sequences/{dmrs,low_papr,gold}/`，保留原文件名、参数顺序和两份清单。Gold 使用独立递推参考 |
| 3 · 复现 | 原包的下载和提取工具 | 两个提取器在 `tools/vectors/sequences/`。不自动下载，重建输出放 `artifacts/`，pytest 读取已核验的本地输入 |
| 3 · 验收与性能 | `run_acceptance.py`、`benchmarks/benchmark_sequences.py`、`benchmarks/benchmark_dmrs.py` | 原覆盖判定拆到 pytest 与 1 号适配器。性能脚本迁到 `bench/sequences/`，保留输入与计时边界 |

原交付和日志留在内部档案。4 号原声明 NumPy ≥1.26，现有 Orin NumPy 1.24.4 在既有环境完成双端复核。未变更核心依赖。

## 3. 模块说明填写示例

公共入口由 1 号包装并接入测试。原有派生输出、LLR、PUCCH 专用实现继续保留在原作者各子模块。

### 3.1 谁调用，数据如何传递

| 公共函数 | 输入与返回值 | 边界与副作用 |
|---|---|---|
| `gold_bits(c_init, length, offset=0)` | `c_init` 为 0 到 2³¹−1 的整数或非空一维种子批。长度与偏移以比特计。返回逐位 `uint8`，标量输出 `[L]`，批量输出 `[B,L]` | `offset` 从完成 1,600 步预热后计。长度 0 合法。单元素批保留批维。非整数长度抛 `TypeError`，负长度、负偏移、空批或种子越界抛 `ValueError` |
| `gold_xor(data, c_init, offset=0)` | 0/1 比特，种子与偏移同上 | 按原函数生成同长度序列并异或，不接受短块占位值 |
| `low_papr_generate(u, v, n_cs, n_cs_max, m_zc)` | 标量输入返回 `complex64[m_zc]`，前四个参数可广播，批量结果在广播形状末尾加序列长度 | 序列长度沿用 `SUPPORTED_SEQUENCE_SIZES`。保留原参数校验，公共入口随进程后端分发 |
| `dmrs_generate(channel, **config)` | `pbch/pdcch/pdsch/pusch/pucch` 按信道传配置。返回 `ReferenceSignals`，含等长一维 `port/symbol/subcarrier` 三列 `int32` 与 `value` 一列 `complex64` | 坐标从 0 起，顺序与导频一一对应。单时隙配置见下例，其他信道保留原说明和向量参数 |
| `sch_reserved_mask(**config)` | 返回 `bool[14,12*n_rbs]`，`True` 处不能写共享信道数据 | 掩码无端口轴，调用方按端口应用。预留位置与实际写入导频的位置分别检查 |
| `map_reference(refs, grid, *, overwrite=False)` | 对调用方提供的 `complex64[P,S,K]` 网格原地写入并返回同一对象 | 默认拒绝覆盖非零资源。坐标越界、重复或冲突抛 `ValueError`。网格类型错误抛 `TypeError`，其余位置保持原值 |
| `extract_reference(refs, grid)` | 按参考信号原顺序返回一维 `complex64` 采样数组 | 保留输入网格与设备位置。坐标及网格校验沿用原实现 |

上述 Gold 批维表示种子数。网格示例处理单个时隙，端口维始终保留。CuPy 下网格和参考信号数组放在同一 GPU，配置可来自主机。输入检查可能读回标量并同步，整组结果在测试对照处才转回主机。Gold 的 GPU 内核由 4 号在模块内部缓存，调用方持有返回数组。缓存变化由 4 号报告，1 号协调全链路 2 GB 设计目标。

### 3.2 公共入口

见[实际导出](../src/srsran_cupy/sequences/__init__.py)。保留业务参数和默认值，公共调用只在进程启动时选择后端。

```python
"""Group 4 sequence generators, selected by the common backend."""
from srsran_cupy.common import backend
from .gold import gold_bits_cpu, gold_bits_gpu, gold_xor_cpu, gold_xor_gpu
from .low_papr import (
    SUPPORTED_SEQUENCE_SIZES, low_papr_generate_cpu, low_papr_generate_gpu,
)
from .dmrs import (
    dmrs_generate_cpu, dmrs_generate_gpu, sch_reserved_mask_cpu, sch_reserved_mask_gpu,
)
from .grid import (
    ReferenceSignals, map_reference_cpu, map_reference_gpu,
    extract_reference_cpu, extract_reference_gpu,
)

__all__ = [
    "ReferenceSignals", "SUPPORTED_SEQUENCE_SIZES", "gold_bits", "gold_xor",
    "low_papr_generate", "dmrs_generate", "sch_reserved_mask",
    "map_reference", "extract_reference",
]


def gold_bits(c_init, length, offset=0):
    generate = gold_bits_gpu if backend.GPU else gold_bits_cpu
    return generate(c_init, length, offset=offset)


def low_papr_generate(u, v, n_cs, n_cs_max, m_zc):
    generate = low_papr_generate_gpu if backend.GPU else low_papr_generate_cpu
    return generate(u, v, n_cs, n_cs_max, m_zc)


def dmrs_generate(channel, **config):
    generate = dmrs_generate_gpu if backend.GPU else dmrs_generate_cpu
    return generate(channel, **config)


def sch_reserved_mask(**config):
    reserve = sch_reserved_mask_gpu if backend.GPU else sch_reserved_mask_cpu
    return reserve(**config)


def map_reference(refs, grid, *, overwrite=False):
    scatter = map_reference_gpu if backend.GPU else map_reference_cpu
    return scatter(refs, grid, overwrite=overwrite)


def extract_reference(refs, grid):
    gather = extract_reference_gpu if backend.GPU else extract_reference_cpu
    return gather(refs, grid)


def gold_xor(data, c_init, offset=0):
    apply = gold_xor_gpu if backend.GPU else gold_xor_cpu
    return apply(data, c_init, offset=offset)
```

### 3.3 单 RB 示例

```python
from srsran_cupy.common import backend
from srsran_cupy import sequences as seq

xp = backend.xp
allocation = dict(rbs=[0], symbols=[2], dmrs_type=1)
refs = seq.dmrs_generate("pdsch", slot=0, n_id=42, n_scid=0, layers=1, **allocation)
reserved = seq.sch_reserved_mask(n_rbs=1, cdm_groups_without_data=1, **allocation)
grid = xp.zeros((1, 14, 12), dtype=xp.complex64)
grid[0, 2, ~reserved[2]] = 2j
mapped = seq.map_reference(refs, grid)
assert mapped is grid
received = seq.extract_reference(refs, grid)
assert len(refs) == 6
xp.testing.assert_array_equal(refs.subcarrier, xp.arange(0, 12, 2))
xp.testing.assert_array_equal(received, refs.value)
xp.testing.assert_array_equal(grid[0, 2, 1::2], xp.full(6, 2j))
```

2、4 号需确认 Gold 与扰码的分工，原 `gold_xor` 只接收 0/1，特殊占位值交给双方另行约定。4、5 号可先用理想接收网格核对导频位置和提取顺序。4、9 号核对资源预留、端口顺序和数据写入。以上联调均待双方确认，示例本身只覆盖 4 号内部操作。

## 4. 保留原测试，再验证公共入口

### 4.1 让每个进程执行正确的用例

1. 在 `tests/sequences/test_gold.py`、`test_low_papr.py` 等文件中，原本固定调用 CPU 或 GPU 的测试分别标 `@pytest.mark.cpu`、`@pytest.mark.gpu`。GPU 对照测试内仍可使用 CPU 独立参考。将装饰器中的设备探测推迟到 GPU 夹具运行时。
2. 对 `test_grid.py`、`test_dmrs.py`、`test_dmrs_official.py` 和 `test_pucch.py` 中原本枚举两端的夹具，给参数分别加标记。以下为 `test_dmrs_official.py` 的替换示例，原 `test_official_dmrs(backend, case, request)` 可以继续解包四个对象并记录 `request.node.user_properties`。
3. 原来仅在 CPU 侧统计的纯覆盖检查可标 `cpu`。两端都要核对实际向量集合。新增公共调用测试不标后端，分别进入两个进程。

```python
@pytest.fixture(scope="module", params=[
    pytest.param("cpu", marks=pytest.mark.cpu),
    pytest.param("gpu", marks=pytest.mark.gpu),
])
def backend(request):
    assert runtime.GPU == (request.param == "gpu")
    return runtime.xp, seq.dmrs_generate, seq.map_reference, seq.extract_reference
```

完整导入和断言见[官方 DMRS 测试](../tests/sequences/test_dmrs_official.py)。`runtime` 为公共后端，`seq` 为公共序列包。

### 4.2 补公共入口测试

[新增测试](../tests/sequences/test_public.py)将非零偏移传到底层，检查标量、单元素批、异或、低 PAPR 长序列独立公式和单 RB 数据保护。公共测试不标后端。先核对原文件计数，再将下列 3 项加入两个后端的覆盖清单。

```python
import numpy as np

from srsran_cupy import sequences as seq
from srsran_cupy.common import backend
from .test_gold import official_reference_gold
from .test_low_papr import _reference_long


def test_offset_and_batch():
    xp = backend.xp
    expected = official_reference_gold(0x1ACE1, 255, offset=7)
    for seed, shape in [(0x1ACE1, (255,)), ([0x1ACE1], (1, 255))]:
        bits = seq.gold_bits(seed, 255, offset=7)
        assert isinstance(bits, xp.ndarray) and bits.dtype == xp.uint8 and bits.shape == shape
        np.testing.assert_array_equal(backend.to_host(bits), expected.reshape(shape))
        xp.testing.assert_array_equal(seq.gold_xor(bits, seed, 7), xp.zeros_like(bits))


def test_low_papr():
    x = seq.low_papr_generate(5, 1, 2, 8, 48)
    assert isinstance(x, backend.xp.ndarray) and x.dtype == np.complex64 and x.shape == (48,)
    np.testing.assert_allclose(backend.to_host(x), _reference_long(5, 1, 2, 8, 48), rtol=0, atol=2e-6)


def test_one_rb():
    xp = backend.xp
    allocation = dict(rbs=[0], symbols=[2], dmrs_type=1)
    refs = seq.dmrs_generate("pdsch", slot=0, n_id=42, n_scid=0, layers=1, **allocation)
    reserved = seq.sch_reserved_mask(n_rbs=1, cdm_groups_without_data=1, **allocation)
    assert isinstance(reserved, xp.ndarray) and reserved.dtype == xp.bool_
    grid = xp.zeros((1, 14, 12), dtype=xp.complex64)
    grid[0, 2, ~reserved[2]] = 2j
    assert seq.map_reference(refs, grid) is grid
    assert len(refs) == 6
    xp.testing.assert_array_equal(refs.subcarrier, xp.arange(0, 12, 2))
    xp.testing.assert_array_equal(seq.extract_reference(refs, grid), refs.value)
    xp.testing.assert_array_equal(grid[0, 2, 1::2], xp.full(6, 2j))
```

## 5. 对照清单、覆盖和误差

### 5.1 文件与输入

从 `tests/sequences/dmrs_vector_io.py` 定位数据时，使用 `Path(__file__).resolve().parents[1] / "vectors" / "sequences" / "dmrs"`。低 PAPR 读取器使用同级的 `low_papr`。将 `from dmrs_vector_io import ...` 改成 `from .dmrs_vector_io import ...`，并检查读取器函数内部对 `pucch_vector_io` 的导入。

以下是 0.2.0 两份原始清单按文件字节计算的 SHA-256。先按主规范第 2.2 节配置 Git 属性，再从干净检出核对。DMRS 读取器还会将 CRLF 转为 LF 后检查内置摘要，保留这一步。低 PAPR 清单的原始换行也应保留。

```text
e00a27f247247d664f7133f9c2b9c4d11159842be0779e356f8585780d282311  tests/vectors/sequences/dmrs/manifest.json
496c9f9ec54af795e2a22368bb5650054ad7367a06156214c903fdbb44849f99  tests/vectors/sequences/low_papr/manifest.json
```

两份清单分别核对 DMRS 458 个 `.dat`、5 个参数头及低 PAPR 118 个 `.dat`、1 个参数头。逐文件检查长度和摘要。原 Orin 归档已核对提取后的向量和同版参数头，当时未独立核验外层 `phy_testvectors.tar`。本次核对见[数据来源](vectors.md)。Gold 用例可按 `gold/0x1ACE1/offset7/length255` 记录，DMRS 用例可用信道和清单原文件名标识。

### 5.2 保留原验收逻辑

| 原文件 | Orin NumPy 项 | Orin CuPy 项 | 迁移时逐项对照 |
|---|---:|---:|---|
| `test_gold.py` | 71 | 16 | 每端 4 个种子 × 5 种偏移 × 3 种长度共 60 组递推，另含派生输出、异或和错误输入 |
| `test_low_papr.py` | 141 | 8 | 每端 118 组官方向量，保留独立公式、广播、边界及单位幅度检查 |
| `test_dmrs.py` | 37 | 8 | 单 RB 已知值、多端口、预留资源与边界配置 |
| `test_dmrs_official.py` | 459 | 458 | 每端 PBCH 38、PDCCH 60、PDSCH 192、PUSCH 144、PUCCH 24，共 458 组 |
| `test_grid.py` | 12 | 12 | 顺序、原地写入、提取、越界、重复和冲突 |
| `test_pucch.py` | 25 | 9 | 跳频、符号位置、格式及异常输入 |
| **原版合计** | **745** | **511** | **双端 1,256 项，保留逐项映射，新增公共入口测试另计** |

- **Gold** 取种子 `0, 1, 0x1ACE1, 2**31-1`，偏移 `0, 2, 3, 5, 7`，长度 `255, 512, 768`，要求逐比特相同。GPU 一批包含 4 个种子。低 PAPR 的 GPU 单项内部遍历 118 组，必须记录各组执行结果。
- **低 PAPR** 官方文件对照使用 `rtol=0, atol=1e-5`，短序列及长度 30 的原公式验证保留 `1e-6`，长序列独立参考保留 `2e-6`。各断言按原测试分别执行。
- **DMRS** 坐标逐项相等，复数基准 `rtol=0, atol=1e-6`。PUSCH 头文件增益 `g` 与 √2 有差异，保留原样本限值 `1e-6 + abs(g - √2)` 和原功率判据，再以精确 √2 重新生成，按 `1e-6` 核对。PDSCH 另测预编码归一化还原，PDCCH 保留原文件顺序的网格核验，所有信道保留零值位置与提取检查。
- **完整性** 保留原覆盖检查，如 11 组带 `n_rs_id`、PDSCH 层数 1–4 和 PUCCH 格式 2/3/4。原 `run_acceptance.py` 的六文件覆盖、真实 GPU、双端各信道计数、无失败且无跳过由 pytest 与 1 号汇总共同判定。保留原始记录数、导频数、最大误差及失败 ID。仅 CPU 的 PR 检查只报告 CPU 状态。

## 6. 从干净检出复跑

从仓库根目录安装测试依赖，见 [README](../README.md)。没有 GPU 时执行第一组，其余标明待测。

```bash
SRSRAN_CUPY_BACKEND=numpy python -m pytest --collect-only -q -m "not gpu" tests/sequences/
SRSRAN_CUPY_BACKEND=numpy python -m pytest -q -ra -m "not gpu" tests/sequences/
PYTHONPATH=src SRSRAN_CUPY_BACKEND=numpy python examples/sequences/pdsch_one_rb.py
```

```bash
SRSRAN_CUPY_BACKEND=cupy python -m pytest --collect-only -q -m "not cpu" tests/sequences/
SRSRAN_CUPY_BACKEND=cupy python -m pytest -q -ra -m "not cpu" tests/sequences/
PYTHONPATH=src SRSRAN_CUPY_BACKEND=cupy python examples/sequences/pdsch_one_rb.py
```

**1 号注册信息。** `group4` 对应 `srsran_cupy.sequences`、`tests/sequences/`、`tests/vectors/sequences/`、`bench/sequences/`。适配器读取两端的 pytest 明细及第 5 节的预期覆盖，核对实际包路径、后端与输入摘要。从根目录分步执行，先通过正确性，再测性能。

```bash
python -B tools/run_tests.py --modules group4 --backend both --no-bench
python -B tools/run_tests.py --modules group4 --backend both --no-cpp --warmup 5 --repeats 20
```

同一设备上比较 NumPy 与 CuPy，记录输入、批量、预热 5 次、重复 20 次、同步和回传范围。原性能脚本使用含回传的端到端均值，统一框架使用同步中位数。Gold 种子、低 PAPR 参数沿用主机输入，函数内部的设备拷贝在计时内，两种加速比分栏。资源统计写明内存池在用峰值及排除范围。可选 C++ 对照须单列可比用例、精度和缓冲区复用方式。

## 7. PR 与验收记录

在[模板](../.github/PULL_REQUEST_TEMPLATE.md)关联 `Refs #6`，附原交付版本、[向量旁表](../tests/vectors/sequences.json)、本次提交、命令、每端计数和双端原始输出位置。分开记录 745 → 748 与 511 → 514，解释新增项。性能仅覆盖 Gold 四项、低 PAPR 四项、PBCH 生成与映射一项。记录实际输入摘要和同步范围。上游接口确认、合入 SHA、Orin 自动回归、合入后的正式验收 各占独立栏，未完成的项目保留待测。
