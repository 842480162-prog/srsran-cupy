# 首批模块迁移与验证

首次迁移以公共主线 `d45f48b` 为基点，评审期间同步了 [PR #14](https://github.com/Triwalt/srsran-cupy/pull/14) 合入后的 `1e19889`。1 号负责公共接口、统一框架、CI、集成与板上复测。3、4、7 号保留算法及原测试的维护权，待各作者复核后接管。6 号 LDPC 待接入，后续通过独立 PR 提交，暂不开展与公共 CRC 的跨模块验证。其余接入安排见[路线图](architecture-and-roadmap.md)。

## 变更与复核重点

- [3 号 OFDM](modules/lower_phy.md)保留已有单端口、批量、Graph 和独立数学参考。补充带端口的单时隙调用，逐组核对 25 个调制与 25 个解调输入。作者复核端口顺序和旧接口。
- [4 号序列](modules/sequences.md)从 0.2.0 迁入。保留独立 Gold 递推、低 PAPR 公式与全部 DMRS 坐标、增益及功率断言。作者复核种子批量、偏移、PUSCH 增益和映射保护。
- [7 号公共编码](modules/channel_coding.md)保留 9 个 unittest 方法，按内部 458 次输入逐项记录，另测公共 CRC 和 UCI 批量回环。作者复核特殊占位值、Polar 各阶段与无效路径。
- 新的[联调测试](../tests/integration/test_dmrs_ofdm.py)在 12 RB 网格的首尾 RB、两个符号映射 24 个 PDSCH 导频。通过公共 OFDM 调制、解调，检查整个网格和提取顺序。完整 PDSCH/PUSCH 链路另行验收。

## 评审期间的联调

[9 号处理器](modules/channel_processors.md)已纳入全仓 pytest，统一框架仍单独核验 3、4、7 号。新增[联调用例](../tests/integration/test_processor_bridges.py)检查 4 号 Gold 和 7 号 CRC 的调用及后端，并将该路径的弃用警告视为失败。CRC 位移量先以 int32 递减生成，再转为 uint32，避免将负步长直接转换为无符号数。下方历史测试和计时保留对应提交的原始范围。

## 复现与环境

从[干净检出](../README.md)按[统一框架](../tools/README.md)准备环境。Python 3.10.21 的本地环境使用 NumPy 1.24.4 和 pytest 9.2.0，未安装 CuPy。显式请求 CuPy 时，公共导入和统一框架均返回非零。原 OFDM CPU A/B 及自包含离线包复测通过。[数据来源与复核](vectors.md)记录文件范围与重建方式。

Orin NX 8 GB，15 W，Python 3.10.12、NumPy 1.24.4、CuPy 12.3.0、CUDA Runtime 12.9、驱动 API 12.6、pytest 9.2.0、g++ 11.4。保留原环境，独立目录运行。首轮 `b3ad3ae` 在已经安装 CuPy 的板上执行 NumPy 全仓套件时有 1 项失败。Gold 模块在导入时加载 CuPy，违反 CPU 隔离检查。`6ed70e4` 将导入延后到 GPU 调用，新增独立进程回归测试，计算逻辑和原断言不变。

在板上激活已有环境，设置 UPSTREAM 指向同版官方源码后运行以下命令。第二个命令组保留三轮 OFDM 计时，独立 A/B 及另外两组的比较。

```bash
SRSRAN_CUPY_BACKEND=numpy python -B -m pytest -q -ra -m 'not gpu'
SRSRAN_CUPY_BACKEND=cupy python -B -m pytest -q -ra -m 'not cpu'
python -B tools/run_tests.py --no-bench
```

```bash
export SRSRAN_UPSTREAM_ROOT="$UPSTREAM"
bash bench/threeway.sh
python -I -B bench/verify.py
python -B tools/run_tests.py --modules group4 --backend both --warmup 5 --repeats 20
python -B tools/run_tests.py --modules group7 --backend both --warmup 5 --repeats 20
```

## 候选代码回归结果

2026-12-15 在 Orin 独立检出 `6ed70e4aa7091b56b2757f0911c9dda38bf1f4dd`。以下为此次回归，首次失败及修复后的结果分别留档。

| 范围 | NumPy 通过 / 选中 | CuPy 通过 / 选中 | 内部覆盖 |
|---|---:|---:|---|
| OFDM | 14/14 | 16/16 | 每端调制、解调各 25 组，另跑原 A/B、批量与 GPU Graph |
| 序列及映射 | 748/748 | 514/514 | 每端 DMRS 458、低 PAPR 118、Gold 60，含 3 项公共调用测试 |
| 公共编码 | 10/10 | 10/10 | 9 个原方法、458 次输入，另加 1 项公共调用 |
| 公共、框架与联调 | 25/25 | 25/25 | 2 项后端、22 项框架、1 项 DMRS 与 OFDM 回环 |
| **全仓** | **797/797** | **565/565** | 每端共收集 1,310 项，分别排除 513 和 745 项，选中项无失败、无跳过 |

每端另有 461 个 pytest 子测试通过，未加到全仓总数。注册模块由默认调度另跑一次并按用例 ID 与全仓比对，不重复计数。本机干净检出同样通过 797 项 CPU 测试。板上公共示例、数组后端、设备实算和 19 个已安装包的前后清单均已核对。

- OFDM 最大绝对误差按原日志精度，调制两端均为 1.06e-3，解调分别为 6.87e-6 和 6.96e-6。每组均严格小于该组原阈值。
- DMRS 依次覆盖 PBCH 38、PDCCH 60、PDSCH 192、PUSCH 144 和 PUCCH 24 组。两端头文件增益下最大绝对误差均为 1.37621e-5，来自 PUSCH。按[原增益差判据](srsran-cupy标准模块接入范例-4号序列与DMRS.md)和精确 √2 双检，后者最大误差 1.333e-7。Gold 逐位一致，低 PAPR 官方向量绝对误差上限 1e-5。
- 公共编码两端内部输入摘要同为 `19b50828fb08026bfafb59826030f6d22b33994ed1fe293ceef6bee060ce70af`。CuPy 报告 105 条整数越界转换弃用警告，其中原测试 101 条、公共测试 4 条。这是修复前的记录。

## 同机计时

29 项均通过三方输入匹配和 C++ 预检。16 项 CuPy 延迟低于 NumPy。倍数取 NumPy 与 CuPy 的同步墙钟中位耗时之比。OFDM 每轮预热 20 次，三轮各 100 次合并 300 个样本。其余用例预热 5 次、测 20 次。预置输入与外部校验回传在计时外，内部开销计入。C++ 精度、组合方式和传输边界见[框架说明](../tools/README.md)。

| 模块 | GPU 较快项 / 总数 | 倍数范围 | 正确性阶段池峰值 MiB | 计时结束池预留 MiB |
|---|---:|---:|---:|---:|
| OFDM | 4/4 | 1.514–6.668 | 4.30 | 5.83 |
| 序列及映射 | 6/9 | 0.196–13.881 | 2.14 | 18.47 |
| 公共编码 | 6/16 | 0.063–8.204 | 1.32 | 6.62 |

分进程池统计不含 CUDA 上下文和非池分配。各用例的结果不能推断整条链路的加速比或常驻显存。

| 模块 | 用例 | 操作 | NumPy ms | CuPy ms | C++ ms | 倍数 |
|---|---|---|---:|---:|---:|---:|
| group3 | RB=24, N=512 | modulate | 0.2318 | 0.1531 | 0.0815 | 1.514 |
| group3 | RB=24, N=512 | demodulate | 0.2300 | 0.1432 | 0.0889 | 1.606 |
| group3 | RB=192, N=4096 | modulate | 1.7247 | 0.2587 | 0.8269 | 6.668 |
| group3 | RB=192, N=4096 | demodulate | 1.7156 | 0.2649 | 0.8874 | 6.477 |
| group4 | B=1, N=768 | gold_bits | 20.7807 | 1.4970 | 0.0008 | 13.881 |
| group4 | B=1, N=144 | low_papr | 0.2690 | 1.3725 | 0.0027 | 0.196 |
| group4 | B=32, N=768 | gold_bits | 21.7891 | 1.6423 | 0.0295 | 13.267 |
| group4 | B=32, N=144 | low_papr | 0.9609 | 2.1877 | 0.1117 | 0.439 |
| group4 | B=128, N=768 | gold_bits | 23.7964 | 2.6480 | 0.1536 | 8.987 |
| group4 | B=128, N=144 | low_papr | 2.9306 | 2.9594 | 0.4639 | 0.990 |
| group4 | B=1024, N=768 | gold_bits | 50.8811 | 3.9760 | 1.2734 | 12.797 |
| group4 | B=1024, N=144 | low_papr | 26.6650 | 5.6939 | 3.7205 | 4.683 |
| group4 | PBCH PCI=42 SSB=1 Lmax=4 | pbch_generate_map | 16.3809 | 5.4556 | 0.0010 | 3.003 |
| group7 | A=11, E=58, batch=1 | encode | 0.0613 | 0.7114 | 0.0003 | 0.086 |
| group7 | A=11, E=58, batch=1 | decode | 2.4631 | 5.7433 | 0.0673 | 0.429 |
| group7 | A=11, E=58, batch=32 | encode | 0.0789 | 0.6608 | 0.0081 | 0.119 |
| group7 | A=11, E=58, batch=32 | decode | 4.4449 | 11.8581 | 2.2253 | 0.375 |
| group7 | A=20, E=312, batch=1 | encode | 0.2685 | 4.2503 | 0.0021 | 0.063 |
| group7 | A=20, E=312, batch=1 | decode | 5.2261 | 3.6521 | 0.0088 | 1.431 |
| group7 | A=20, E=312, batch=32 | encode | 0.4302 | 3.5874 | 0.0639 | 0.120 |
| group7 | A=20, E=312, batch=32 | decode | 5.9240 | 3.6272 | 0.2899 | 1.633 |
| group7 | A=360, E=1200, batch=1 | encode | 0.7824 | 8.9438 | 0.2005 | 0.087 |
| group7 | A=360, E=1200, batch=1 | decode | 38.2522 | 5.3394 | 0.4432 | 7.164 |
| group7 | A=360, E=1200, batch=32 | encode | 1.8903 | 7.3292 | 6.3375 | 0.258 |
| group7 | A=360, E=1200, batch=32 | decode | 43.9929 | 5.3623 | 14.9148 | 8.204 |
| group7 | A=1013, E=3000, batch=1 | encode | 1.1771 | 10.1915 | 0.0244 | 0.116 |
| group7 | A=1013, E=3000, batch=1 | decode | 59.9549 | 9.0616 | 0.1285 | 6.616 |
| group7 | A=1013, E=3000, batch=32 | encode | 2.4871 | 8.5320 | 0.9300 | 0.292 |
| group7 | A=1013, E=3000, batch=32 | decode | 68.3305 | 9.3284 | 4.2774 | 7.325 |

## 评审与后续

公共接口、CI 方案及模块说明仍待团队评审。GitHub Actions、Orin 自动回归、Python 3.8 的 OFDM 提示任务及合入后复测均需单列。完整链路、常驻显存目标与 RFSoC 留待后续验证。本表不作为未来主线提交的实测。
