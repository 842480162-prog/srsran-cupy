# OFDM：接口、复测与判据

## 在 Orin 上运行

请沿用原来的 NumPy 1.24.4 / CuPy 12.3.0 虚拟环境和 15 W 模式。不需要 root，不安装依赖，不设置频率，不涉及 RF。把离线包解压到新目录，在 `ofdm-retest/` 下执行（完整 git clone 也可直接在根目录执行第二行）：

```bash
sha256sum -c SHA256SUMS  # 仅离线包
/path/to/.venv/bin/python -I -B bench/verify.py
```

把最后打印的 `ofdm-results-*.zip` 回传。结果保留原始耗时、摘要、正确性日志、版本、源码与输入 SHA-256 以及可读的功耗模式和频率/温度边界快照。快照不是 kernel 全程频率，也不是能耗测量。不要公开本地失败日志中的机器路径。程序不覆盖已有结果；失败也会尝试打包，请保留失败包。

- 默认强制分别在 NumPy、CuPy 两个独立进程环境跑各项；没有 GPU 或导入失败不得报成 GPU 通过。无 CUDA 的开发机可用 `--cpu-only`，成功标记 `CPU_ONLY_PASS`。
- 若板上不支持捕获，先保留失败包，再加 `--no-graph` 复测。缺失 CuPy 捕获 API 时记录跳过原因；仅在 `cupy.json` 有 `graph` 计时且 GPU 单测未跳过时才算重放实测。
- 若克隆历史不含 `d0fd0c7`，请补全历史或用离线包。`python -I bench/pack.py ../ofdm-retest.zip` 可从带有完整历史的本地仓库按 HEAD 打离线包，含旧 OFDM 源码、当前实现和向量，不含第三方实验脚本。GitHub 的 Download ZIP 不含旧版。

### 可选三方复测（已具备原实验框架时）

在可写的新目录执行，脚本参数指向已有的**可信**实验环境，其中应有 `.venv/`、`tools/run_tests.py`、`tools/cpp/` 和 `srsRAN_Project-release_25_10/`：

```bash
bash /path/to/ofdm-retest/bench/threeway.sh /path/to/lab-root
```

脚本会在当前目录创建独立工作区，复制需要的本地测试源码、当前实现与向量，链接已有虚拟环境和上游源码。原实验仓库不切分支、不覆盖文件。三次独立启动 `tools/run_tests.py --modules group3 --backend both --warmup 20 --repeats 100`，检查三端四个用例的哈希、状态与样本数，生成 `ofdm-threeway.results.zip`（请在不同空目录分别执行）。只回传结果 ZIP，不要分享临时工作区。若本地实验框架结构不同，请按原框架约定在独立副本里运行同一命令，回传三轮 `numpy.json`、`cupy.json`、`cpp.json` 和版本信息。公开仓库没有附带实验室的 C++ 工具。此脚本已用模拟目录测试封装流程，仍需在实验室用实际 C++ 环境验证。

### 测什么、怎样算通过

1. `tests/lower_phy/test_ofdm_vectors.py`：调制和解调各 25 组。输入、输出样本数和端口、RE 唯一性、坐标边界严格检查，不裁剪补齐。调制参考网格先按 cbf16 round-to-nearest-even 量化。沿用项目原判据：最大绝对误差必须小于 max(参考峰值/4096, 下限)，调制下限 1e-6、解调 1e-5。
2. `tests/lower_phy/test_ofdm.py`：独立直接 DFT 和 IDFT 求和（不用 FFT）、随机 CP 样本的提前窗口、相位和负缩放、频谱两端与 DC、CP 逐样本复制、普通和扩展 CP、30 个固定种子随机回环、跨子帧变长多端口、错误输入、结果所有权、调频后重建、跨流隔离、预热后设备输入不再通过 `xp.asarray` 上传主机表、Graph 重放更换输入。直接 DFT 比较 atol=8e-6、rtol=2e-6；其他常规对照 atol=1e-5、rtol=2e-6。GPU 专用测试在 CPU 明确跳过。
3. `bench/ofdm_ab.py`：比较同一后端的旧实现 `d0fd0c7` 和新版，共用当前后端加载器；只执行匹配固定 SHA-256 的旧模块。以 NumPy 随机种子 3003、cbf16 量化网格和原解调输入 6/9 重建四个单时隙用例，逐个比对 `bench/inputs.json` 中的历史 SHA-256。μ=1，普通 CP，3.5 GHz，slot 0，调制 scale=1，解调 scale=1/N，提前窗口 0。各项先与旧版校验再计时。Graph 重放包含安全的设备输入和输出副本。2×2 是一次处理两时隙、两端口的整批耗时（同一输入重复，按各时隙相位独立核对），不是单时隙延迟。独立单测另用各端口不同的数据。
4. `bench/verify.py` 汇总上面三项，所有强制检查退出码为 0 才能通过。基准每项每轮预热 20 次，测 100 次，三轮交替正反顺序，在同一进程内合并 300 个原始值，给出中位数、p95、p99 和最大值。GPU 用同一非阻塞流，输入驻留；预热后同步，每个计时样本在调用返回后同步，用墙钟计入 Python 调度、内部操作和结果分配，排除对象构造、外部上传、下载、Graph 捕获本身。不是纯 kernel 时间。单独运行示例：

```bash
python -I bench/ofdm_ab.py --backend cupy --batch --output gpu.json
```

`PASS` 是正确性与测量完成，不是实时性认证。对照时分开比较中位数与 p95；加速比用同设备、同输入、同后端的旧版耗时除以新版耗时。GPU 桌面结果不得当作 Orin 数据，批处理摊销不能替代单次延迟。实验室 C++ 用预分配和 cbf16 网格，与 Python 输出 complex64 有差异，须注明接口边界。新旧不同运行建议记录其他负载和功耗模式。

## 桌面验证记录（不是 Orin 测量）

2026-12-12，Windows x64，RTX 3050 Laptop 4 GB，Python 3.8.20、CuPy 12.3.0、NumPy 1.24.4、CUDA runtime 11.8。下表取一次完整 `verify.py`，按上文口径合并三轮。单位 ms，单元格为中位数 / p95；批量为两时隙 × 两端口的整批耗时。所有 GPU 项都逐次同步，硬件与主机负载会影响结果。

| 用例 | 旧 CuPy | 新 CuPy | 新 Graph | 新批量 |
|---|---:|---:|---:|---:|
| 512 调制 | 4.767 / 5.759 | 0.308 / 0.421 | 0.324 / 0.519 | 0.324 / 0.480 |
| 512 解调 | 2.240 / 2.863 | 0.324 / 0.493 | 0.311 / 0.469 | 0.325 / 0.426 |
| 4096 调制 | 4.799 / 5.700 | 0.296 / 0.474 | 0.310 / 0.513 | 0.318 / 0.449 |
| 4096 解调 | 5.872 / 7.075 | 0.332 / 0.533 | 0.349 / 0.599 | 0.335 / 0.582 |

CuPy 与 NumPy 均通过 50/50；12 项独立测试在 GPU 全通过，CPU 通过 10 项并跳过 2 项 GPU 专用检查。另在 Linux x86_64、Python 3.10、NumPy 1.24.4 验证 CPU 完整流程。此处针对 GPU 优化，并非所有 CPU 用例更快：Windows NumPy 4096 点调制中位数由 5.165 ms 升至 5.524 ms。Graph 的收益不稳定，默认不开启。桌面数据只比较同机新旧实现，不与其他机器上的 C++ 数据计算比值，也不据此推断 Orin 实时性。

## 调用约定

保留单端口 `modulate_slot(grid, slot_idx)` / `demodulate_slot(samples, slot_idx)`；批量形状固定如下：

```python
import sys
sys.path.insert(0, 'src')
from srsran_cupy.lower_phy import xp, OfdmModulator, OfdmDemodulator

m = OfdmModulator(2, 24, 512, center_freq_hz=3.5e9)
d = OfdmDemodulator(2, 24, 512, scale=1/512, center_freq_hz=3.5e9,
                    window_offset=8)
grid = xp.ones((5, 2, 14, 288), dtype=xp.complex64)
wave = m.modulate_batch(grid, slot_idx=3)
assert wave.shape == (2, sum(m.get_slot_size(i) for i in range(3, 8)))
rx = d.demodulate_batch(wave, slots=5, slot_idx=3)
assert bool(xp.allclose(rx, grid, atol=1e-5))
```

- 网格 `[连续时隙, 端口, 符号, 子载波]`，时域 `[端口, 各槽采样数之和]`。无补零、无缝拼接，跨子帧时 CP 和相位从子帧起点重新计算。单时隙接口仍是二维网格和一维时域，不隐式猜测端口维。返回值都是独立的连续 `complex64` 数组。建议直接传入连续设备数组；输入类型、布局或设备不匹配可能产生额外复制。
- 支持 μ=0…4；扩展 CP 仅 μ=2。FFT 长度大于 12 × RB 且不超过 65536；应选能精确表示标准 CP 的采样率（例如 128 的整数倍）。窗口偏移为非负整数，小于最短 CP。批量端口数 × 时隙数 × 符号数不超过 65535，索引受 int32 限制；实际需按板上内存进一步分批。
- GPU 以设备、流、固定形状和配置区分缓存，最多保留四组形状。同组不同起始时隙共享 cuFFT 计划和两块工作区，子帧内各起点的 CP 偏移、相位与窗口表首次使用时准备。切换中心频率调用 `set_center_frequency(hz)`；其他参数变化请新建对象。同一对象不供多个主机线程并发改配置；跨流交接数据由调用方同步。
- TX：映射与清零合为一个 kernel，cuFFT 逆变换不归一化，最后一次 kernel 完成相位、缩放、CP 和有效体写入。RX：用短偏移表取窗，cuFFT 正变换，再一次 kernel 做子载波提取及相位、窗口、缩放补偿。CPU 保留独立 NumPy 路径。

### 可选 CUDA Graph

仅用于固定形状、固定时隙、单端口，必须在同一设备和非阻塞流上捕获并重放。切换中心频率后重捕获。Graph 会额外保留专用工作区及输入、输出缓冲；复制与调度的开销不一定值得，因此默认使用普通接口。

```python
# 接上例，在 CuPy 后端运行；在流内创建输入，避免跨流依赖。
with xp.cuda.Stream(non_blocking=True) as stream:
    graph = m.capture_slot(slot_idx=3)
    x = xp.ones((14, 288), dtype=xp.complex64)
    y = graph.replay(x)
    z = graph.replay(-x)  # 不会修改 y
    stream.synchronize()
```
