# 3 号 OFDM 兼容性移交

算法、优化路径、独立参考和向量来自 3 号 `9b495c0`。1 号接入端口包装、pytest、向量隔离与统一报告。基点之后的文档和 CI 变动单列。原单端口和批量方法、CUDA Graph 保留，见 [OFDM 说明](../ofdm.md)。

```python
from srsran_cupy.common.backend import xp
from srsran_cupy.lower_phy import OfdmModulator, OfdmDemodulator, modulate_grid, demodulate_grid

grid = xp.zeros((1, 14, 144), dtype=xp.complex64)
grid[0, 2, 13] = 1j
samples = modulate_grid(OfdmModulator(1, 12, 256), grid, 1)
restored = demodulate_grid(OfdmDemodulator(1, 12, 256, scale=1/256), samples, 1)
xp.testing.assert_allclose(restored, grid, rtol=1e-5, atol=1e-5)
```

调用 `modulate_grid` 和 `demodulate_grid` 前，请把输入准备为当前后端的数组（CPU 使用 `numpy.ndarray`，GPU 使用 `cupy.ndarray`），类型为 `complex64`。不接受普通 Python 列表。主机与设备之间的数据传输由调用方显式完成。

包装函数最后一项为 `slot_idx=0`。调制接收单时隙 complex64 [P,S,K]，返回 [P,T]，解调反向。单端口也保留 P 轴。T 由配置、CP 和时隙确定。原对象按实例持有复用资源，调用方在同一设备复用实例，批量与单时隙独立比较。

[向量旁表](../../tests/vectors/lower_phy.json)覆盖原 ofdm_mod、ofdm_dem 共 100 个文件。每端调制和解调各 25 组，最大绝对误差须小于参考峰值除以 4096 与下限的较大值，两个下限分别为 1e-6、1e-5。保留长度校验。独立测试 10 / 12 项，另加两项向量入口和两项端口回环，合计 14 / 16 项。

请 3 号复核一、二端口顺序、旧 API 及优化分支。用 `python -I -B bench/verify.py --output artifacts/ofdm-review` 复核原 A/B 套件，每次指定新路径。OFDM 的 20 次预热与 100 次重复建议独立跑三轮。与 4 号的[单端口导频回环](../../tests/integration/test_dmrs_ofdm.py)覆盖首尾 RB 与两个符号。上层批量如何分派由链路方确认。

## 独立复核

在根目录准备 [Python 3.10 环境](../../README.md)，按可用设备执行。必测项不允许跳过。覆盖、设备检查和三方计时见[统一框架](../../tools/README.md)，本轮实测见[迁移记录](../migration.md)。

~~~bash
SRSRAN_CUPY_BACKEND=numpy python -m pytest -q -ra -m 'not gpu' tests/lower_phy
SRSRAN_CUPY_BACKEND=cupy python -m pytest -q -ra -m 'not cpu' tests/lower_phy
python -B tools/run_tests.py --modules group3 --backend both --no-bench
~~~
