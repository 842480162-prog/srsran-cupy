# 9 号共享信道处理器

[任务 #11](https://github.com/Triwalt/srsran-cupy/issues/11) 的首批接入覆盖资源坐标和单时隙 OFDM 无噪声回环。完整 PDSCH 发送、PUSCH 接收、离线对端和官方信道向量仍待接入。

## 从仓库根目录复跑

使用装有 NumPy 的 Python，验证 GPU 时另需匹配设备的 CuPy。下面的脚本由主线 CPU 工作流按目录发现，也能用 pytest 收集。

```powershell
$env:SRSRAN_CUPY_BACKEND = 'numpy'
python -I -B tests/channel_processors/test_offline.py
$env:SRSRAN_CUPY_BACKEND = 'cupy'
python -I -B tests/channel_processors/test_offline.py
```

## 资源与波形

在已安装项目或已把 src 加到导入路径的环境中运行以下示例。

```python
from srsran_cupy.common.backend import xp
from srsran_cupy.channel_processors import OfflineSlot, plan_resources

cfg = dict(direction="pdsch", cp="normal", dmrs_type=1, modulation="QPSK",
           nof_layers=1, cdm_groups_without_data=2, grid_n_rb=26,
           bwp_start_rb=1, bwp_size_rb=25, rb_start=23, rb_count=2,
           start_symbol=2, nof_symbols=12, dmrs_symbols=[2])
plan = plan_resources(cfg)
assert plan.total_bits == 528  # 此例没有额外预留位置
grid = xp.zeros((1, 14, 312), dtype=xp.complex64)
grid[0, plan.data_l, plan.data_k] = 1j
trace = OfflineSlot(0, 26, 512).roundtrip(grid, slot_idx=10)
xp.testing.assert_allclose(trace.rx_grid, grid, rtol=1e-5, atol=1e-5)
```

配置字典来自主机。仅支持普通 CP、连续 PRB、type 1 DMRS、QPSK 至 256QAM。下行按 1–4 层依次分配 DMRS 端口，上行按单层计算，接收端口数不增加数据容量。rb_start 相对 BWP。可选 reserved 列表中的 rb_begin、rb_end 使用从 Point A 起算的绝对 RB，按 rb_stride 取左闭右开区间，symbols 和 re_offsets 指定符号及块内偏移。预留位置只影响数据。导频坐标表示实际导频位置，CDM 保留范围可大于导频占用范围。

坐标均为当前后端的 int32 数组。data_l 和 data_k 是一维配对坐标，先符号后子载波。dmrs_l 在各发送端口间共用，dmrs_k 每个发送端口一行。上行 total_bits 包含 UCI 资源，保留 DC 对应的位置。生成坐标时 nonzero 可能引起同步。

OfflineSlot(numerology, grid_n_rb, dft_size) 复用 3 号的两个 OFDM 实例，同一设备上串行调用。roundtrip 接收连续 complex64[P,14,12*grid_n_rb] 和从零起算的 slot_idx。发送端加一个时隙轴，接收端以 1/N 缩放并移除时隙轴。单位信道下 samples 为 complex64[P,T]。tx_grid 引用输入，samples 和 rx_grid 由调用者持有。trace.save(path) 显式拷回主机，写入新 NPZ，拒绝覆盖。

## 后续接口

下行应配 PDSCH 离线接收端，上行应配 PUSCH 离线发送端。两个方向的导频及控制信息不同，跨方向测试需要先定义转换规则。由 1、9 号确认顶层 OFDM 调用边界。待公共依赖合入后，按同一输入对照 4 号 DMRS 坐标、7 号 CRC、6 号 LDPC 和 2、5、8 号接口，原向量与新版本按版本分别记录。当前测试不依赖个人交付目录。
