# Gold 官方测试说明

Gold/pseudo-random generator 在 srsRAN `release_25_10` 中**没有外部 `.dat` 金标文件**。官方测试在运行时直接按照两个 31 位 LFSR 递推计算期望结果：

- 源文件：`tests/unittests/phy/upper/sequence_generators/pseudo_random_generator_test.cpp`
- 上游链接：<https://github.com/srsran/srsRAN_Project/blob/release_25_10/tests/unittests/phy/upper/sequence_generators/pseudo_random_generator_test.cpp>
- 标准：3GPP TS 38.211 Section 5.2.1
- `Nc = 1600`
- 官方 offset 集合：`0, 2, 3, 5, 7`
- 官方输出长度集合：`255, 512, 768`

本项目的 `tests/test_gold.py::official_reference_gold` 是与生产代码独立的直译金标：它使用完整数组保存 `x1/x2`，而生产CPU版使用31元素环形缓冲区、GPU版使用CuPy RawKernel。测试逐比特比较三者，因此避免用同一实现自证正确。

覆盖的官方接口语义包括：

- unpacked bit生成；
- offset/advance；
- bit XOR；
- LLR符号翻转；
- `+/- amplitude` 浮点生成；
- 交错实部/虚部的复数生成；
- 多个 `c_init` 的GPU批量生成。
