# RFC 目录

跨模块对齐的工程决策（公共接口、数据布局、CI 与硬件验证、模块验收口径）统一通过 RFC（Request for Comments）沉淀在本目录，避免口头约定在联调阶段出现偏差。模块内部实现细节无需写成 RFC。

## 协作流程

1. 复制 [`0000-template.md`](0000-template.md) 新建 `NNNN-short-title.md`。
2. 提 PR 并关联对应的 RFC 讨论 Issue，邀请受影响模块的负责人评审。
3. 达成一致并清空「未决问题」后，由 **1 号模块负责人（整体联调）** 合并，状态更新为「已接受」。
4. 已接受的 RFC 原则上不再原地修改；如需重大变更，请提交新 RFC 并标注取代关系。

## RFC 索引

| 编号 | 标题 | 状态 | 受影响范围 | 起草人 |
|---|---|---|---|---|
| [0000](0000-template.md) | RFC 写作模板 | 模板 | 全部 | Triwalt |
| [0001](0001-common-interface.md) | 公共接口约定（维度、dtype、位序、显存预算） | 评审中，首批 3、4、7 号已接入 | 1–9 号全部模块 | Triwalt（代拟） |
| [0002](0002-ci-and-hardware-verification.md) | 分层 GitHub CI 与实验室硬件实机验证方案 | 评审中，Orin 自动回归待启用 | CI / 实机测试 / 全部模块 | Triwalt |
| [0003](0003-lower-phy-ofdm.md) | 底层 OFDM 调制与解调规范（3 号模块样板） | 评审中（实现已通过 50/50 向量，原版 Orin v2 已复测） | 1、3、4、5、8、9 号 | Triwalt（3 号） |
| [0004](0004-channel-processors.md) | 共享信道处理器与离线链路 | 草案 | 1–9 号 | 9 号 |

> 其余模块（2、4、5、6、7、8 号）可参考 [0003](0003-lower-phy-ofdm.md) 和 [0004](0004-channel-processors.md)，从空闲编号（目前为 0005）起补充 RFC，或先在对应模块 Issue 中讨论。
