# RFC 0002: 分层 GitHub CI 与实验室硬件实机验证方案

- 状态：**草案**（待 1 号模块负责人评审定稿）
- 起草人：Triwalt（3 号）
- 受影响模块：全部（1–9 号）及仓库运维
- 评审人：1 号模块负责人及各模块负责人；合并人：1 号模块负责人
- 创建日期：2026-12-15

## 1. 动机

目前项目由 9 位成员并行开发不同物理层模块，并由 1 号负责统一接入与 Jetson Orin NX 实机验证。如果全靠人工拉代码、手动跑脚本、群里传压缩包，随着模块增多会出现三个痛点：

1. **人工审核负担重**：1 号每次都要手动切环境、核对提交哈希、跑向量、对误差、做回归，很容易成为瓶颈。
2. **接口回归发现晚**：某模块修改公共约定或依赖后，如果没有自动门禁，可能到联调阶段才暴露破坏。
3. **开源协作与成果沉淀困难**：公开仓库缺少可公开审计的测试记录与自动化状态徽章，外部或组内同学难以快速判断哪个版本可复跑、哪些模块已通过验收。

因此，建议采用**三层分层 CI 架构**：把“高频、无硬件依赖的逻辑正确性检查”交给 GitHub 免费云端 Runner 自动完成，把“GPU 数值、性能基线和原生 C++ 对照”交给实验室按需触发的 Self-Hosted Runner，大幅减少 1 号的人工操作，同时守住公开仓库和共用硬件的安全边界。

## 2. 规定

### 2.1 三层 CI 分工

| 层级 | 运行位置 | 触发时机 | 验证内容 | 是否阻断 PR 合并 |
|---|---|---|---|---|
| **Layer 1：CPU 逻辑门禁** | GitHub 官方托管 Runner（`ubuntu-latest`，免费） | 每次 PR、每次 push 到 `main` | NumPy 后端跑全部模块官方向量、独立数学参考单测、Python 3.8 / 3.10 语法兼容与基础打包检查 | **是（必须全绿）** |
| **Layer 2：GPU / Orin 实机验证** | 实验室 Self-Hosted Runner（Jetson Orin NX 或实验室 NVIDIA GPU 机器） | 合并到 `main` 后、手动触发（`workflow_dispatch`），或由维护者添加 `run-gpu-ci` 标签 | CuPy 后端 50/50 及各模块向量、GPU 专属单测、新旧版同步 A/B 基准，以及可选的 srsRAN C++ 三方对照；上传结果 Artifact 并生成 Job Summary | **否（或作为发版/里程碑签收条件）** |
| **Layer 3：RF 硬件 / 实网接收（远期可选）** | 实验室 RF-AI 硬件节点 | 仅手动触发或夜间定时 | 有线+衰减器/屏蔽箱内的 PDSCH/PUSCH 端到端收发回环，或只收不发的实网 SSB/MIB 解调；以 BLER/CRC 通过率等统计指标告警 | **否（仅告警与报告）** |

### 2.2 接入网络与部署要求（无需开放公网 SSH）

- GitHub Actions Self-Hosted Runner 采用**机器主动向 `github.com` 发起 HTTPS（443）长轮询**的工作方式。
- 实验室机器**不需要**公网 IP、**不需要**端口映射、**不需要**对外部开放 SSH；只要本机能访问 `https://github.com` 与 `https://api.github.com` 即可接入。
- 详细部署步骤见 [`docs/ci-self-hosted-setup.md`](../docs/ci-self-hosted-setup.md)。

### 2.3 安全与共用设备隔离规则（强制）

本仓库为 **Public 公开仓库**，接入实验室 Self-Hosted Runner 时**必须**遵守以下安全边界：

1. **禁止自动执行来自外部 Fork PR 的代码**：
   - Layer 2 工作流（`.github/workflows/ci-gpu-selfhosted.yml`）**不得**使用 `pull_request_target` 无条件检出外部代码；
   - 仅允许在 `push` 到受保护的 `main` 分支、手动 `workflow_dispatch`，或经仓库维护者人工审阅代码后在仓库设置允许的条件下触发。
2. **低权限隔离运行**：
   - Runner 服务必须运行在独立低权限用户下，禁止赋予免密 `sudo` 权限；
   - CI 作业不得修改系统级 CUDA 驱动、不得调用 `nvpmodel` / `jetson_clocks` 更改系统功耗模式或锁频，只读取当前状态快照。
3. **资源互斥与超时保护**：
   - Layer 2 工作流必须声明全局 `concurrency` 互斥组（同一时间只跑 1 个 GPU 任务）与 `timeout-minutes`（默认 20 分钟），避免多个任务争抢 Orin 8 GB 共享内存或影响同组其他实验。
4. **隐私与路径脱敏**：
   - 上传至 GitHub Actions Artifacts 的日志与报告不得包含私人密钥、内网凭证、非公开往届资料，也不应泄露个人敏感信息。
5. **射频合规（针对未来 Layer 3）**：
   - 严禁未经许可对外空口发射蜂窝频段信号；任何发射回环测试必须在射频线+衰减器或屏蔽箱中完成；只收不发（如接收附近现网基站 SSB）不受发射限制。

### 2.4 模块接入 CI 的标准约定

为实现“新模块提 PR 即可自动纳入 CI 审核”，每个模块（1–9 号）合入主分支时必须满足：

- **统一后端切换**：通过 `SRSRAN_CUPY_BACKEND=numpy` 可在无 GPU 环境下完整执行向量与单测，不直接硬编码 `import cupy`。
- **标准测试入口**：提供 `tests/<module>/test_*_vectors.py` 与独立验证单测 `tests/<module>/test_*.py`，退出码 `0` 表示通过。
- **不依赖绝对路径**：测试脚本一律相对仓库根目录定位 `src/` 与 `tests/vectors/`。
- **无第三方重依赖**：Layer 1 Runner 仅预装 `numpy==1.24.4` 与 `pyyaml==6.0.2`，新增依赖必须通过 RFC 评审。

### 2.5 与实验室现有三方框架的衔接

实验室目前已有基于 `tools/run_tests.py` 的三方对照框架（同时跑 NumPy / CuPy / 原生 srsRAN C++）。Layer 2 工作流支持通过可选输入参数（例如 `lab_root` 环境变量或 Runner 本地约定路径）按需调用 `bench/threeway.sh`，且不修改、不污染原实验目录；若机器上未部署原生 C++ 环境，则自动降级为仅执行仓库自带的 `bench/verify.py`。

## 3. 对照 srsRAN

- 上游 srsRAN Project 使用 GitHub Actions / GitLab CI 结合静态检查、单元测试（CTest）与硬件测试台分级验证。
- 本项目面向 9 人教学与科研协作，裁剪为轻量的 2+1 层设计：Layer 1 零成本立即可用，Layer 2 复用现有 `bench/verify.py` 和实验室单台 GPU/Orin 节点，实施成本极低。

## 4. 验收

1. **Layer 1 落地**：`.github/workflows/ci-cpu.yml` 在 GitHub Actions 上成功跑通 Python 3.8 与 3.10 矩阵，自动执行 3 号模块 50/50 官方向量、独立 DFT 参考单测及 `bench/verify.py --cpu-only` 打包校验。
2. **Layer 2 就绪**：`.github/workflows/ci-gpu-selfhosted.yml` 与 [`docs/ci-self-hosted-setup.md`](../docs/ci-self-hosted-setup.md) 合并入库；待 1 号确认选定实验机器并注册 Runner 后，手动触发一次完整运行并产出带摘要表的 Artifact。
3. **模板闭环**：PR 模板与 Issue 模板上线，后续 2、4、5、6、7、8、9 号模块提 PR 时自动经过 Layer 1 门禁检查。

## 5. 备选方案

- **全部测试留在个人电脑手动跑**：1 号审核负担大，且无法形成公开仓库的持续验证记录，不采用。
- **把实验室机器 SSH 暴露给 GitHub 云端 Runner**：引入公网暴露、密钥保管和防火墙穿透问题，安全性与稳定性都不如官方 Self-Hosted Runner，不采用。
- **所有 PR 自动在实验室 Self-Hosted Runner 上跑**：在 Public 仓库下存在严重安全风险（任意外部 fork PR 可执行恶意代码），不采用。

## 6. 未决问题（请 1 号模块负责人确认）

1. **Runner 承载机器选择**：优先挂在 Jetson Orin NX 实机上（按需启动或常驻），还是先挂在实验室一台空闲的桌面 NVIDIA GPU 主机上做日构建、Orin 仅在里程碑前手动触发？
2. **Runner 标签命名**：当前工作流默认使用 `[self-hosted, linux, gpu]`（或可按需改为 `jetson-orin`），是否需要区分桌面 GPU 与 Orin 两个标签？
3. **三方 C++ 对照接入方式**：实验室 C++ 测试框架是否保持放在机器本地固定只读目录（通过 Runner 环境变量 `SRSRAN_LAB_ROOT` 指向），不提交进本公开仓库？建议保持在本地，避免公开非本仓脚本。
4. **分支保护规则**：是否启用 `main` 分支保护，要求至少 1 位维护者 Approve 且 Layer 1 (`CPU CI`) 全部通过后才允许合并？
