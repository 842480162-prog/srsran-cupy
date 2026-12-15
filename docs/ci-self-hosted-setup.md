# 实验室机器接入 GitHub Self-Hosted Runner 指南

本文档面向 **1 号模块负责人**，说明如何将实验室的一台 Linux GPU 主机或 **Jetson Orin NX** 接入本仓库的 Layer 2 GPU CI，实现“按需在实机自动跑测试并归档结果”，无需人工反复拉代码、传压缩包。

配套规范见 [`rfcs/0002-ci-and-hardware-verification.md`](../rfcs/0002-ci-and-hardware-verification.md)，工作流定义见 [`.github/workflows/ci-gpu-selfhosted.yml`](../.github/workflows/ci-gpu-selfhosted.yml)。

---

## 1. 先在临时 GPU 上验证，再切换 Orin

个人电脑不要直接注册到公开仓库。临时使用 Linux x64 + RTX 3060 时，在单独的完整克隆中核对本次要测的提交，先检查测试代码与依赖，再用已有 CuPy 环境运行：

```bash
git log -1 --oneline
git status --short  # 预期为空，保留完整历史以读取 d0fd0c7
"$SRSRAN_CUPY_PYTHON" -I -B bench/verify.py
```

`SRSRAN_CUPY_PYTHON` 指向虚拟环境中 Python 的绝对路径。检查输出 ZIP 内 `status.json` 为 `PASS`，`cupy.json` 的 `meta.device` 是预期 GPU。`CPU_ONLY_PASS` 不能替代 GPU 测试。切换到 Orin 后用相同提交、输入和命令重测，重新记录设备、功耗模式和延迟，桌面数据不能作为 Orin 验收结果。具体判据见 [OFDM 复测说明](ofdm.md)。

以下注册步骤仅面向获准使用的隔离测试机。公开仓库的手动触发和标签不是权限隔离；优先在受控私有仓库或一次性隔离环境运行，只测试已审核的提交。不要让测试账户接触个人目录、内网服务或凭据。

- **不需要开放公网端口或 SSH**：GitHub Runner 进程由实验室机器主动向 `https://github.com` 发起出站 HTTPS 连接，不需要公网 IP，也不必暴露内网任何服务。
- **不自动跑陌生人代码**：`ci-gpu-selfhosted.yml` **只响应** `workflow_dispatch`（仓库维护者手动点按钮），不会因推送 `main` 自动启动，**不会**自动执行外部 fork PR 的代码。
- **单任务互斥、不占满共用资源**：工作流配置了全局 `concurrency`（同一时刻只执行 1 个任务）和 `timeout-minutes: 20`，不会并发打爆 Orin 8 GB 共享内存。
- **不改动现有环境**：工作流直接复用机器上已配好的 `.venv` 与当前功耗模式，不执行 `sudo`、不安装系统包、不改频率或驱动。

---

## 2. 前置条件

1. 机器能访问 `https://github.com` 和 `https://api.github.com`（若通过校园网代理，可在 Runner 启动环境设置 `HTTPS_PROXY`）。
2. 已有可用的 Python + CuPy + NumPy 虚拟环境（例如 Orin 上的 `/home/nvidia/srsRANtest/.venv`）。
3. 必须使用单独的低权限 Linux 用户，独立工作目录不能替代账户隔离，**不要**用 root 运行，也不要给 Runner 账户免密 `sudo`。

---

## 3. 快速接入步骤（约 5–10 分钟）

### 第 1 步：在 GitHub 仓库页面获取一次性注册命令

1. 打开仓库的 **Settings → Actions → Runners → New self-hosted runner**。
2. 选择平台：
   - **Jetson Orin NX**：选 `Linux` + **`ARM64`**；
   - **实验室 x86_64 GPU 主机**：选 `Linux` + **`x64`**。
3. 页面会生成下载、校验、解压和 `./config.sh --url ... --token ...` 四条命令。

### 第 2 步：注册并打上 Runner 标签

在实验室机器上按页面命令下载解压后，运行配置脚本时额外加上自定义标签（方便工作流精准调度）：

- 如果是 **Jetson Orin NX**：
  ```bash
  ./config.sh --url https://github.com/Triwalt/srsran-cupy --token <页面生成的一次性Token> \
    --name lab-orin-nx \
    --labels orin
  ```
- 如果是 **实验室桌面/服务器 x86 GPU**：
  ```bash
  ./config.sh --url https://github.com/Triwalt/srsran-cupy --token <页面生成的一次性Token> \
    --name lab-gpu-x64 \
    --labels gpu
  ```

### 第 3 步：配置环境变量（复用既有虚拟环境，不重装依赖）

在 Runner 目录的 `.env` 文件中写入本机已有的 Python 路径（如不需要原生 C++ 三方对照，第二行可不写）：

```ini
SRSRAN_CUPY_PYTHON=/home/nvidia/srsRANtest/.venv/bin/python
# 可选：指向已有实验室测试框架根目录，仅用于手动勾选 run_threeway 时运行 C++ 三方对照
# SRSRAN_LAB_ROOT=/home/nvidia/srsRANtest
# 如需代理访问 GitHub：
# HTTPS_PROXY=http://127.0.0.1:7890
```

> Runner 进程和任务可以读取这些环境变量。不要写入凭据；公开仓库的日志与产物按公开信息处理。`gpu` 只给桌面测试机，`orin` 只给目标板；不要让同一台机器同时匹配两项。更换设备时先停用旧 Runner，手动选择 `main` 和 `orin`。

### 第 4 步：启动方式（推荐先试跑，再决定是否常驻）

- **试跑阶段（随开随用）**：直接在前台或 `tmux` 里运行 `./run.sh`，跑完测试 `Ctrl+C` 关掉即可，平时零开销。
- **常驻服务（可选）**：确认稳定后可用 systemd 用户服务（或按官方 `./svc.sh install`）后台托管。

---

## 4. 怎么触发与查看结果

1. 打开 GitHub 仓库的 **Actions** 页签 → 左侧选择 **GPU / Orin Verification (Self-Hosted)**。
2. 点击右上角 **Run workflow**，可按需选择：
   - `runner_label`：`gpu`（默认）或 `orin`；
   - `no_graph`：是否跳过可选 CUDA Graph 检查（默认 `false`）；
   - `run_threeway`：是否额外调用本地实验框架跑 C++ / NumPy / CuPy 三方对照（默认 `false`，需本机配置 `SRSRAN_LAB_ROOT`）。
3. 运行结束后，直接在网页上即可查看：
   - **Summary 面板**：自动渲染的通过状态、中位数与 P95 耗时表格；
   - **Artifacts**：自动打包上传的 `gpu-results-<run_id>.zip`（以及可选的 `ofdm-threeway.results.zip`），点击即可下载存档。

---

## 5. 一键停用与卸载

如果实验机器需要临时腾出给其他项目使用：

- 前台运行的直接 `Ctrl+C` 停止即可；
- 如需彻底解绑，在 Runner 目录运行 `./config.sh remove --token <页面删除Token>`，或在 GitHub 网页 **Settings → Actions → Runners** 中直接移除该节点。
