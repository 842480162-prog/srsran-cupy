# Orin NX 正确性回归

[GPU 工作流](../.github/workflows/ci-gpu-selfhosted.yml)默认关闭。板端预验、节点上线、Actions 实际运行分别记录。正式性能验收在板端由 1 号另行安排，期间暂停自动任务。C++ 三方对照仅在独立验收环境手动执行。

## 节点与信任边界

- 单一专用节点使用 `self-hosted, linux, ARM64, srsran-cupy-orin` 标签。一个 Runner 串行处理，设备端锁与手工验收互斥，每个作业限时 90 分钟。标签只负责选机。
- 参见 [GitHub 关于公开仓库自托管节点的风险说明](https://docs.github.com/en/actions/reference/security/secure-use#hardening-for-self-hosted-runners)。维护者先评审主线保护、工作流权限、主机入口与环境隔离。隔离不满足要求时保持关闭。
- 联网服务和离线执行使用不同的低权限账户。作业开始前，主机核验仓库、工作流、事件、分支和 SHA。仅接受本仓库受保护 `main` 的 push 或手动调度。禁止 PR、其他分支和任意命令。测试进程只见本次只读源码、独立依赖、必要 GPU 设备和独立可写空间，不提供凭据。
- 主机提供受控命令 `SRSRAN_CI_ENTRY`，依次接收运行 ID、尝试次数、完整 SHA 和临时输出目录。主机独立获取并核对受测提交，不执行 Runner 工作目录中的脚本。隔离环境内的 `SRSRAN_CUPY_PYTHON` 指向专用 Python 3.10。主机配置和安装工具由设备维护者管理。

## 预验和启用

在独立的干净 Git 检出中准备空的 `artifacts/`，解释器置于仓库外。复现离线检查可运行

```bash
"${SRSRAN_CUPY_PYTHON:-python}" -B tools/orin_ci.py "$(git rev-parse HEAD)"
```

入口分别运行 NumPy、CuPy 全仓 pytest，再运行 `tools/run_tests.py --backend both --no-bench`。模块计数包含在全仓测试中。缺失设备、跳过、测试失败、模块覆盖不符、记录不完整及缺少摘要均不得报告通过。

1. 先在本机按受审 SHA 预验，核查隔离、失败路径和资源互斥。随后由仓库所有者协助注册，验证标签及权限。
2. 工作流合入后，在确保主线无其他变更的窗口设置仓库变量 `SRSRAN_GPU_ENABLED=true`，手动运行 `main` 并核验 SHA、日志和产物。异常时立即关闭并暂停节点。启用后每次主线更新触发回归，关闭时跳过的作业记为待测。
3. 工作流只接收重新校验的 `summary.md` 和 `summary.json`。前者写入作业摘要，后者作为附件保留 14 天。运行原件与详细异常保留在板端。按运行 ID 和 SHA 查证。移除节点前先关闭调度并归档必要记录。
