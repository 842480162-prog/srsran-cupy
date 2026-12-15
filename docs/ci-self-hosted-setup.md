# 普通 GPU 回归准备清单

当前只提供 [工作流](../.github/workflows/ci-gpu-selfhosted.yml)，未部署 Runner。Orin 由 1 号在受控项目目录中手工复测，不接入自动调度。

1. 在独立、可丢弃的 Linux 环境验证 GPU、Python 3.10、NumPy、pytest 和匹配的 CuPy。预置所需依赖，把项目以外的敏感文件及凭据排除在作业环境外。实际镜像和驱动版本由维护者备案。
2. 仅使用 `self-hosted, linux, gpu` 标签。维护者核查 main 保护、工作流修改权限、只读令牌、环境隔离与每次作业后的清理。禁止从 PR 或未审核分支调度自托管任务。
3. 先执行 [框架说明](../tools/README.md) 中的双端命令。通过后由维护者决定是否把仓库变量 `SRSRAN_GPU_ENABLED` 设为 `true`。缺省为关闭。关闭时不把跳过的作业登记为通过。
4. 启用后 main 更新运行双端正确性。可在 main 手动选择 `run_threeway`，此时须预置 g++ 和只读 `SRSRAN_UPSTREAM_ROOT`。工作流不自动发布私有设备日志。失败记录与复测以提交为单位管理。
