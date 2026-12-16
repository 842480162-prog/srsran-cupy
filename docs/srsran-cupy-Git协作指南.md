# srsran-cupy Git 协作指南

**从首次克隆到提交 PR · 课程项目成员版**

本指南以 **4 号合入后补充序列回归测试** 演示一次维护。首次由 1 号在独立分支集中迁移，3、4、7 号先核对移交，再从包含迁移结果的主线维护。6 号 LDPC 由原作者通过独立 PR 接入并维护。其余成员按[标准范例](srsran-cupy标准模块接入范例-4号序列与DMRS.md)自行接入。以下远端步骤供任务负责人获准发布后使用。

| 你现在要做什么 | 从哪里开始 |
|---|---|
| 第一次参与项目 | 第 1 节选路线，第 2 节克隆 |
| 已有仓库，开始一项新任务 | 第 3 节创建新分支 |
| 代码已改好 | 第 4–6 节自测、提交、推送并创建 PR |
| 收到审核意见，或 PR 已合并 | 第 7 节 |
| 出错或不确定当前在哪个分支 | 第 8 节 |

**使用终端。** Windows 推荐 Git Bash，Linux、WSL 或 macOS 使用 Bash。命令从上到下逐段执行，出现错误先停在当前步骤。示例使用 HTTPS。打开[项目首页](https://github.com/Triwalt/srsran-cupy)登录 GitHub，先用 `git --version` 确认已[安装 Git](https://git-scm.com/downloads)。

## 1. 找到任务，选择一条路线

在[项目看板 #12](https://github.com/Triwalt/srsran-cupy/issues/12)找到自己的模块 Issue。记录本次准备完成的功能、相关目录和需要其他成员确认的接口。组号和 Issue 编号不同。

| 需要替换的内容 | 本文示例 | 其他成员如何填写 |
|---|---|---|
| 关联 Issue | [#6](https://github.com/Triwalt/srsran-cupy/issues/6) | 使用看板中的实际编号 |
| 任务分支 | `test/group4-sequences` | 同一分支只做一项任务，例如 `feat/group7-crc` |
| 模块目录 | `sequences` | 按[交付规范第 1 节](./srsran-cupy项目结构与交付规范-v0.7.md)查源码与测试目录，二者可能不同 |

| 路线 | 适合谁 | `origin` 指向 | 从哪里获取最新主线 |
|---|---|---|---|
| **A 直接协作** | 已接受邀请，能向公共仓库推送任务分支 | 公共仓库 | `origin/main` |
| **B 个人 Fork** | 没有写权限，或暂不确定权限 | 自己的副本 | `upstream/main` |

后面遇到 A、B 时只执行自己路线的命令。**两条路线最终都向 `Triwalt/srsran-cupy` 的 `main` 提 PR。**

## 2. 首次克隆，只做一次

在打算存放项目的父目录打开终端。下面会创建新目录 `srsran-cupy-dev`。已有原始交付包的同学请保留原件，在旁边创建开发副本。若已有可用的 Git 副本，直接进入该目录运行 `git remote -v`，按第 1 节表格核对后跳到第 3 节。

### 路线 A · 克隆公共仓库

```bash
git clone https://github.com/Triwalt/srsran-cupy.git srsran-cupy-dev
cd srsran-cupy-dev
```

### 路线 B · 创建 Fork，再克隆个人仓库

1. 在[公共仓库](https://github.com/Triwalt/srsran-cupy)右上方点 **Fork**，选择自己的账号，保留仓库名 `srsran-cupy`，点 **Create fork**。已有 Fork 可直接使用。
2. 将命令中的 `YOUR_USERNAME` 替换成自己的 GitHub 用户名。也可从个人仓库的 **Code → HTTPS** 复制地址。

```bash
git clone https://github.com/YOUR_USERNAME/srsran-cupy.git srsran-cupy-dev
cd srsran-cupy-dev
git remote add upstream https://github.com/Triwalt/srsran-cupy.git
```

### 两条路线都要检查

```bash
git remote -v
git status
git config --get user.name
git config --get user.email
```

远端地址应与第 1 节一致。后两条命令若没有输出，或不希望现有邮箱出现在公开提交里，先在 [GitHub 邮箱设置](https://github.com/settings/emails)查看可用的提交邮箱，再替换下方两个示例值。设置只影响当前仓库。

```bash
git config --local user.name "YOUR_USERNAME"
git config --local user.email "YOUR_GITHUB_NOREPLY_EMAIL"
```

## 3. 每项任务从最新主线创建短期分支

先执行 `git status`。看到 `working tree clean` 再继续。若有未提交的文件，先确认归属，见第 8 节。下面直接基于刚获取的公共主线创建分支，即使个人 Fork 的 `main` 尚未同步也可以使用。

**路线 A**

```bash
git fetch origin
git switch --no-track -c test/group4-sequences origin/main
```

**路线 B**

```bash
git fetch upstream
git switch --no-track -c test/group4-sequences upstream/main
```

执行 `git branch --show-current`，应当看到 `test/group4-sequences`。若显示 `main`，先停下来检查上一步。以后继续同一任务时只需 `git switch test/group4-sequences`。

## 4. 修改模块并自测

在编辑器中打开 `srsran-cupy-dev`。以 4 号为例，按下表放置文件并更新导入路径。只复制需要的文件，保留来源和许可说明。

| 内容 | 开发副本内的目标路径 |
|---|---|
| 算法实现、公共函数 | `src/srsran_cupy/sequences/` |
| pytest 用例及向量读取工具 | `tests/sequences/` |
| 向量及清单（仅在数据变更时一起审核） | `tests/vectors/sequences/` 和 `tests/vectors/sequences.json` |
| 接口、环境及自测说明 | `docs/modules/sequences.md` |
| 性能用例（如有） | `bench/sequences/` |

不要复制原项目的 `.git/`、虚拟环境、缓存、个人配置、原始日志和完整交付压缩包。检查测试确实导入了当前副本，避免从旧工程加载代码。

按 [README](../README.md) 在 Python 3.10 中安装依赖。在根目录分别验证公共入口和注册后的覆盖。新增测试须同步与 1 号复核 `tools/coverage/` 选中清单。

```bash
SRSRAN_CUPY_BACKEND=numpy python -m pytest --collect-only -q -m "not gpu" tests/sequences/
SRSRAN_CUPY_BACKEND=numpy python -m pytest -q -ra -m "not gpu" tests/sequences/
python -B tools/run_tests.py --modules group4 --backend numpy --no-bench
```

具备可用 GPU 和 CuPy 环境时，再执行以下命令。

```bash
SRSRAN_CUPY_BACKEND=cupy python -m pytest -q -ra -m "not cpu" tests/sequences/
python -B tools/run_tests.py --modules group4 --backend both --no-bench
```

CPU 命令中的 --collect-only 只列出测试。记录实际通过、失败、跳过的数量与原因，单列内部向量组数。没有 GPU 时注明待复测。若模块还没完成 pytest 迁移，先记录原有自测命令和结果，在 PR 中说明差异。

## 5. 检查文件、提交到本地、推送分支

`git add` 选出这次要提交的文件，`git commit` 生成本地记录，`git push` 将记录送到 GitHub。**推送后还要完成第 6 节，才算发起 PR。**

先看文件清单。新文件不会出现在普通 `git diff` 中，要结合 `git status` 检查。

```bash
git branch --show-current
git status --short
git diff
```

按需选择实际存在的路径。例子假设 4 号已准备好四项内容。若是其他模块或文件尚未创建，先替换或删去对应路径。

```bash
git add -- src/srsran_cupy/sequences/ tests/sequences/
git add -- docs/modules/sequences.md
git add -- tools/coverage/sequences-*.json
git diff --cached --stat
git diff --cached --check
git diff --cached
```

逐项确认暂存内容，特别留意二进制文件、个人路径和凭据。若误选文件，按第 8 节取消暂存。查看长输出时可按 `q` 退出。确认分支和内容无误后提交。

```bash
git commit -m "test(group4): 补充序列公共入口回归"
git log -1 --oneline
git push -u origin test/group4-sequences
```

首次推送按客户端提示登录 GitHub。可使用 [Git Credential Manager 或 GitHub CLI](https://docs.github.com/en/get-started/git-basics/caching-your-github-credentials-in-git)。不要把密码、令牌写入仓库地址、文件或截图。

## 6. 在 GitHub 提交 PR

1. 在 GitHub 打开刚收到推送的仓库，点 **Compare & pull request**。如果没有提示，打开[公共仓库比较页](https://github.com/Triwalt/srsran-cupy/compare)。使用 Fork 时点 **compare across forks**。
2. 核对合并方向。左边是要合入的公共主线，右边是自己刚推送的任务分支。

| 页面字段 | 路线 A | 路线 B |
|---|---|---|
| Base repository / base | `Triwalt/srsran-cupy` · `main` | `Triwalt/srsran-cupy` · `main` |
| Head repository / compare | `Triwalt/srsran-cupy` · `test/group4-sequences` | `YOUR_USERNAME/srsran-cupy` · `test/group4-sequences` |

3. 在差异列表中检查改动范围。出现其他模块的大批删除或无关提交时，先检查分支方向和起点。
4. 标题示例为 `[Group 4] 补充序列公共入口回归`。按[仓库 PR 模板](../.github/PULL_REQUEST_TEMPLATE.md)填写，并补充[交付规范第 6 节](./srsran-cupy项目结构与交付规范-v0.7.md)的迁移前后覆盖对照。正文可参考下例，方括号内容需替换。

```markdown
Refs #6

补充 [用例]，复核公共接口、两端期望和原向量覆盖。基线为 [合入 SHA]。
公共入口及接口变化见 docs/modules/sequences.md。

- CPU 自测 [环境、命令、通过数、总数及单位]
- GPU 自测 [实测结果，或注明待 GPU 复测]
- 向量覆盖 [迁移前后 DMRS、低 PAPR 各多少组，差异原因]
- 未完成事项 [失败、跳过、公共环境待复测或需要协商的接口]
```

5. 只勾选实际验证过的项目。Python 3.10 为必测基线，3.8 仅作 OFDM 提示。确认其他维护者批准并满足实际分支保护后再合入。
6. 点 **Create pull request**。还在迁移、需要提前讨论时，可先选 **Create draft pull request**。创建后将 PR 链接记到模块 Issue，查看 **Checks** 和审核意见。仍需联调的模块用 `Refs #6` 保留任务跟踪。

页面说明可参阅 GitHub 的[创建 PR](https://docs.github.com/en/pull-requests/how-tos/create-pull-requests/creating-a-pull-request)与[从 Fork 创建 PR](https://docs.github.com/en/pull-requests/how-tos/create-pull-requests/creating-a-pull-request-from-a-fork)。

## 7. 审核后修改与合并

**收到修改意见。** 在原任务分支修改并重新自测。假设本次只改了说明文档，可执行以下命令。代码修改则替换为实际路径。

```bash
git branch --show-current
git add -- docs/modules/sequences.md
git diff --cached
git commit -m "docs(group4): 补充向量覆盖和复测说明"
git push
```

推送到同一分支会更新原 PR。回到 PR 回复修改情况，无需另开 PR。首次推送时 `-u` 已记录对应远端分支。

**看到 Merged 后。** 记录合入提交和验证结果。确认没有未推送的工作后，可在 PR 页面用 **Delete branch** 删除自己的远端任务分支。保留个人 Fork 和公共 `main`。若未看到删除按钮，可以暂时保留分支。

回到本地运行 `git status`，确认工作区干净后执行 `git switch main`。路线 A 运行 `git pull --ff-only origin main`，路线 B 运行 `git pull --ff-only upstream main` 更新本地主线。下一项任务返回第 3 节，换用新的分支名。若合入后 GPU 检查失败，在原 Issue 记录失败提交并开修复分支。

## 8. 出错时先保住本地修改

| 遇到的情况 | 怎么处理 |
|---|---|
| `not a git repository` | 用 `pwd` 检查目录，进入刚克隆的 `srsran-cupy-dev`。不需要在原始交付目录执行 `git init` |
| 在 `main` 写了代码，还没提交 | 在当前目录执行 `git switch -c test/group4-sequences`，使用尚未占用的新分支名，确认修改仍在，再按第 5 节提交 |
| 分支已存在 | 继续同一任务用 `git switch test/group4-sequences`。新任务另取新名字 |
| `git add` 选错文件 | 用 `git restore --staged -- 文件路径` 取消该文件的暂存，编辑内容仍在。重新检查 `git status` |
| 无权限推送到公共仓库 | 确认已登录正确账号。若还没有写权限，先创建个人 Fork，保留当前分支和提交，用下方命令切换到路线 B |
| 检查失败或提示 `no tests ran` | 查看失败步骤，确认测试路径、后端、依赖及 pytest 收集结果。修复后更新原 PR |
| 推送被拒、存在冲突或不能快进 | 保留当前分支，记录 `git status`、`git branch -vv` 和报错，联系维护者协助。暂不强推、重置或删除文件 |

**已经在路线 A 的本地副本提交，后来发现没有推送权限。** 先执行 `git remote -v`。仅当 `origin` 指向公共仓库且还没有 `upstream` 时，替换用户名和分支名后执行以下命令。已有正确的两个远端时直接推送即可。

```bash
git remote rename origin upstream
git remote add origin https://github.com/YOUR_USERNAME/srsran-cupy.git
git remote -v
git push -u origin test/group4-sequences
```

推送成功后从第 6 节继续，选择路线 B 的仓库和分支。
