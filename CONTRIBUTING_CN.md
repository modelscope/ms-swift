# 贡献者指引

*欢迎帮SWIFT提供Feature PR、Bug反馈、文档补充或其他类型的贡献！*

## 目录

- [行为准则](#-行为准则)
- [贡献流程](#-贡献流程)
  - [首次贡献者](#首次贡献者)
  - [AI 辅助贡献](#ai-辅助贡献)
- [资源支持](#-资源支持)

## 📖 行为准则

请遵守我们的[行为准则](./CODE_OF_CONDUCT.md).

## 🔁 贡献流程

### 我们需要什么
- 新技术和新模型：SWIFT需要支持更多的开源模型和数据集，或我们没有关注到的新技术，如果您对此有兴趣，可以提交PR给我们。
- 技术布道：如果您对技术布道有兴趣，欢迎在任何网站上帮我们撰写教程文档或视频等，并将链接发给我们。
- 社区供稿：您可以撰写和SWIFT有关的技术文章，并供稿给我们，我们审核通过后会在魔搭官方账号（知乎、公众号等）上进行发布，并属上您的名字。

### 激励

- 我们会以魔搭社区的身份给贡献者颁发电子证书，以鼓励您的无私贡献。
- 我们会赠送相关魔搭社区相关周边小礼品。
- 我们会赠送开发期间的免费A10算力，具体可以查看[资源支持](#-资源支持)章节。

### 提交PR（Pull Requests）

任何feature开发都在github上以先Fork后PR的形式进行。

1. Fork：进入[ms-swift](https://github.com/modelscope/ms-swift)页面后，点击**Fork按钮**执行。完成后会在您的个人组织下克隆出一个SWIFT代码库

2. Clone：将第一步产生的代码库clone到本地并**拉新分支**进行开发，开发中请及时点击**Sync Fork按钮**同步`main`分支，防止代码过期并冲突

3. 提交PR：开发、测试完成后将代码推送到远程分支。在github上点击**Pull Requests页面**，新建一个PR，源分支选择您提交的代码分支，目标分支选择`modelscope/ms-swift:main`分支

4. 撰写描述：请填写 [PR 模板](./.github/PULL_REQUEST_TEMPLATE.md)——保留 PR type、issue 关联与 Checklist 结构，并勾选适用项；通过 CLI/API（如 `gh pr create --body`）创建 PR 时模板不会自动带入，请手动粘贴模板内容。关联相关的 issue（如有；例如 bug fix 用 `Fixes #123`，feature/RFC 可用 `Refs #123`），让 Reviewers 知道您的修改内容。未按模板填写的 PR 可能会被直接关闭。

5. Review：我们希望合入的代码简洁高效，因此可能会提出一些问题并讨论。请注意，任何review中提出的问题是针对代码本身，而非您个人。在所有问题讨论通过后，您的代码会被通过

### 首次贡献者

如果您是第一次向 SWIFT 提交贡献，请遵循以下流程：

1. 先提交 issue（请使用我们提供的 issue 模板），描述您发现的问题或希望开发的功能
2. 提交 PR，并在 PR 描述中关联该 issue（例如 `Fixes #123`）

这样可以避免重复工作，也能确保您的贡献可以被合入。首次贡献者提交的、未关联 issue 的 PR 可能会被直接关闭。

### AI 辅助贡献

我们欢迎使用 AI 工具辅助贡献——它们可以帮助您写出更好的代码、更早发现问题、更快熟悉代码库。无论代码如何产生，我们对所有 PR 的质量标准是一致的。

- **您需要对每一行代码负责**：请亲自 review 并理解所有改动，端到端验证行为，并在提交前运行相关测试。您应当能够向 Reviewer 解释改动如何工作、为什么是正确的，维护者可能会就细节提问。
- **拒绝纯 Agent PR**：请不要把 Agent 生成、自己没有理解也无法担保的改动直接转发给我们。Review 这类改动对维护者成本很高，此类 PR 会被拒绝。
- **避免一次性的「busywork」PR**：单个 typo 修复、孤立的格式调整、没有真实使用路径的「理论 bug」，在当前 review 负载下很难被受理。机械性的清理请打包成系统性的改动，或先开 issue 讨论。

### 开发环境

请基于仓库源码而不是发布包进行开发：在仓库根目录执行 `pip install -e .`，再安装测试依赖 `pip install -r requirements/tests.txt`。依赖版本统一声明在 `pyproject.toml`；如需基于本地 twinkle 源码开发，再执行 `pip install -e <twinkle根目录> -e <twinkle根目录>/twinkle_cs/client -e <twinkle根目录>/twinkle_cs/server`。

v4 是默认的 CLI（设置 `USE_SWIFT_V5=1` 可切换到 v5）：v5 代码位于 `swift/dev`，训练与推理委托给 twinkle-kit，测试位于 `tests/v5`；其余 `swift/` 与 `tests/` 目录属于 v4。向 v5 迁移功能时，请保持 v5 与 v4 的 CLI 参数一致。

### 代码规范和开发方式

SWIFT有约定俗成的变量命名方式和开发方式。在开发中请尽量遵循这些方式。

1. 变量命名以下划线分割，类名以所有单词首字母大写方式命名
2. 所有的python缩进都是四个空格取代一个tab
3. 选用知名的开源库，避免使用闭源库或不稳定的开源库，避免重复造轮子
4. News 中的示例链接必须指向实际验证过的一侧，并注明 v4 或 v5；另一侧若仅供参考，必须明确说明。

SWIFT在PR提交后会进行两类测试：

- Code Lint测试对代码进行静态规范走查的测试，使用 [ruff](https://docs.astral.sh/ruff/)。为保证该测试通过，请保证本地预先进行了Code lint。方法是：

  ```shell
  pip install pre-commit ruff==0.13.0  # ruff 钉到 CI / pre-commit 使用的版本
  # 在swift文件夹内
  pre-commit run --all-files
  # 对pre-commit报的错误进行修改，直到所有的检查都是成功状态

  # 也可以直接使用ruff：
  ruff check .              # 检查lint问题（只读，不修改文件）
  ruff check --fix .        # 检查并自动修复lint问题
  ruff format --check .     # 检查代码格式（只读，不修改文件）
  ruff format .             # 格式化代码
  ```

- CI Tests 冒烟测试和单元测试，请查看下一章节

### Running CI Tests

在提交PR前，请保证您的开发代码已经受到了测试用例的保护。例如，对新功能的冒烟测试，或者各种边缘case的单元测试等。在代码review时Reviewers也会关注这一点。CI 会在 PR 上运行 `pytest -m "not slow"`（默认收集 `tests/v5`），定时任务额外运行标记为 `slow` 的用例；测试用例通过后代码才可以合并。

## ✅ 资源支持

魔搭为开发者提供了免费的A10 GPU算力支持，具体参考[魔搭 Notebook](https://modelscope.cn/my/mynotebook)。

ms-swift训练微信群：

<p align="left">
<img src="asset/wechat.png" width="250" style="display: inline-block;">
</p>
