# 1CatRT 分支维护手册

[早期 main 快照记录](evidence/tarnik-1.md) · [探测接口](../design/telemetry-endpoints.md) · [请求级 KV 隔离](cache-salt.md) · [全项目只读审计（2026-12-30）](evidence/audit-2026-12-30.md)

## 发布规则

- 引擎名固定为 `1CatRT`。CLI 和评测展示名由引擎名与完整版本号组成，例如 `1CatRT 2.1.0+tarnik.1`。保留加号后的构建元数据。
- 开发阶段可在 `dev` 集成上游 `main` 和单独复评的 PR。开发快照和测试构建不占用发布序号。
- 开发稳定后，以 **上游稳定 Release** 为基线，只叠加复评后仍需要的台账补丁。逐项核对相对稳定标签的差异并去重。获准发布时在 [tarnik-ai/1CatRT](https://github.com/tarnik-ai/1CatRT) 标记为 **Pre-release**。
- 同一上游稳定版每次发布递增末尾序号，如 `2.1.0+tarnik.2`。换用新的稳定版时从 1 计数，如 `2.2.0+tarnik.1`。
- 早期开发快照 `52387981e0` 比 `v2.1.0` 多 122 个上游提交。它不能直接发布为基于该标签的第一版。若稳定标签尚未包含旧上游基线，从干净标签单独建立候选，按台账移植必要补丁，保留旧 dev 和生产历史。切勿只改版本号或 upstream.lock 来替换基线。

适用于 `tarnik-ai/1CatRT` 的双 V100 分支。先读 [贡献与构建规则](../../AGENTS.md)、[台账](../../PATCHES.md)、[部署手册](../../deploy/dual-v100-glimmer/README.md)。以下检查命令只读，`render` 只向标准输出写 Markdown。需要完整 Git 历史、Bash 5、jq、GNU coreutils。实时查询 PR 另需已登录的 gh。

## 日常核对

```bash
git status -sb
git worktree list
ctl=tools/fork/forkctl.sh
"$ctl" status
"$ctl" check
"$ctl" deployed
"$ctl" remote
```

| 引用或文件 | 职责 |
|---|---|
| `origin/main`、`main` | 上游 1CatAI/1CatRT 及其本地纯镜像。仅快进。以本次已核实的完整 SHA 为准。 |
| `fork` | `tarnik-ai/1CatRT`。核对抓取及唯一推送地址。上游 PR 按实际作者 `skygunner` 查询。 |
| `dev` | 自有集成分支。应用和台账可先后提交，允许证据或治理提交领先生产。 |
| `integrate/*`、`candidate/*` | 从当轮 dev 分出。记录候选构建 SHA，后续改代码要重新构建验证。 |
| `prod`、`dual-v100-glimmer-pN[.M]` | 同一已部署源码提交及不可移动的注解标签。试用 RC、运行状态、验收结果分别记录。 |
| [upstream.lock](upstream.lock) | dev 已完整集成的上游 SHA。不能用最近 fetch、release 或贡献分支的 SHA 代替。 |
| [production.json](production.json) | 实际构建、该次上游基线、标签、配置名、两份文件摘要。另见 [P13.4 验收证据](evidence/p13.4.md)和 [Trident 登记清单](evidence/p13.4.json)。启动状态须另查 PID、端口与 GPU。 |

`status` 核对本地生产引用和父链，`deployed` 再比对生产路径的文件摘要，`remote` 严格比对三个 GitHub 引用，尚未推送时会报告差异。新克隆需先核实远端 prod、取回对应标签并建立本地跟踪分支。禁止用候选重置未知生产状态。

## 固定目标和复评

1. 只评估时保留现有分支、工作树、模型与服务状态。开发集成固定目标提交，预发布核对稳定 Release 的标签、查询时间和完整提交。
2. 核实 `origin` 指向上游。以下示例用于预发布，禁止覆盖本地同名标签。
3. 对整版执行路径复评、贡献复核和无工作树的预演。保存原始输出到私有目录。合并预演返回 1 代表冲突，其他错误另查。不要把预演树用于部署。

```bash
set -euo pipefail
TAG=$(gh release view -R 1CatAI/1CatRT --json tagName,isDraft,isPrerelease \
  --jq 'select(.isDraft == false and .isPrerelease == false) | .tagName')
[[ $TAG =~ ^v[0-9]+\.[0-9]+\.[0-9]+$ ]]
git fetch --no-tags origin "refs/tags/$TAG:refs/tags/$TAG"
TARGET=$(git rev-parse --verify "refs/tags/$TAG^{commit}")
OLD_DEV=$(git rev-parse refs/heads/dev)
BASE=$(cat docs/fork/upstream.lock)
git merge-base --is-ancestor "$BASE" "$TARGET" || {
  echo '稳定标签未包含旧上游基线，请按发布规则单独评估候选。' >&2
  exit 1
}
git log --oneline "$BASE..$TARGET"
tools/fork/forkctl.sh review "$TARGET" "$OLD_DEV"
tools/fork/contributions.sh "$TARGET"
git merge-tree --write-tree --name-only --no-messages "$OLD_DEV" "$TARGET"
```

[首次预演记录](evidence/p13.2-upstream.md) 展示 P13.2 的风险点。脚本只定位路径重叠与 PR 合并祖先。还要查同义改写、迁移文件、关闭原因、默认参数、负例和相关 issue。未知、未映射、相同 patch-id、合并或零冲突都不能证明行为等价。

## 全量合并和台账

- 在干净、空闲、已确认的 dev 基线上，按授权创建集成分支并 `git merge --no-ff --no-commit "$TARGET"`。纳入目标的全部历史。只对自有增量取舍。单个 PR 的本地移植可以只取相关修订，记录来源，不更新整版基线。
- 逐处检查冲突及静默自动合并。优先统一上游方案，保留本地剩余行为。同文件多职责要分开复核。检查三方差异、`git ls-files -u`、`git diff --cached --check`、最终相对 TARGET 的完整差异。不要整文件套用 ours/theirs。开发期间 dev 前进要整合后重验。
- 更新 [patches.tsv](patches.tsv)。每行一个行为，固定 7 列，TAB 分隔，字段不要含竖线或换行。保留稳定 ID、历史来源、PR 及回归项。提交用逗号分隔的唯一 SHA 前缀（至少 10 位），每个来源登记一次，多职责可在说明交叉引用。PR 列允许自有和关联 PR，无则填 `-`。
- 状态用 `active`、`local`、`shrunk`、`paused`、`absorbed`、`removed` 或 `history`。记录保留、缩小、暂停、替代或移除的依据和剩余缺口。完全吸收需在纯目标与去重候选上验证，保留旧 ID。上游替代未验证时保留待复评状态。
- 先提交实现，再登记其 SHA 和整合提交。完整合并才将 TARGET 写入 upstream.lock。用 `tools/fork/forkctl.sh render > PATCHES.md` 重建摘要，提交台账。检查器比对当前台账与指定提交历史，排除仅改治理路径的记录提交。它不比较未提交源码，须另查工作树干净及二进制来源。
- 在候选工作树执行以下检查。若漏掉目标或旧 dev 的任一提交，禁止晋级。验证还须覆盖冲突解决后的源码和实测行为。

```bash
BUILD=$(git rev-parse HEAD)
tools/fork/forkctl.sh check "$BUILD"
tools/fork/forkctl.sh verify "$TARGET" "$BUILD" "$OLD_DEV"
shellcheck tools/fork/*.sh
bash tools/fork/test-forkctl.sh
```

## 双卡验收与部署

对上次生产、纯上游、集成候选三组隔离构建。分开 CMake、Cargo、模型缓存、日志、端口与 PID。固定 GPU UUID、功率、驱动、模型及助手、上下文、分块、并发、KV、图、种子和提示顺序。同一对卡串行测试。受占用时先做 CPU 检查，不能为对照擅停生产。

1. 按各自版本 AGENTS.md 构建、测试、检查 ABI、Clippy、原生 CTest、PTX 和 ELF。核实实际加载库与 CLI 来自同一源码。记录运行数与跳过数，零匹配不算通过。上游自身失败保留干净复现，临时补丁仅在单独对照组使用。
2. 按台账做正负例。重点覆盖 D128 边界、SWA 编辑、页边界、推测回退、思考预算、流式与非流式及认证。分别报告算子、离线引擎和实际服务。冷输入、缓存命中、TTFT、有效 Prefill、Decode、端到端时间与显存余量分列。Track A 固定 K，Track B 动态 K。单卡收益不能外推 TP2。
3. 切换前核实部署授权、原实例状态、配置校验、备份与恢复路径。保留旧 CLI、库和必要启动脚本，在原文件系统暂存并校验成对替换。私有配置不入 Git。明确要求停机时只安装并验证文件、端口和设备释放，不调用启动或恢复命令。离线验收记为 `offline`，不可填在线通过。
4. 在线任务按授权验证目标进程、加载的库、上下文、鉴权、健康和实际 Chat/Responses。正式在线晋级建议每分钟检查一次，共 11 次跨 10 分钟，记录重启、OOM、Xid、显存和请求异常。不能以一次 ready 代替稳定性。异常保留现场，按已授权回退方案成对恢复，未获授权不擅自切换。
5. 验收后让 dev 包含候选，prod 仅快进至实际 BUILD，创建未占用注解标签。更新 production.json 和脱敏 evidence，重新生成 PATCHES.md 并将治理提交保留在 dev。若 BUILD、产物或配置身份不明，暂停晋级。不要移动旧标签。原始日志、目录、凭据、客户输入、模型和二进制均不发布。
6. 仅在同步获授权时推送指定引用。先检查完整待推历史和文件、远端地址、快进关系与 tag 是否已存在。正常整次晋级将 dev、prod 和本次标签显式原子推送到 fork，禁用自动跟随标签。只更新治理时仅推 dev。核对远端 SHA 和注解标签对象及目标。推送不明先回读，失败记录为同步待完成，不强推，不回滚已部署实例。

## 直接向上游贡献

主动查重，核对当前上游贡献政策及人审要求。直接 PR 从干净上游目标分支发起，用最小补丁和针对性测试。向 fork 的独立贡献分支推送，PR 指向 1CatAI/1CatRT。禁止连带 dev、私有配置、台账、部署记录或无关修复。提交签署并披露协助，不代替用户声明已完成人审。

用户明确要求跟进某个 PR 时，读最新意见和 CI，核实作者、head 仓库与分支，修正并测试、普通快进推回原分支，更新描述、逐点回复并回读检查。保留旧测量的提交范围，列出未验证路径。失败先与同一 base 对照。合并后按贡献编号与真实行为复评，不自动关闭、重复提单或清理分支。
