# 1CatRT · 12 月 30 日 Verify 验收规则与 P13.4 交接

以下为提交前快照，核对时间 2026-12-30 14:26 +10:00。主工作树 `1CatRT` 唯一开发分支 `dev`，HEAD 与远端 `fork/dev` 均为 `eb7ad30bfbd4cbbdd927a4fcbdd1526df22824ad`，已含 15 项审计整改。后续验收规则调整仅在本地，未提交、未推送、未部署。远端 `prod`、P13.4 标签和生产回执仍指向下方 P13.4，程序与库哈希核对通过。8080、18936 无监听。未改 Trident。

## 工作树与证据

- 暂存区为空。本轮 10 个文件包括 `crates/onecat-cli/src/` 下的 `cli_args.rs`、`verify_ci.rs`、`verify_hardware.rs`、`verify_prefix.rs`、两份对应测试、**未跟踪的 `verify_prefix_status.rs`** 及双卡 README、SM70 部署指南和[审计报告](docs/fork/evidence/audit-2026-12-30.md)第 11 节。不要漏带新模块。另有原先的 `AGENTS.md`、`PATCHES.md`、`docs/fork/patches.tsv` 和未跟踪的 `AGENT-HARDENED-AND-FINGERPRINTS.md`，单独保留。四个贡献审查工作树未动。旧备份 `build/audit-cpu.np3XcsEm/prior.tar` 勿覆盖后续工作。
- 本地证据目录 `build/verify-rules.TciWrM5F/`。其中 `rules.patch` 仅含本轮 10 文件，已通过 `git apply --reverse --check`，不自动应用。隔离构建目录已清理，保留日志和 `candidate.sha256`。交接时 `git hash-object --no-filters` 得到下列工作区指纹，测试版本另见报告第 11 节。
  - `verify_hardware.rs` `2c28b932cf70b30ea015098f1e9907ed1c6ceacd`
  - `verify_prefix.rs` `abc3479aaeee235db3f83452b1fd70f31f780810`
  - `verify_prefix_status.rs` `c7c95446b825281b3100224903695b61e4dd5104`

## 审计与验收

- **规则已改，整体验收未通过。** 普通启动仍允许每卡 ≥150 W。Verify 要求 V100 每卡稳定 250 W、不可纠正 ECC 为零。默认至少 3 个活跃样本。本地性能基准保留 1,350 MHz 硬门槛，HTTP 和 Prefix 低频仅告警。保留 D128 门槛、3% 回退容差、命中、答案和完整 token ID 检查。未改引擎检查点、模板或 GPU 设置。
- `workspace.log` 记录 Rust 1,605 通过、0 失败、28 忽略。`bench.json` 固定宽度冒烟 449.2 token/s。`std1/` 与 `hard1/` 的 HTTP 各 4/4，标准单服务 Prefix 通过，反序 Hardened 算术回放 ID 失败。D128 见第 10 节，本轮未重跑。完整 Nightly、带基线的 3% 回退和部署脚本实机启停未验证。
- `pair1/paired.json` 与 `pair1/results.json` 记录 26 个进程串行配对，13 个冷请求均零命中，跳过硬件采样。独占 Glimmer 按两端配置推算分块，无逐请求轨迹。4,096 上限时命中 1,024 属跨分块，差值 0.087401。另测 `cold2/`、`warm2/` 的 1,024 上限，top-5 差为零，同分块保留 `1e-4`。队列空闲时两端各差 67 块，独立短请求后均恢复 48,035/48,035。冷端退出前实测后回放，暖端实时复查。不能据此排除长期泄漏。
- **剩余两项失败** 均为算术题。冷、暖、首次回放、完整回放分别生成 49、44、49、44 个 token，答案均为 `529`，暖与冷、暖与首次回放的 ID 不同。保留 1,008 → 1,120 → 1,136 命中与完整 ID 比对。普通补全曾出现 144 token 冷命中，勿用聊天的 `cache_salt` 代替独立冷端。

## P13.4 历史状态（05:08 +10:00，非本轮在线检查）

- 本地和 fork/prod 及注解标签 `dual-v100-glimmer-p13.4` 的构建均为 `a5a87869d4334bf69de0891bbfeecfa6413d9a47`。当时的 dev 为 `8fdd22e9835772ec25740061d4bd602fb76a0bcd`。`forkctl.sh check`、`deployed` 和 `remote` 均通过。私有回退目录 `build/p13-production/hardened-p13.4/rollback/` 保存 P13.3 程序、库、启动文件、配置和清单。回退前校验 SHA256SUMS 并成对恢复，切换 profile 无法回退二进制。旧 P13.3 标签留在本地。
- 8080 无监听，无 onecat 进程。默认 192K、C1、TP2、INT8 KV、动态 DFlash2。私有配置未变，Hardened 默认关闭。非回环监听必须有密钥，严格模式无论地址均要求密钥。监控须带密钥，合法 CORS 预检可匿名，严格模式鉴权失败返回空 401。生产与隔离验收见 [P13.4 回执](docs/fork/evidence/p13.4.md) 和 [登记清单](docs/fork/evidence/p13.4.json)。Rust 1596 通过、28 忽略；CTest 67 通过、2 项四卡跳过。未做生产在线测试。

## P13.3 历史验收边界

Chat 顶层 `cache_salt` 限定 KV 复用范围，不改变输入。新组首测必须零命中，同组命中还要求可恢复的检查点。双 V100 首版 `c541c1c131` 的 1K 至 256K 长测中，25 组首测全零，重测全命中。最终安装版补路由、PD 与计量修正，验证 JSON、SSE、普通与推测解码、取消及 32K 对照，未重跑完整长测。工作区测试记录 1589 通过、0 失败、28 忽略。多机与长期泄漏未实测。见 [验收](docs/fork/evidence/cache-salt.md)、[485 条记录](docs/fork/evidence/cache-salt.csv)和[安装回执](docs/fork/evidence/p13.3.md)。

## 后续待办

优先验证稳定版本，准备在 tarnik-ai/1CatRT 正式发布。算术题分叉留待后续专项排查，继续保留完整 ID 检查与失败记录。固定输入和程序，逐层比较冷、暖及回放的中间结果，核对实际分块、注意力 `split_k` 和投影累加路径，找到最早产生差异的位置。早期 4,096 上限、关闭推测的对照与本轮 `cold2/`、`warm2/` 的 1,024 上限对照均在第 37 个生成 token 分叉（冷 368、暖 200007），`pair1/paired.json` 仅保存摘要。

## 原快照的接手步骤（已只读核对）

先只读核对分支、工作树、上述指纹及 `pair1/paired.json` 的 `failures`、`real_qa`，再对照 `build/audit-pair.IG1Z2ehQ/findings.md` 和同目录 `qcold1/`、`qwarm1/`。早一轮关闭推测后前 36 个 ID 相同，第 37 个分叉，具体内核未定位。先简报差异，勿将旧实验当成本轮逐 token 证据。核对生产哈希和 8080 监听，若有进程先确认 PID 和可执行文件。历史授权不延续，不自行重跑 GPU、修改引擎、切换服务、提交、推送或另建工作树。
