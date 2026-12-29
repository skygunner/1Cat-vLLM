# 1CatRT Tarnik · 首次集成 · 2026-12-29

本次只更新开发分支。已安装版本和回退记录见 [production.json](../production.json)。不将这次离线构建视为部署或正式发布。

## 身份与兼容

- 独立维护的非官方分支，保留上游 [LICENSE](../../../LICENSE) 与 [NOTICE](../../../NOTICE)。对外展示 `1CatRT Tarnik`，首个工作区版本为 `2.1.0+tarnik.1`。其中 `2.1.0` 来自目标工作区。实际代码比 v2.1.0 标签新，复现请用下表提交。SemVer 比较优先级时忽略加号后的构建元数据。
- `onecat --version` 输出 `onecat 2.1.0+tarnik.1 (1CatRT Tarnik)`。直接服务的 `/props`、`/v1/telemetry`、`/v1/1cat/status` 上报 `engine` 和 `engine_version`。`/version` 与 `/api/version` 沿用单字段版本响应。可执行文件、模型 ID、服务标识及原有路由不变。
- 评测建议保存原始引擎名和完整版本字符串。本机探测可能根据进程名把引擎归类到 1CatRT，比较时应保留 `+tarnik.` 后缀。未修改 Trident、历史条目或榜单。未启动 HTTP 服务，未验证页面显示。

## 来源

| 对象 | 提交 |
|---|---|
| 原 dev | `b99146622773b250db9cd6e9672b13efef01cbb5` |
| 原完整上游基线 | `1d2d3ab242d737f3fcea40acb1986aa937ee091f` |
| 目标 main | `52387981e00a6bc56c6c2be0b5b3ed14a910f4b5` |
| 双亲合并 | `17b8b5addd` |
| PP=2 初始化 | `fcb64fce6e` |
| Tarnik 构建源码 | `8bc9845b27e81c261bbd82a0be9cc6a56e0599f0` |

纳入 99 个缺失的上游提交，处理 31 个冲突文件。分别检查旧 dev 和目标的祖先关系，缺失均为 0。上游原有的空白差异保留，fork 相对目标的 `git diff --check` 通过。逐项结论见 [台账](../../../PATCHES.md)。

- 上游通用异步通信和缓存权重接口保留。Glimmer 仍走按行交换、两段投影及权重复用。分行时遵守上游 K16 输出限制。保留 D128、长命中、短批次、1537 阈值和稠密头单次 softcap。
- #2239 替换旧手算预留。#2260 与 #2332 使用上游实现。原版工作区编译受阻，三项先标为暂停，待纯上游复验。#2278 和 #2331 缩小至服务默认预算、用量字段和每 token 的 scale 完整性校验。
- 保留上游 Responses 工具命名空间与 JSON 工具调用优先级、fork 的阶段边界和预算统计。Realtime 不将阶段标签转成文本。
- 上游原始构建在 scheduler/policy.rs 的 PP=2 分支报 E0063。单独移植 [#2379](https://github.com/1CatAI/1CatRT/pull/2379) 的一行 `immediate_tokens: 0`，与提交 `cec8ee82765bbad42d78c941ad9ded59dafeb9a8` 对应文件相同。保留原作者，未将该 PR 计入上游基线。

## 验证条件

三个工作树分别构建，指定独立 CLI、SM70 库和 pack 缓存。CUDA 12.8.61、G++ 13.4.1、驱动 580.196.11，双 V100 SXM2 16 GiB、每卡 250 W。原生产对照为重新编译的 P13.2 源码，未运行已安装的程序。

- 纯 main 的 onecat-plan 与 onecat-models 通过 302 项，忽略 8 项。仅加 #2379 的对照工作区通过 1535 项，忽略 28 项。Tarnik 工作区通过 1581 项，忽略 28 项。首次隐藏 GPU 时自动探测找不到插件，显式指定各自的 ONECAT_BACKEND_LIB 后重跑。
- 遥测身份测试在改名前 3 项失败，改名后均通过。CLI 版本测试、SSE 阶段拆分、命名空间、预算、调度跨页、长前缀命中及 503 挂起回归通过。
- 格式、严格 Clippy、hygiene、ELF、ShellCheck、配置和 forkctl 测试通过。严格 PTX 审计 3052 个内核，失败 0，最大 local memory 为 0 B。D128 longkv 24 组通过，最大报告误差 1.78e-6。
- 候选 CLI SHA-256 为 `abd62290785aff1e6eea955c71fc3fee1d0a0dc5cd67cd24b57cad86349dee55`，SM70 库为 `f050f49552013e93e0b169a1ac5325201b7a9def240b018cd5c722b5d995bc33`。
- P13.2 Rust 对照通过 1403 项，忽略 22 项。三套 CTest 均在 `test_qwen4_v41_inkling` 遇到 NCCL 依赖问题。默认路径无法加载库，NCCL 2.32.7（链接 CUDA 13）在 FP16 AllReduce 失败。改用 NCCL 2.26.2（链接 CUDA 12）仅复跑该项，三组均通过。合计 P13.2 为 52 通过、1 跳过，上游 67 通过、1 跳过，Tarnik 67 通过、2 跳过。候选跳过 test_dflash_ar_conv 和 test_comm_moe_route_sum_allreduce。上游缺四卡时前者返回成功，不能算作四卡覆盖。

## 离线短测

Muse-Glimmer 1.5 30B NVFP4，TP2，INT8 KV，C1，196608 总上下文，4096 分块，8 个前缀槽，显存利用率配置 0.96，关闭 CUDA Graph，动态 DFlash-2 K≤7，greedy、seed 42。每组各一次，8192 实际冷输入、缓存命中 0、128 输出，TTFT 从提交起算，排除打包与加载。接受率取该请求的 seq_rounds，未混入预热。

| 构建 | TTFT ms | Prefill tok/s | Decode tok/s | 每轮 ms | 草稿接受数 | KV 完整上下文容量估算 |
|---|---:|---:|---:|---:|---:|---:|
| P13.2 | 2800.33 | 2925.4 | 295.1 | 17.93 | 106/168 | 2 |
| main + #2379 | 2847.38 | 2877.0 | 441.6 | 17.98 | 112/112 | 3 |
| Tarnik | 2849.28 | 2875.1 | 440.0 | 18.04 | 112/112 | 3 |

候选与修正后的上游相近。相对 P13.2，Prefill 低约 1.7%，一次测量不能定性为回退。Decode 的差异伴随每轮平均交付量从 5.29 提高到 7.94，每轮耗时相近。未比对生成 ID，未解释接受率变化，不能推断普遍提速或精度等价。容量数字不代表实际并发。

另用 256K 配置启动候选，确认有效上限 262144、C1、8 个前缀槽。1024 输入和 32 输出成功。未跑满长 256K、在线服务、真实多并发或长期稳定性。

## 复验

按 [构建指南](../../contributing/1cat-v2-architecture.md) 准备工具链。从各自干净工作树根目录执行，分别设置只供该工作树使用的 `ONECAT_CACHE_DIR`、同一 `MODEL_DIR`、`DFLASH2_DIR` 和指向候选根目录的 `TARNIK_ROOT`。运行前让动态链接器能找到 CUDA 与 NCCL 2.26.2（CUDA 12）。上游对照先单独应用上表的 PP=2 修复。

```bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=0,1
cmake -S csrc/sm70 -B build/cpp -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=70
cmake --build build/cpp -j8
export ONECAT_REPO_ROOT="$PWD" ONECAT_SM70_LIB_DIR="$PWD/build/cpp"
export ONECAT_BACKEND_LIB="$ONECAT_SM70_LIB_DIR/lib1cat_sm70.so"
export CARGO_TARGET_DIR="$PWD/crates/target"
cargo build --manifest-path crates/Cargo.toml --release --locked -p onecat-cli
ctest --test-dir build/cpp --output-on-failure
CUDA_VISIBLE_DEVICES='' cargo test --manifest-path crates/Cargo.toml --workspace --locked --no-fail-fast
bash "$TARNIK_ROOT/deploy/dual-v100-glimmer/bench-phase2.sh" phase2-prefill-192k "$PWD/build/bench.log" 8192 128
```

仅候选另查以下各项。

```bash
crates/target/release/onecat --version
build/cpp/test_prefill_d128 longkv
bash deploy/dual-v100-glimmer/bench-phase2.sh phase2-prefill-256k "$PWD/build/bench256.log" 1024 32
cargo fmt --manifest-path crates/Cargo.toml --all -- --check
cargo clippy --manifest-path crates/Cargo.toml --workspace --locked --all-targets -- -D warnings
bash tools/v2/check_v2_hygiene.sh --all . build/cpp --strict-fmt
bash tools/v2/check_v2_hygiene.sh --check-elf crates/target/release
crates/target/release/onecat audit-ptx build/cpp/lib1cat_sm70.so --strict
bash deploy/dual-v100-glimmer/test-config.sh
bash tools/fork/test-forkctl.sh
shellcheck tools/fork/*.sh
shellcheck -s bash --severity=error tools/v2/*.sh
```
