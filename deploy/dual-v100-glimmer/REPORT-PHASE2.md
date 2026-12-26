# 第二阶段：双 V100 Muse-Glimmer Prefill、显存与 HiCache

以第一阶段 `50011b124e`、原 `onecat` 可执行文件、SM70 动态库和生产 Profiles 为不可变对照。双 V100 16 GiB、NVLink、每卡 250 W；TP2、并发 1。不安装系统级 NCCL。初始筛选使用原二进制；后续获批的 Glimmer 定向预算修复使用独立 Rust 构建，实测见下方「预算修复验证」。本文的补验附录由工作站原始日志生成；尚未完成的用例不会被写成通过。

## Phase 2 已完成 · 双 V100 生产默认配置

本机双 Tesla V100 16 GB 的默认配置为 [phase2-prefill-256k](profiles/phase2-prefill-256k.env)。使用包含显存预算修复的 release。总上下文 **266240**，计入模板后输入 262144 时，推理和可见输出合计最多 4096 tokens。TP2、INT8 KV、DFlash-2 动态 K≤7、Prefill Chunk 4096、GPU Memory Utilization 0.96、Prefix 8 槽、自动 L2、每卡限功率 250 W。并发 1，关闭视觉和 CUDA Graph。

- **长输入补验**见文末。实输 196608 和 262144，各生成 1024 tokens，Decode 分别为 **141.46 / 197.15 tok/s**。256K 追加请求命中原前缀 196592 tokens，TTFT 48.85 秒，计时包含追加部分的 Prefill。两档 Draft 接受率为 45.62% / 60.30%，单次测量无法证明上下文越长越快。
- **稳定性**：可见输出负载 601.94 秒内 237 次成功。另一次实输 262144 的串行补验在 302.30 秒完成 75/75 请求，输出 38400 tokens，端到端 127.02 tok/s。后 74 次命中 99.62% 前缀，不能外推到连续冷输入、多并发或持续数天的负载。两卡采样最低各余 329 MiB，进程 Swap 最高 1.36 GiB。满长补验只校验生成与长度，未评价代码正确性。
- **操作**：从仓库根目录执行 `bash deploy/dual-v100-glimmer/install.sh` 准备已有构建，空闲时用 `bash deploy/dual-v100-glimmer/deploy.sh` 后台部署。省略启动 Profile 默认进入 Phase 2。已按相同参数运行的进程无需重启。
- **回退与恢复**：排空请求后执行 `bash deploy/dual-v100-glimmer/deploy.sh rollback` 切换至 Phase 1 的 `production-192k`（总长 196608、Chunk 1024），用 `bash deploy/dual-v100-glimmer/deploy.sh restore` 恢复 Phase 2。切换会中断服务并清空进程缓存，复用同一修复版程序。具体操作见 [部署说明](README.md#roll-back-and-restore)。

## 历史筛选与预算修复过程

以下保留各轮当时的配置、限制及判断。生产选择以上面的收尾结论为准。

**更新：**独立预算修复构建已在 192K / 256K 跑通 Chunk 4096、DFlash-2、8 槽及 ≥32316 个 Global KV blocks，压力回访 TTFT 约 44 ms；本次完整回放与 needle 的每卡采样低点是 **291 / 331 MiB**。未覆盖 256 MiB 或生产长测，当时保留第一阶段配置。下面各条为原二进制的历史对照。

- **32 Ki cold prefill：**INT8 KV + DFlash-2，关闭 CUDA Graph，实际 Chunk 4096。三轮 Prefill 2693.1 / 2693.3 / 2694.7 tok/s；中位 2693.3，相对同总上下文的 Chunk 1024 对照 2349.5 为 **+14.6%**。TTFT 13.947 → 12.166 s（−12.8%），Decode 296.6 → 293.5 tok/s（−1.0%）。这不是 Agent 端到端加速比例。
- **原版 Agent 回放：**四臂各完成同一 11 请求、5632 输出 tokens。1024+auto 总墙钟 214.01 s；4096+auto / 0 GiB / 8 GiB 分别 208.20 / 208.04 / 208.13 s（约 2.7–2.8%）。但压力后回访，1024+auto 的 TTFT 44 ms、命中 99.98%、L2 state promotion/hit +1/+1；4096 三臂 TTFT 17.07–17.13 s、命中 0.32%、没有 promotion。8 GiB 分支虽记录 L2 KV 约 4.29 GB 已占用，未找回目标前缀。**当时保留 Chunk 1024 + auto 为多会话默认；4096 是冷输入优先候选，不是通用升级。没有证据推荐显式 8 GiB。**
- **256 Ki cold prefill：**精确输入 262144 tokens，总上下文 266240。请求 Chunk 4096 时 Planner 实际选择 2048；对照 Chunk 1024 同参数。Prefill 1593.5 → 1677.5 tok/s（+5.3%），TTFT 164.508 → 156.274 s（−5.0%），Decode 209.7 → 210.7 tok/s。单次对照，不等于生产稳定性通过。
- **当时的 Profile 建议：**FP16 128 Ki 质量参考继续使用 `fast-128k`；`phase2-fp16-128k` 是实测 128 Ki 输入加 4096 输出位置的 FP16 候选，Chunk 2048（请求 4096 时下调），2064.7 tok/s、TTFT 63.483 s、Decode 247.7 tok/s。`phase2-prefill-192k`（INT8、200704 总上下文、Chunk 4096）和 `phase2-prefill-256k`（INT8、266240、修复版 Chunk 4096）是独立候选。当时保留第一阶段配置。进程需独占两卡；不要和现有服务同跑。

以下是历史复现命令。基准需独占两卡，显式指定 192K 仅用于对照。

```bash
cd /path/to/1CatRT
bash deploy/dual-v100-glimmer/bench-phase2.sh phase2-prefill-192k /data/p2-192.log 4096,32768,65536,131072,196608
bash deploy/dual-v100-glimmer/bench-phase2.sh phase2-prefill-256k /data/p2-256.log 262144
bash deploy/dual-v100-glimmer/start-server.sh phase2-prefill-192k
```

若还需回退预算修复，先切至 Phase 1 并停止服务。原 release 二进制保留在 `$HOME/models/.1cat-bench/phase2-resume/onecat-pre-9c3bc5d-6fb024d7`（SHA-256 `6fb024d7f0ea3b6dfa1d8d9cf4070c4e69de2ebbbbc376cee72bf968689bd506`）；停止服务并校验后，将其恢复到 `crates/target/release/onecat`。现用修复版 SHA-256 `d46371bdb1bff6ca87ee47f72a99dd637f7e3893410c09d1df32bab945a75a3c`。不需回滚 CUDA 或模型包。 恢复 Phase 2 前先还原并校验修复版程序。

## 精确长度与对照

`bench --prefill-lens` 直接组装指定长度的 token-ID prompt。固定前缀/BOS 若存在已经计入总长；没有 chat template，`template_tokens=0`；冷跑以 `logical`、`new` 和 `cached=0` 验证。`decode-steps=128` 对应首 token 加 127 后续输出。最大上下文另留 4096 个位置，不将这 4096 计为实际输出。第一阶段 129024 / 194048 / 258048 是人为传入的档位，而非 tokenizer 或模板删减，不与当前精确长度混记。真实 chat 则以返回的 `usage.prompt_tokens` 为准（含模板），不能用源文件字符数代替。

标准冷跑 Chunk 1024，格式为 **输入 tokens：Prefill tok/s / TTFT s / Decode tok/s**：

- NVFP4 FP16、无 draft：4096：2550.3 / 1.606 / 82.9；32768：2417.8 / 13.553 / 81.0；65536：2257.5 / 29.031 / 79.4；131072：1992.8 / 65.772 / 76.2；196608：1783.6 / 110.231 / 73.2；262144：1614.4 / 162.382 / 70.6。
- FP16 DFlash-2：4096：2461.3 / 1.664 / 303.3；32768：2339.3 / 14.008 / 298.7；65536：2187.6 / 29.958 / 285.1；131072：1939.3 / 67.587 / 247.1。
- INT8 DFlash-2：4096：2451.3 / 1.671 / 303.2；32768：2341.6 / 13.994 / 296.8；65536：2194.2 / 29.867 / 278.4；131072：1948.5 / 67.270 / 241.8；196608：1752.9 / 112.164 / 220.4；262144：1593.5 / 164.508 / 209.7。

Chunk 512 / 1024 / 1536 / 2048 / 3072 / 4096 在 32768 冷输入时分别为 1795.8 / 2349.5 / 2513.5 / 2541.2 / 2664.0 / 2701.1 prefill tok/s（INT8、no graph、util 0.96、max context 200704）。请求 6144 / 8192 在这组条件下实际变为 3072 / 4096，不能按独立大 Chunk 记成绩。测试结果应同时读取 `[9] Runtime` 和 `kv_resident`。

## 显存与边界

- 两卡 NVML 各报告 16384 MiB，总量中约 240 MiB reserved；空闲 `memory.free` 通常 16140 MiB。Planner 报 CUDA 总量 15.77 GiB，其预算上限不是 NVML 总量乘利用率。ECC 保持开启；不能把全部 reserved 都归因为 ECC。余量采用 NVML `memory.free` 采样下限，1 秒采样不能保证捕获亚秒瞬态。
- 同一 192 Ki 对照，Chunk 1024 / 4096 的 Planner scratch 为 2.58 / 3.15 GiB，权重估算同为 10.49 GiB，实测 resident KV 为 517056 / 282256 tokens，日志报告 SWA 固定区 283 / 404 MiB、Draft ring 145 / 207 MiB，均为 8 个 GPU prefix slots。INT8 Global KV 的 K+V 和 FP32 scales 按 13 层、每 rank 1 个 KV head、维度 128 推导为 3432 bytes/token，不含页元数据；据此有效 517056 / 282256 tokens 分别约 1692 / 924 MiB。权重文件大小、scratch 估算和实测显存不能简单相加当作 allocator 分项账。
- `budget_shared_kv_blocks` 取 `min(plan_budget, live_budget)`；live budget 用当前 CUDA 可用显存，扣 draft scratch/RoPE、graph headroom 和 SWA 等固定项。Planner 的 QPN LM-head 和至少 512 MiB DFlash scratch 为预算预留，不是独立的实测分配。当前 no-graph live guard 仍留 256 MiB；DFlash+graph 路径留 1024 MiB。util 0.97 / 0.98 的预估 KV 566384 / 598304，最终均 517488 tokens、最低采样 1499 MiB，说明增加 util 没突破另一个约束，不应以牺牲 OOM 保护换余量。
- 初始生产候选低点为 1299 MiB（192 Ki）及 1337 MiB（256 Ki），未达到 1024 / 768 / 512 / 384 / 256 MiB 目标档，不能声明 384–512 MiB 稳定。未用填充显存冒充生产优化。可执行文件只允许利用率 0.10–0.98；0.985/0.99 为参数拒绝，不是 OOM。
- 起初 393216 / 524288 精确输入加 4096 输出保留时，被严格 Planner 拒绝；默认配置的 262144 是已完成的标准冷输入上限。较低 prefix ratio 0.05、小 Chunk 512、util 0.98 的独立复验仍拒绝；两个请求对应的 Planner 硬上限为 368672 / 375232 tokens，不是已实跑容量。未用 `--no-strict` 伪造达到目标。

### 显存预算复核：保留 Chunk 1024 的 Prefix 容量

**结论：当前参数不能同时保持原 KV 容量和提高 Chunk；这不是 GPU 实体显存已经耗尽。** 基线（总上下文 200704、util 0.96）有 8 个 L1 SWA/Draft 快照槽及 32316 个可用 Global KV blocks（517056 tokens）。此前 Chunk 4096 回访退化时，快照槽仍为 8，但 Global KV 只有 17641 blocks。全局 token 页与 SWA/Draft 尾部快照都要存活才能完整命中；只锁快照槽不等于保住缓存。既有回放也记录了 Chunk 4096 的 L2 state resident 在 `pressure_8` 从对照的 23 降到 12，回访无 promotion；不能仅凭这些数据断言唯一的驱逐路径。

本轮使用相同 TP2 / INT8 / DFlash-2 / no graph / auto L2，显式固定 8 槽。按请求 Chunk 1024 / 2048 / 3072 / 4096 排列，**真实 resident blocks** 如下：

- 总上下文 **200704**：**32316 / 27706 / 23068 / 17668**。1024 使用原 util 0.96，其他为 0.98；4096 取不带 profiler 的重测。全部解析为请求的 Chunk。
- 总上下文 **266240**，util 0.98：**31121 / 26484 / 21846 / 16446**。末项解析为 4096，但加载后只有 **263136 tokens**，严格启动门槛拒绝服务（非 OOM）；另外三档也未达到 192K 基线容量。即使用同档 256K 的 31121 作为基线，其他档仍不满足。
- 除原 1024 对照外，其余档均未通过容量门槛，不运行验收回放。原对照复跑全部 **11 请求、5632 输出 tokens**；逐请求输入、输出、cached token 数与原日志一致。回访 **44560/44571 命中（99.98%）**、TTFT **43.93 ms**，与原 **43.70 ms** 一致。

**预算代码与实测证据。** `vram_budget.rs::compute_generic_vram_budget` 先取 `min(CUDA total × util, free)`，扣权重、activation workspace 和 `glimmer_budget.rs::family_aux_headroom_bytes` 的家族预留。Chunk 增大同时增大真实 scratch 与活跃 SWA/Draft ring（环每条按 `ceil((2048 + chunk)/16)+1` 分页；快照数不变）。`rank_worker_init.rs` 加载权重后用 `capacity.rs::VramBudget::for_loaded_rank` 再按 `CUDA free_after_load + arena` 压低可用预算。`muse_glimmer/budget.rs::budget_shared_kv_blocks` 最终取 `min(plan_budget, live_budget)`：前者扣权重差和实际环预算，后者从当时 CUDA free 扣 draft 估算、实际环和 **256 MiB** no-graph guard。然后 `PagedKvArena::alloc` 用 `Session::alloc_buffer` 底层 `cudaMalloc` 一次性分配固定页池；后续显存空闲不会自动转成更多页。50 ms NVML、CUPTI 和启动日志都支持这点；当前日志未打印两个 bound 及调用处 `free_now` 的精确字节，**不声称逐项对齐了全部 1297 MiB，也不把较紧的 bound 在所有配置中武断归为同一侧**。

两个已经对到真实权重/分配路径的过量预留：

1. Planner 在 untied LM head 上预留 `101120 × 6656 × 1.5 = 1009582080 B`（**962.81 MiB**）QPN8/QPN4，实际此 pack 的 LM head 是 NVFP4，`muse_glimmer/mod.rs` 只给 FP16 head 初始化这两份副本。
2. `blocks/dflash2/mod.rs::estimate_scratch_vram_bytes` 在 live guard 估算里无条件计入 **1456865280 B（1389.38 MiB）** QPN8 projections（含 fused context KV）。此 pack 的 FC、Q/K/V/O、gate/up/down 是 NVFP4，`weights.rs` 不给它们建 FP16→QPN8 副本；INT8 KV 路径也不走 FP16 fused context KV。两类卷积 projection 仍是 FP16，CUPTI 每卡确实记录 10×11075584 B codes 和 10×173056 B scales，合计 **112486400 B（107.28 MiB）**。这同时说明该估算漏列这两类卷积副本。两侧高估落在不同的 bound 内，**不能相加**当作可回收物理显存；真实 tap、projection scratch、RoPE、通信/驱动与安全垫均不能一概删除。

**以已分配页为基准的增量需求（每卡）。** 每块 `13 × 2 × 16 × (128 + 4) = 54912 B`。恢复 32316 blocks，192K/4096 从 17668 需 **804350976 B（767.09 MiB）**，256K/4096 从 16446 需 **871453440 B（831.08 MiB）**。后一档只达到 266240 启动门槛则至少增加 194 blocks，即 **10652928 B（10.16 MiB）**，但仍不保缓存。两项完整容量都低于 913 MiB/卡；这是页载荷，不含分配粒度及随后分配峰值。仅以既有 192K 实测低点 1297 MiB 减新增页，静态余量约 **530 MiB**：若坚持留 768 MiB，还差约 238 MiB；512 MiB 仅有约 18 MiB 算术余度；384/256 MiB 则还可分别分配约 146/274 MiB，但未实测。256K 以拒绝前 CUDA 快照 **1298.25 MiB** 减新增页约留 **467 MiB**，不代表运行中峰值或通过。没有用填充显存、降低槽数或绕过门槛凑余量。

**峰值口径。** 新采样覆盖服务完整生命周期（按 UUID，50 ms）；原对照回放最低 1495 MiB/卡，192K/4096 无 profiler 启动最低 1311 MiB/卡。`nsys --cuda-memory-usage=true` 的 192K/4096 启停 trace 按 CUDA device 分配/释放事件重建得每卡峰值 **13965.45–13965.47 MiB**（进程已追踪动态 device allocations，不等于 NVML 全卡占用），两卡事件字节在退出时均归零。Profiler 改变显存预算：192K/4096 只得 17133 blocks，1024 也从 32316 降到 31808，因此带 profiler 的两组都未跑验收请求。**服务负载中的事件级瞬峰、长期泄漏与 768/512/384/256 MiB 各档稳定性仍未验收。**

**最小修复提案（未实施）。** 先在 rank 预算与 Glimmer KV sizing 打印权重加载后的 CUDA free、两个 bound、逐项 reserve、选中块数，以及最后一次初始化前后的 GPU free；为此 pack 增加预算回归。然后只在 Glimmer 路径让 Planner 按实际 LM head 布局预留 QPN，live estimate 按 DFlash projection 的已解析布局及 codec 计入真实副本（包含 FP16 卷积与 scales）。两处暂仍保留 `min`、固定安全垫、8 槽、原 KV 容量门槛；不要只把 `gpu-memory-util` 上限抬高。新的 profile 从安全档往下验收，先证明同一 11 请求回访、长上下文 needle/贪心 token ID、CUDA 分配高水位和退出回收，再讨论 256 MiB 专用余量选项。两卡始终 250 W，无需修改 CUDA、驱动或系统设置。

原始记录：`.1cat-bench/phase2-resume/vram-probe/approved_*/`（`server.log`、`result.jsonl`、`vram50ms.csv`、可选 `alloc.nsys-rep`）；既有 `closure/serve_base_auto.jsonl` 与 `closure/serve_c4096_auto.jsonl` 为回放对照。

### 预算修复验证：192K / 256K 均保留 Prefix 容量

修复仅作用于 Glimmer 的两道预算：Planner 对**已确认 NVFP4** 的 LM head 不再留 FP16→QPN 副本空间（无 pack 证据仍用原估算）；INT8 KV 的运行时估算根据实际解析的 DFlash 投影计入 QPN8 codes、scales 和 FP16 卷积副本。其他 codec 的估算、`min(plan, live)`、256 MiB no-graph 安全垫、util 上限、严格启动检查和 CUDA 算子均未变。

新增日志把先前的推断缩小到具体上限：192K / 4096 / util 0.98，CUDA `free_now=4167303168 B`，SWA/Draft 环 `641481984 B`，DFlash scratch+RoPE `893069312 B`（其中 QPN8 `112486400 B`）。最终 `plan_budget=1979797248 B` **小于** `live_budget=2364316416 B`，所以此配置仍由 rank Planner 限制，不是 live guard 或物理显存用尽。把旧 LM-head 预留 1009582080 B 加回 Planner、把旧 QPN8 估算加回 live 账，两档预测旧实配与旧日志相差不超过一个 54912 B 块（包含 dummy/整块取整口径），并且旧 Planner 也比旧 live bound 更紧。不能把两处超额预算叠加计算。

- **192K / util 0.96：**实际 Chunk **4096**，8 槽，**36027 blocks / 576432 tokens**；11 请求共 **190.58 s**，冷 TTFT **17.074 s**，压力回访 **44.11 ms / 99.98%**。精确 **196608** token needle 命中，四个贪心样例与原构建逐 token 一致。完整回放和质量任务最低 **291 MiB/卡**（50 ms NVML）。
- **256K / util 0.96：**实际 Chunk **4096**，8 槽，**34804 blocks / 556864 tokens**；11 请求共 **191.15 s**，冷 TTFT **17.124 s**，压力回访 **43.96 ms / 99.98%**。精确 **262144** token needle 命中，同样 4/4 贪心样例一致。完整回放和质量任务最低 **331 MiB/卡**（50 ms NVML）。
- 两个回放均从 `50011b124e` 的源文件冻结原提示，各 5632 输出 tokens。启动分档：192K 的 util 0.94/0.949/0.955 为 **675/567/411 MiB**，只有后两档满足 **32316 blocks**；util 0.935 被严格 Planner 拒绝，未得到约 768 MiB 又保原容量的配置。256K 的 util 0.955 被严格 Planner 拒绝，0.96/0.98 启动采样 **347/295 MiB**。没有放宽任何检查或用无效分配逼近 256 MiB。
- 独立 **256K / util 0.98** Nsight CUDA 分配事件运行，实际 **34297 blocks、8 槽**，262144 needle 命中，NVML 低点 **305 MiB/卡**。每卡动态 device allocations 峰值 **14928.35 / 14928.33 MiB**，最后一次动态 device 分配在约 3.35 秒初始化阶段，后续请求未新增这类分配，退出后事件净字节为 0；此值不含 CUDA/NVML 保留区，不代表无 profiler 的物理峰值。两份无 profiler 回放均正常退出且无 OOM；不能代替生产长测或证明 **256 MiB** 可用。

证据：`phase2-resume/vram-probe/patched_scan_*/`、`patched_accept_*/`、`patched_trace_266240_098/`。独立可执行文件为 `phase2-resume/vram-patch-target/release/onecat`；原二进制、SM70 库及生产配置未替换。

## Nsight：主要收益不是 GEMM 时间下降

两个 Nsight Systems trace 的精确输入均为 32768。取第一和最后一个 NVFP4 prefill dequant 事件之间近似 prefill 区间，按两卡 kernel duration **相加**，不是墙钟；区间避开权重加载和绝大多数 decode，可能不含最后一小段 prefill 尾部。`Kernel2` 的 demangled name 为 Volta CUTLASS FP16 `s884gemm` Tensor Core，使用 256×128 tile；这不是 Tensor Core 利用率的硬件计数。

- Chunk 1024 → 4096：GPU kernel 合计 **27.912 → 24.296 GPU-s**；区间约 **14.039 → 12.206 s**。
- CUTLASS FP16 GEMM：18.823 → 18.583 GPU-s（67.4% → 76.5%）。Dequant：2.856 → 0.717（10.2% → 3.0%），launch 14080 → 3520。P2P + 融合 norm：2.495 → 1.499（8.9% → 6.2%）。Attention，含共享 SWA/Global kernel：3.133 → 2.975（11.2% → 12.2%）。融合 QK norm/RoPE/KV write 为 0.123 → 0.115 GPU-s；MLP elementwise 0.370 → 0.328 GPU-s。
- 同一个 prefill trace 窗口，CUPTI memcpy 的 H2D 字节合计 **1,556,200 → 1,061,032 B**、调用 496 → 112；累计事件时长 0.776 → 0.275 ms。D2H 均 **8 B**；D2D 64,651,264 → 64,012,288 B。这是带 CUDA memcpy 事件的载荷，不含 kernel 发起的 NVLink 传输，也不是 HiCache 回放的传输量。
- 按同一个 GPU-s 分母，约 **59%** 的减时来自 dequant、**28%** 来自 P2P/fused norm；GEMM 是最大的剩余项，但其总时长只降约 1.3%。这支持减少重复 dequant 和跨 chunk 开销，而不支持把提升归因于更高 Tensor Core occupancy。当前 trace 没有分层 NVTX、硬件计数或 scheduler 阶段标注，不能可靠地拆分 39/13 层各自时长、精确 HBM/NVLink 带宽、Draft prefill 独立占比、CPU 调度占比或硬件 roofline 结论。本机驱动报告 `RmProfilingAdminOnly: 1`；未提权或改驱动权限以打开 Nsight Compute 计数。

源码提案（仅分析，未修改）：在 `crates/onecat-models/src/muse_glimmer/mod.rs` 的 `max_step_tokens`、`budget.rs::budget_shared_kv_blocks`、`crates/onecat-models/src/blocks/dflash2/mod.rs` 的 `DFlash2CtxScratchRef` 和 `ctx_kv.rs::populate_context_kv_with_scratch` 之间将 target tap 保留尺寸与 projection staging cap 独立建模。先用分配字节日志核实重叠生命周期；已有 projection sub-chunk 能力可小范围复用，但 context KV 的 dequant/GEMM 不能一律延迟到 Decode。按每 token 6656 hidden、5 taps、FP16，单独缩小 aux concatenation 与 hidden staging 由 4096 到 1024 的算术上限约 **234 MiB/rank**，不是实测或可立即释放的容量。验证需覆盖 CUDA stream/event 顺序、graph replay、prefill/decode token ID、needle、不同 Chunk、长输入吞吐以及 OOM 门禁；无证据不减少 live guard。

## HiCache、PCIe 与 NCCL

Glimmer 的活跃 Global KV 保留在 GPU；此二进制上不能以加 RAM 直接补 384/512 Ki 活跃上下文。区分 L1 GPU 命中、L2 pinned SWA checkpoint、完整 prefix KV pages；只有相应 `l2_state` promotion/hit 或 `hicache_l2_blocks` / byte 计数变化，才能判定恢复路径。自动 L2 state slab 和显式 `--hicache-gb` 不同。补验在 **0 / 2 / 4 / 8 / 12 / 16 / 24 GiB** 下均完成、被测 onecat 进程 `VmSwap` 采样均为 0 KiB；整机零星 page-in 仍发生，不能归因于 onecat。65536-token warm 输入的 cached tokens 均为 32880，TTFT 全范围 **15.852–15.896 s**，不支持仅靠提高配额降低正常热轮延迟。真正的冷 KV 或状态回访看下方 Agent 计数。第一轮高配额和 Agent 回放因全系统 swap 计数变化中止，但仍有约 33 GiB `MemAvailable`；不能据此归因于模型内存压力。补验保留 host RAM 水位、模型自身 `VmSwap`、持续系统 swap-out 门禁；保留零星全局 page-in 记录而不直接判定模型依赖 swap。

NCCL 2.26.2 含 SM70 cubin，通过进程级库路径的目标 CTest 在两 V100 上通过：10 KiB FP16 AllReduce 36.2 μs / 0.28 GB/s，640 KiB 38.2 μs / 17.16 GB/s，另有 16 MiB broadcast 位级检查；TP4-only 项跳过。数字含测试线程墙钟开销。NCCL 的可用性与模型 TP2 实际 backend 是两件事：原单机 Glimmer `Comm` 选择 `nvlink_p2p_fused_ar_rmsnorm`，即使库在路径上；没有证据表明在不改核心源码和单机路径下可强制一个等价的 NCCL decode/prefill 后端。补验各三轮，32 Ki prefill 中位 **2337.5 → 2338.3 tok/s**，两边均是同一个 Native backend；这只说明库可见性本身没有带来可辨别的 prefill 收益。不要将独立 NCCL microbenchmark 与融合 P2P+norm 当成同工对照。

## 10 分钟稳定性与收尾

按最新要求达到 10 分钟后主动停止，不继续跑 30 分钟。Chunk 4096 / INT8 / auto / `max_ctx=200704` 在完成请求覆盖 **602.1 秒**内完成 **244 次请求、93696 输出 tokens、0 请求错误**，服务正常退出。请求边界采样两卡最低可用均 **1297 MiB**、最高 **57°C**，两卡均保持 250 W 功耗上限，结束后无推理进程、显存已释放，ECC uncorrected 均为 0。收尾读到 GPU1 NVLink Link 4 CRC 累计计数 **1**，其余已查询 CRC/Replay/Recovery 为 0；没有同一长测的全量计数起点，不能确定发生时间，也不能报告所有链路计数为 0。后续使用前应继续观察该计数是否增长。此轮没有实现 384–512 MiB 真实余量，因此没有该条件下的稳定性结论。

## 四组实机性能对照（三轮中位数）

原始记录：`$HOME/models/.1cat-bench/phase2-resume/perf-abcd-v1`。每个正式数据点独立启动 **3 次**取中位数，未将不同工作负载的旧日志拼进样本。A 原版 1024；B 原版当前总上下文下最大通过严格容量门槛的 Chunk（200704 / 266240 分别为 **4096 / 3072**）；C 修复版 1024；D 修复版 4096。相同 INT8 KV、TP2、7-step 动态 DFlash-2、auto L2、util 0.96、no CUDA Graph、250 W/卡。200704 / 266240 为总限额，输入分别为最多 196608 / 262144；原样生产 Profile 196608 的 Agent 另列。

精确测试用相同 token IDs、128 输出位置、temperature=0、seed=42、ignore_eos。Cold 缓存为 0；Warm 立即重发完全相同的 token IDs。Prefill 耗时取服务端提交至首 token 的 per-request Prometheus 增量（包括调度，不是 CUDA kernel 时间），TTFT 取客户端 SSE 首 token ID；Decode 取 127 ÷ 服务端从首 token 至末 token 的时间。

### A → D：主要性能对比

| Context | 原版 Prefill (tok/s) | 修复后 Prefill (tok/s) | Prefill 提升 % | 原版 Decode (tok/s) | 修复后 Decode (tok/s) | Decode 提升 % | Cold TTFT (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 4096 | 2,468.88 | 2,859.99 | +15.84% | 193.24 | 191.93 | -0.68% | 1.660 → 1.433 |
| 32768 | 2,348.67 | 2,697.41 | +14.85% | 256.66 | 239.47 | -6.70% | 13.953 → 12.150 |
| 65536 | 2,203.72 | 2,495.76 | +13.25% | 211.48 | 208.59 | -1.36% | 29.741 → 26.261 |
| 131072 | 1,955.24 | 2,180.41 | +11.52% | 295.79 | 291.34 | -1.51% | 67.040 → 60.117 |
| 196608 | 1,757.76 | 1,936.94 | +10.19% | 172.39 | 179.88 | +4.34% | 111.858 → 101.510 |
| 262144 | 1,598.70 | 1,746.99 | +9.28% | 230.29 | 229.36 | -0.41% | 163.980 → 150.062 |

### A/B/C/D 全量精确上下文指标

| 组 | 输入 tokens | Cold Prefill tok/s | Prefill s | Cold TTFT s | Warm TTFT s | Warm hit % | Decode tok/s | Draft 接受 % | Accepted draft / round | 含校正 token / round |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 4096 | 2,468.88 | 1.66 | 1.66 | 0.03 | 99.61 | 193.24 | 42.72 | 2.32 | 3.32 |
| B | 4096 | 2,854.91 | 1.43 | 1.44 | 0.03 | 99.61 | 192.07 | 42.72 | 2.32 | 3.32 |
| C | 4096 | 2,457.79 | 1.67 | 1.67 | 0.03 | 99.61 | 193.29 | 42.72 | 2.32 | 3.32 |
| D | 4096 | 2,859.99 | 1.43 | 1.43 | 0.03 | 99.61 | 191.93 | 42.72 | 2.32 | 3.32 |
| A | 32768 | 2,348.67 | 13.95 | 13.95 | 0.03 | 99.95 | 256.66 | 58.96 | 3.78 | 4.70 |
| B | 32768 | 2,690.59 | 12.18 | 12.18 | 0.03 | 99.95 | 240.01 | 57.14 | 3.45 | 4.38 |
| C | 32768 | 2,339.00 | 14.01 | 14.01 | 0.03 | 99.95 | 256.74 | 58.96 | 3.78 | 4.70 |
| D | 32768 | 2,697.41 | 12.15 | 12.15 | 0.03 | 99.95 | 239.47 | 57.14 | 3.45 | 4.38 |
| A | 65536 | 2,203.72 | 29.74 | 29.74 | 0.03 | 99.98 | 211.48 | 58.75 | 2.94 | 3.94 |
| B | 65536 | 2,497.17 | 26.24 | 26.25 | 0.03 | 99.98 | 208.21 | 58.08 | 2.94 | 3.85 |
| C | 65536 | 2,191.32 | 29.91 | 29.91 | 0.03 | 99.98 | 211.27 | 58.75 | 2.94 | 3.94 |
| D | 65536 | 2,495.76 | 26.26 | 26.26 | 0.03 | 99.98 | 208.59 | 58.08 | 2.94 | 3.85 |
| A | 131072 | 1,955.24 | 67.04 | 67.04 | 0.04 | 99.99 | 295.79 | 80.45 | 5.63 | 6.63 |
| B | 131072 | 2,182.30 | 60.06 | 60.07 | 0.04 | 99.99 | 291.61 | 80.45 | 5.63 | 6.63 |
| C | 131072 | 1,948.03 | 67.28 | 67.29 | 0.04 | 99.99 | 295.35 | 80.45 | 5.63 | 6.63 |
| D | 131072 | 2,180.41 | 60.11 | 60.12 | 0.04 | 99.99 | 291.34 | 80.45 | 5.63 | 6.63 |
| A | 196608 | 1,757.76 | 111.85 | 111.86 | 0.04 | 99.99 | 172.39 | 52.94 | 3.00 | 3.85 |
| B | 196608 | 1,939.50 | 101.37 | 101.37 | 0.04 | 99.99 | 180.93 | 56.35 | 3.29 | 4.10 |
| C | 196608 | 1,753.85 | 112.10 | 112.11 | 0.04 | 99.99 | 172.39 | 52.94 | 3.00 | 3.85 |
| D | 196608 | 1,936.94 | 101.50 | 101.51 | 0.04 | 99.99 | 179.88 | 56.35 | 3.29 | 4.10 |
| A | 262144 | 1,598.70 | 163.97 | 163.98 | 0.04 | 99.99 | 230.29 | 73.47 | 5.14 | 6.05 |
| B | 262144 | 1,731.06 | 151.44 | 151.44 | 0.04 | 99.99 | 231.03 | 73.47 | 5.14 | 6.05 |
| C | 262144 | 1,599.64 | 163.88 | 163.88 | 0.04 | 99.99 | 232.26 | 73.47 | 5.14 | 6.05 |
| D | 262144 | 1,746.99 | 150.05 | 150.06 | 0.04 | 99.99 | 229.36 | 73.47 | 5.14 | 6.05 |

### 11 请求 Agent 与独立真实 Coding

Agent 由 9 个独立代码审查会话、首会话的 warm append 和压力后回访组成；沿用冻结的 `50011b124e` 175000 字符代码样本。两项独立 Coding 要求对实际 Rust 模块生成测试，记录可见输出，不执行生成代码。Agent 总时间为回放入口至返回（含逐请求状态采样）；另列 HTTP 请求时间。接受率＝accepted drafts ÷ proposed drafts，接受数每轮＝accepted drafts ÷ speculative rounds；括号内含校正 token 的引擎计数。真实 Decode 包含模型推理 tokens，避免只取可见代码字符推算。

**Coding 输出限制：**54 个独立 Coding 请求全部以 `finish_reason=length` 结束；每个产生 1533 reasoning tokens，但 **0 可见输出字符**。因此下表的 Coding Decode tok/s 实际是隐藏推理 tokens 的吞吐，不能代表生成/交付代码的速度，也不能据此宣称真实 Coding 任务产出已验收。Agent 11 请求回放的端到端时间和回访缓存指标独立有效；原配置不变。

| 总限额 | 组 | Agent 总 s | HTTP 合计 s | 输出 tokens | Agent Decode tok/s | 整体 hit % | 回访 hit % | 回访 TTFT ms | Agent draft 接受 % | draft / round（含校正） |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 200704 | A | 213.73 | 213.37 | 5,632.00 | 153.36 | 18.39 | 99.98 | 43.99 | 42.76 | 1.59（2.58） |
| 200704 | B | 207.61 | 207.27 | 5,632.00 | 152.53 | 9.32 | 0.32 | 17,021.47 | 42.39 | 1.58（2.58） |
| 200704 | C | 213.38 | 213.02 | 5,632.00 | 153.36 | 18.39 | 99.98 | 44.20 | 42.76 | 1.59（2.58） |
| 200704 | D | 190.59 | 190.24 | 5,632.00 | 152.60 | 18.39 | 99.98 | 44.06 | 42.44 | 1.58（2.58） |
| 266240 | A | 212.74 | 212.37 | 5,632.00 | 153.54 | 18.39 | 99.98 | 44.04 | 42.76 | 1.59（2.58） |
| 266240 | B | 210.48 | 210.12 | 5,632.00 | 149.03 | 9.32 | 0.32 | 17,224.27 | 41.70 | 1.50（2.49） |
| 266240 | C | 212.49 | 212.11 | 5,632.00 | 153.61 | 18.39 | 99.98 | 43.88 | 42.76 | 1.59（2.58） |
| 266240 | D | 190.49 | 190.13 | 5,632.00 | 152.47 | 18.39 | 99.98 | 44.06 | 42.44 | 1.58（2.58） |
| 196608 | A 原样生产 | 213.01 | 212.63 | 5,632.00 | 153.58 | 18.39 | 99.98 | 44.11 | 42.76 | 1.59（2.58） |

| 总限额 | 组 | Coding Decode tok/s（隐藏推理 tokens） | Coding 总 s | 输出 tokens | 可见输出字符 | Coding draft 接受 % | draft / round（含校正） |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 200704 | A | 219.90 | 17.67 | 3,072.00 | 0.00 | 52.15 | 2.65（3.64） |
| 200704 | B | 172.14 | 21.07 | 3,072.00 | 0.00 | 46.03 | 1.77（2.77） |
| 200704 | C | 220.14 | 17.65 | 3,072.00 | 0.00 | 52.15 | 2.65（3.64） |
| 200704 | D | 172.09 | 21.07 | 3,072.00 | 0.00 | 46.03 | 1.77（2.77） |
| 266240 | A | 220.16 | 17.63 | 3,072.00 | 0.00 | 52.15 | 2.65（3.64） |
| 266240 | B | 172.74 | 21.04 | 3,072.00 | 0.00 | 44.85 | 1.77（2.77） |
| 266240 | C | 220.15 | 17.62 | 3,072.00 | 0.00 | 52.15 | 2.65（3.64） |
| 266240 | D | 171.85 | 21.11 | 3,072.00 | 0.00 | 46.03 | 1.77（2.77） |
| 196608 | A 原样生产 | 220.16 | 17.64 | 3,072.00 | 0.00 | 52.15 | 2.65（3.64） |

### 显存利用：预留、实配、物理峰值

下表是三次独立真实工作负载（含 Agent 与 Coding）的每卡 50 ms NVML 采样，先各轮取峰值/低点，再取中位数。不是未采样瞬峰。页载荷按 `(usable+1) × 54912 B` 计；SWA/草稿 ring 与按 Chunk 线性增长的 scratch 根据实际解析 Chunk 与 buffer 形状推导；固定 GEMM workspace 始终 **256 MiB/卡**。余量和 used 不强行相加到物理满容量，NVML 还有 reserved。

| 总限额 | 组 | Chunk | Prefix slots | KV blocks | 峰值 used GPU0 / GPU1 MiB | 最低 free GPU0 / GPU1 MiB | 固定 workspace | Chunk scratch MiB | SWA / draft ring MiB | Global KV MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 200704 | A | 1024 | 8 | 32316 | 14650 / 14650 | 1495 / 1495 | 256.00 | 242.00 | 429.23 | 1,692.38 |
| 200704 | B | 4096 | 8 | 17641 | 14850 / 14850 | 1295 / 1295 | 256.00 | 968.02 | 611.76 | 923.88 |
| 200704 | C | 1024 | 8 | 50701 | 15638 / 15638 | 507 / 507 | 256.00 | 242.00 | 429.23 | 2,655.17 |
| 200704 | D | 4096 | 8 | 36027 | 15854 / 15854 | 291 / 291 | 256.00 | 968.02 | 611.76 | 1,886.72 |
| 266240 | A | 1024 | 8 | 31094 | 14662 / 14662 | 1483 / 1483 | 256.00 | 242.00 | 429.23 | 1,628.39 |
| 266240 | B | 3072 | 8 | 21819 | 14876 / 14876 | 1269 / 1269 | 256.00 | 726.01 | 550.92 | 1,142.67 |
| 266240 | C | 1024 | 8 | 49479 | 15650 / 15650 | 495 / 495 | 256.00 | 242.00 | 429.23 | 2,591.18 |
| 266240 | D | 4096 | 8 | 34804 | 15814 / 15814 | 331 / 331 | 256.00 | 968.02 | 611.76 | 1,822.67 |
| 196608 | A 原样生产 | 1024 | 8 | 32392 | 14646 / 14646 | 1499 / 1499 | 256.00 | 242.00 | 429.23 | 1,696.36 |

- **196608 tokens：**A→C Prefill **-0.22%**；C→D **+10.44%**；A→D **+10.19%**、Decode **+4.34%**、独立 Coding Decode **-21.74%**；Agent 从 **213.73 s** 到 **190.59 s**，节省 **23.13 s**。A→D 固定 workspace 增量 **0 MiB**，Chunk scratch **+726.01 MiB**、ring **+182.53 MiB**、Global KV **+194.34 MiB**。B→D 的 Global KV 改变 **+962.84 MiB**；若实际 Chunk 不同则不能把该差额归因于预算修复单项。
- **262144 tokens：**A→C Prefill **+0.06%**；C→D **+9.21%**；A→D **+9.28%**、Decode **-0.41%**、独立 Coding Decode **-21.94%**；Agent 从 **212.74 s** 到 **190.49 s**，节省 **22.25 s**。A→D 固定 workspace 增量 **0 MiB**，Chunk scratch **+726.01 MiB**、ring **+182.53 MiB**、Global KV **+194.29 MiB**。B→D 的 Global KV 改变 **+680.00 MiB**；若实际 Chunk 不同则不能把该差额归因于预算修复单项。

**本轮对照时暂留 192K，最终选择见文首。** 本夹具不需要超过 192K；D-256K 的 Agent 总时间 **190.49 s**、Coding Decode **171.85 tok/s**，D-192K 分别 **190.59 s / 172.09 tok/s**。本轮仅在需要更长输入时考虑 256K；本轮没有证明长时间生产负载的普遍净收益。

Planner 去掉的 **962.81 MiB/卡** 是从未真的分配给 NVFP4 LM head 的副本额度，不能直接当作某个 CUDA allocation 被释放。两级预算取最小值，切换 Chunk 同时改变真实 scratch、环和 KV 页的分配；不能把上述变化简单相加后宣称每个字节都来自该预留。

### 对比图

![prefill](results/phase2-perf-prefill.svg)
![decode](results/phase2-perf-decode.svg)
![ttft](results/phase2-perf-ttft.svg)
![agent](results/phase2-perf-agent.svg)
![vram](results/phase2-perf-vram.svg)


## 原始证据与补验状态

工作站日志位于任务的 Phase 2 run directory（`.1cat-bench/phase2-resume/`）。`*.command` 保留单项命令，`*.exit` 记录退出码，`*.gpu.csv` / `*.host.csv` 保留显存和主机采样。`pcie.dmon` 是设备级 RX/TX 采样，可能含权重加载及其他传输，不能作为精确 L2 bytes 计数。`pcie_window.py` 按请求时间窗口积分：Chunk 4096 关闭 HiCache 的回访两卡累计约 682 MB RX / 262 MB TX；8 GiB 分支约 742 MB RX / 1041 MB TX，没有明显回访加速。两组窗口采样约 19 秒/卡，8 GiB 的 TX 均值分别为 48.1、6.7 MB/s；这是粗粒度设备级流量，不证明所有增量均由缓存导致。`trace_summary.py` 从两个只读 Nsight SQLite 导出算子分类。下面的附录将单独标识重测失败、未安排和不适用项。

<!-- PHASE2_RUN_RESULTS -->

数据刷新：2026-12-25T13:23:10+10:00。批处理：done；API 验收：done (10-minute operator stop)。

### 标准冷输入、Graph 与 RAM 配额重测
- `cold_c4096_128_192`：退出码 0；max_ctx=200704 max_conc=1 prefill_chunk=4096 short_prompt_chunk=off prefix_cache=true；采样最低可用 1299 MiB/卡（取较低 GPU）。
  - 输入 131072、模板 0、缓存 0、输出 128 tokens；TTFT 59.987 s；prefill/decode 2185.0/240.3 tok/s。
  - 输入 196608、模板 0、缓存 0、输出 128 tokens；TTFT 101.540 s；prefill/decode 1936.3/218.7 tok/s。
- `fp16_c4096_128`：退出码 0；max_ctx=135168 max_conc=1 prefill_chunk=2048 short_prompt_chunk=off prefix_cache=true；采样最低可用 1393 MiB/卡（取较低 GPU）。
  - 输入 32768、模板 0、缓存 0、输出 128 tokens；TTFT 13.006 s；prefill/decode 2519.4/298.9 tok/s。
  - 输入 131072、模板 0、缓存 0、输出 128 tokens；TTFT 63.483 s；prefill/decode 2064.7/247.7 tok/s。
- `base_c4096`：退出码 0；max_ctx=266240 max_conc=1 prefill_chunk=4096 short_prompt_chunk=off prefix_cache=true；采样最低可用 1427 MiB/卡（取较低 GPU）。
  - 输入 32768、模板 0、缓存 0、输出 128 tokens；TTFT 11.960 s；prefill/decode 2739.8/81.3 tok/s。
  - 输入 131072、模板 0、缓存 0、输出 128 tokens；TTFT 59.509 s；prefill/decode 2202.6/76.6 tok/s。
  - 输入 196608、模板 0、缓存 0、输出 128 tokens；TTFT 101.077 s；prefill/decode 1945.1/72.9 tok/s。
  - 输入 262144、模板 0、缓存 0、输出 128 tokens；TTFT 150.442 s；prefill/decode 1742.5/70.4 tok/s。
- `graph_int8_32k`：退出码 0；max_ctx=135168 max_conc=1 prefill_chunk=1024 short_prompt_chunk=off prefix_cache=true；采样最低可用 2061 MiB/卡（取较低 GPU）。
  - 输入 32768、模板 0、缓存 0、输出 128 tokens；TTFT 14.007 s；prefill/decode 2339.5/300.7 tok/s。
- `warm_0g`：退出码 0；max_ctx=200704 max_conc=1 prefill_chunk=1024 short_prompt_chunk=off prefix_cache=true；采样最低可用 1511 MiB/卡（取较低 GPU）。
  - 输入 4096、模板 0、缓存 0、输出 128 tokens；TTFT 1.661 s；prefill/decode 2465.8/316.0 tok/s。
  - 输入 32768、模板 0、缓存 4208、输出 128 tokens；TTFT 12.323 s；prefill/decode 2317.5/282.4 tok/s。
  - 输入 65536、模板 0、缓存 32880、输出 128 tokens；TTFT 15.861 s；prefill/decode 2058.9/269.0 tok/s。
- `warm_2g`：退出码 0；max_ctx=200704 max_conc=1 prefill_chunk=1024 short_prompt_chunk=off prefix_cache=true；采样最低可用 1497 MiB/卡（取较低 GPU）。
  - 输入 4096、模板 0、缓存 0、输出 128 tokens；TTFT 1.664 s；prefill/decode 2461.3/316.2 tok/s。
  - 输入 32768、模板 0、缓存 4208、输出 128 tokens；TTFT 12.344 s；prefill/decode 2313.8/283.1 tok/s。
  - 输入 65536、模板 0、缓存 32880、输出 128 tokens；TTFT 15.854 s；prefill/decode 2059.7/267.0 tok/s。
- `warm_4g`：退出码 0；max_ctx=200704 max_conc=1 prefill_chunk=1024 short_prompt_chunk=off prefix_cache=true；采样最低可用 1497 MiB/卡（取较低 GPU）。
  - 输入 4096、模板 0、缓存 0、输出 128 tokens；TTFT 1.666 s；prefill/decode 2459.1/314.5 tok/s。
  - 输入 32768、模板 0、缓存 4208、输出 128 tokens；TTFT 12.356 s；prefill/decode 2311.5/284.4 tok/s。
  - 输入 65536、模板 0、缓存 32880、输出 128 tokens；TTFT 15.896 s；prefill/decode 2054.3/267.5 tok/s。
- `warm_8g`：退出码 0；max_ctx=200704 max_conc=1 prefill_chunk=1024 short_prompt_chunk=off prefix_cache=true；采样最低可用 1497 MiB/卡（取较低 GPU）。
  - 输入 4096、模板 0、缓存 0、输出 128 tokens；TTFT 1.667 s；prefill/decode 2457.7/313.5 tok/s。
  - 输入 32768、模板 0、缓存 4208、输出 128 tokens；TTFT 12.346 s；prefill/decode 2313.3/285.2 tok/s。
  - 输入 65536、模板 0、缓存 32880、输出 128 tokens；TTFT 15.859 s；prefill/decode 2059.2/268.6 tok/s。
- `warm_12g`：退出码 0；max_ctx=200704 max_conc=1 prefill_chunk=1024 short_prompt_chunk=off prefix_cache=true；采样最低可用 1497 MiB/卡（取较低 GPU）。
  - 输入 4096、模板 0、缓存 0、输出 128 tokens；TTFT 1.665 s；prefill/decode 2460.4/315.5 tok/s。
  - 输入 32768、模板 0、缓存 4208、输出 128 tokens；TTFT 12.333 s；prefill/decode 2315.7/282.4 tok/s。
  - 输入 65536、模板 0、缓存 32880、输出 128 tokens；TTFT 15.891 s；prefill/decode 2055.1/268.6 tok/s。
- `warm_16g`：退出码 0；max_ctx=200704 max_conc=1 prefill_chunk=1024 short_prompt_chunk=off prefix_cache=true；采样最低可用 1497 MiB/卡（取较低 GPU）。
  - 输入 4096、模板 0、缓存 0、输出 128 tokens；TTFT 1.670 s；prefill/decode 2452.0/315.2 tok/s。
  - 输入 32768、模板 0、缓存 4208、输出 128 tokens；TTFT 12.347 s；prefill/decode 2313.1/282.9 tok/s。
  - 输入 65536、模板 0、缓存 32880、输出 128 tokens；TTFT 15.852 s；prefill/decode 2060.0/267.0 tok/s。
- `warm_24g`：退出码 0；max_ctx=200704 max_conc=1 prefill_chunk=1024 short_prompt_chunk=off prefix_cache=true；采样最低可用 1495 MiB/卡（取较低 GPU）。
  - 输入 4096、模板 0、缓存 0、输出 128 tokens；TTFT 1.660 s；prefill/decode 2468.0/314.5 tok/s。
  - 输入 32768、模板 0、缓存 4208、输出 128 tokens；TTFT 12.344 s；prefill/decode 2313.6/284.0 tok/s。
  - 输入 65536、模板 0、缓存 32880、输出 128 tokens；TTFT 15.876 s；prefill/decode 2056.9/267.1 tok/s。
- `extended_393216_lowprefix`：退出码 1；未进入运行; Error: requested max_context=397312 exceeds maximum possible GPU KV capacity of 368672 tokens (pre-load hard ceiling; conservative pre-load estimate: 368672 tokens, 23042 blocks x 16 tokens; actual resident capacity is still verified after weight load). Lower --max-context to <= 368672, omit --max-context for auto, reduce --max-concurrency, increase --tp, or pass --no-strict to clamp after load。
- `extended_524288_lowprefix`：退出码 1；未进入运行; Error: requested max_context=528384 exceeds maximum possible GPU KV capacity of 375232 tokens (pre-load hard ceiling; conservative pre-load estimate: 375232 tokens, 23452 blocks x 16 tokens; actual resident capacity is still verified after weight load). Lower --max-context to <= 375232, omit --max-context for auto, reduce --max-concurrency, increase --tp, or pass --no-strict to clamp after load。

### 同模型 Native / NCCL 库可见性 A/B
- `native`：3/3 轮；32 Ki 中位 prefill 2337.5 tok/s，decode 294.9 tok/s，后端 `nvlink_p2p_fused_ar_rmsnorm`。
- `nccl`：3/3 轮；32 Ki 中位 prefill 2338.3 tok/s，decode 296.9 tok/s，后端 `nvlink_p2p_fused_ar_rmsnorm`。
两边若均为 Native，这是“库可见性” A/B，而非 NCCL 对 Native 的模型性能 A/B。

### Agent、质量与稳定性
- `base_auto`：结论 `0`；记录 11 次请求、5632 输出 tokens。 请求墙钟累计 214.01 s。 cold: 输入 44552 tokens、hit 0.0、TTFT 19.628604394 s、wall 23.23 s。 warm_append: 输入 44571 tokens、hit 0.9994、TTFT 0.034533758 s、wall 3.17 s。 revisit: 输入 44571 tokens、hit 0.9998、TTFT 0.0436997 s、wall 3.15 s。 回访 L2 state promotions/hits 增量 1/1，L2 KV 占用 0 B（非传输量）。
- `c4096_auto`：结论 `0`；记录 11 次请求、5632 输出 tokens。 请求墙钟累计 208.20 s。 cold: 输入 44552 tokens、hit 0.0、TTFT 17.175133476 s、wall 20.85 s。 warm_append: 输入 44571 tokens、hit 0.9994、TTFT 0.034513812 s、wall 3.13 s。 revisit: 输入 44571 tokens、hit 0.0032、TTFT 17.077636883 s、wall 20.22 s。 回访 L2 state promotions/hits 增量 0/0，L2 KV 占用 0 B（非传输量）。
- `c4096_zero`：结论 `0`；记录 11 次请求、5632 输出 tokens。 请求墙钟累计 208.04 s。 cold: 输入 44552 tokens、hit 0.0、TTFT 17.128609004 s、wall 20.80 s。 warm_append: 输入 44571 tokens、hit 0.9994、TTFT 0.034291303 s、wall 3.13 s。 revisit: 输入 44571 tokens、hit 0.0032、TTFT 17.068246462 s、wall 20.20 s。 回访 L2 state promotions/hits 增量 0/0，L2 KV 占用 0 B（非传输量）。
- `c4096_8g`：结论 `0`；记录 11 次请求、5632 输出 tokens。 请求墙钟累计 208.13 s。 cold: 输入 44552 tokens、hit 0.0、TTFT 17.156430819 s、wall 20.83 s。 warm_append: 输入 44571 tokens、hit 0.9994、TTFT 0.034594165 s、wall 3.13 s。 revisit: 输入 44571 tokens、hit 0.0032、TTFT 17.12810942 s、wall 20.26 s。 回访 L2 state promotions/hits 增量 0/0，L2 KV 占用 4293571360 B（非传输量）。
- `quality_c1024`：结论 `0`；记录 2 次请求、96 输出 tokens。 Needle 131072 tokens 命中=True、精确输入计数=True。 Needle 196608 tokens 命中=True、精确输入计数=True。
- `quality_c4096`：结论 `0`；记录 2 次请求、96 输出 tokens。 Needle 131072 tokens 命中=True、精确输入计数=True。 Needle 196608 tokens 命中=True、精确输入计数=True。
- `quality_256_c2048`：结论 `0`；记录 1 次请求、48 输出 tokens。 Needle 262144 tokens 命中=True、精确输入计数=True。
- `soak_c4096`：结论 `按 10 分钟目标主动停止`；记录 244 次请求、93696 输出 tokens。按更新后的 10 分钟目标主动停止；runner 的 stop/rc=1 是外部 SIGTERM 后的原始记录，服务退出码为 0。 完成 244 次，覆盖 602.1 s。 请求边界采样最低可用 1297 MiB（非连续峰值）。
- Chunk 1024 vs 4096（均 INT8 DFlash-2）greedy 输出 token-ID 一致：4/4。
- 10 分钟候选 soak：请求验收完成。不等于在 384–512 MiB 余量下通过。

<!-- END_PHASE2_RUN_RESULTS -->

## Coding 补验：可见代码与推理分开统计

四组各运行两道固定 Rust 任务，temperature=0、seed=42；标准题上限 8192、复杂题上限 16384。输入分别为 7054 和 2265 tokens。旧二进制用 Chunk 1024，修复版用 Chunk 4096；每格一次，192K 与 256K 是总上下文配置，并非这些短任务实际输入长度。所有请求均 `finish_reason=stop`，产生可见内容；无须扩展至 32768。

| 配置 | 题 | 推理 / 可见 / 总输出 tokens | 推理 / 可见 / 总 TPS | TTFT / 首次可见 / 总耗时 s | 隔离编译与测试 |
|---|---:|---:|---:|---:|---|
| 原版 192K | 1 | 3537 / 171 / 3721 | 182.68 / 289.21 / 186.37 | 2.93 / 22.30 / 22.89 | 通过 |
| 原版 192K | 2 | 7229 / 1509 / 8748 | 179.41 / 299.02 / 192.83 | 0.98 / 41.30 / 46.34 | 编译失败 E0689 |
| 修复 192K | 1 | 3684 / 202 / 3895 | 181.64 / 397.39 / 187.09 | 2.53 / 22.84 / 23.35 | 通过 |
| 修复 192K | 2 | 6869 / 2145 / 9023 | 169.96 / 272.72 / 186.78 | 0.82 / 41.26 / 49.12 | 通过 |
| 原版 256K | 1 | 3537 / 171 / 3721 | 182.11 / 288.29 / 185.79 | 2.94 / 22.37 / 22.96 | 通过 |
| 原版 256K | 2 | 7229 / 1509 / 8748 | 179.02 / 298.35 / 192.40 | 0.98 / 41.39 / 46.44 | 编译失败 E0689 |
| 修复 256K | 1 | 3684 / 202 / 3895 | 181.47 / 396.76 / 186.92 | 2.54 / 22.86 / 23.37 | 通过 |
| 修复 256K | 2 | 6869 / 2145 / 9023 | 169.87 / 272.44 / 186.66 | 0.82 / 41.28 / 49.15 | 通过 |

TPS 按对应输出段首尾事件计算；可见 token 数对提取后的文本重新分词，和服务端总 token 数不必相加相等，后者包含边界 token。首 token 和首个非空可见内容按客户端流式接收时间计。旧复杂题的代码实际存在，但整数类型不明确导致编译失败；题目不保证评测全部语义。前述 1536 token Coding 测试未输出可见代码，其 decode TPS 仅反映隐藏推理，不代表代码交付速度。

服务日志确认 Muse-Glimmer 模板和解析器；探针流式与非流式可见内容相同、无标记泄漏，真实生成中先出现 `<|eom|>`（200007），以 `<|eot|>`（200008）结束；模型 EOS 配置包含 200001 与 200008。`enable_thinking` 两种设置的探针模板尾部相同，不能据此宣称该参数改变了模板。现有针对该模型的 serve 单测 9 项通过；这不证明所有 Harmony 边界均已覆盖。

## 修复版多会话缓存压力补验

192K 和 256K 均按相同顺序提交十个不同的 63000-token 会话（并发数 1），期间回访第一个及最后一个会话。两档 441K、567K、630K 累计工作集回访均命中 62992/63000 tokens，生成 token-ID 与首次运行一致。192K 回访墙钟分别 0.105 / 0.107 / 0.089 s，256K 为 0.106 / 0.107 / 0.087 s；这些是整个短请求的客户端墙钟，不是 TTFT。两档各有 25 次状态槽驱逐、2 次 L2 state 命中。首个冷请求墙钟 25.297 / 25.282 s。累计输入不是实测同时驻留的 KV 数量，也不证明并发吞吐或无限容量。此测例两档无明显差别，选择更长上下文的 256K 作为试运行候选；保留 192K 和第一阶段回退配置。

最终候选 256K 的稳定性 soak 首次运行在 502.42 s 后被过严的“模型进程任意 swap 即停止”检查中断（193 请求、82181 输出 tokens）；当时其它主机保护条件未越界。重启后的修正验收保留 ≥8 GiB 主机可用内存、≥256 MiB/卡显存、250 W 功率和 <85°C 温度保护，把进程 swap 作为观测项而非单独停止条件。修正验收连续运行 **601.94 s**，完成 **237 请求、100843 输出 tokens、0 个失败**；所有响应均有可见内容并以 stop 结束。服务进程全程未观察到 swap。两卡各采集 5989 个约 100 ms 间隔样本，最低可用显存均为 **329 MiB**、采样功率均为 **250 W**，最高温度分别 **60/57°C**。这证明该 256K 配置在本负载和本主机条件下通过了十分钟输出稳定性测试；不外推至更低显存余量、并发请求或其他负载。

## 256K 服务补验：192K 追加到 256K，再连续生成五分钟

同一进程 PID `1459059`，代码 `90be045d8d`，release SHA-256 `d46371bdb1bff6ca87ee47f72a99dd637f7e3893410c09d1df32bab945a75a3c`。保持 TP2、DFlash-2 动态 K≤7、Chunk 4096、总上限 266240、并发 1、每卡限功率 250 W。使用固定 Rust 源码 token ID 前缀，temperature=0、seed=42、ignore_eos。两次输入均经 usage 校验，各生成 1024 tokens。

| 实际输入 | 命中 / 新算 tokens | Prefill 秒 / 新算 tok/s | TTFT 秒 | Decode 秒 / tok/s | Draft 接受 / 提议 | 验证轮数 | 生成 tokens/轮 | 平均 ms/轮 |
|---|---|---|---|---|---|---|---|---|
| 196608 | 0 / 196608 | 101.065 / 1945.37 | 101.071 | 7.232 / 141.46 | 666 / 1460（45.62%） | 356 | 2.87 | 20.31 |
| 262144 | 196592 / 65552 | 48.842 / 1342.11 | 48.849 | 5.189 / 197.15 | 817 / 1355（60.30%） | 205 | 4.99 | 25.31 |

追加的 65536 tokens 保持原输入逐 ID 一致。服务端复用原前缀的 99.992%，占新输入 74.994%，额外重算 16 tokens。Prefill 和 Decode 秒取单请求服务计数器差，TTFT 取客户端首个 token ID。Decode TPS = 1023 / Decode 秒。每轮生成量含校正 token，取 `accepted_tokens / rounds`（两次均有 1022 个投机轮输出、1 次常规解码、1 个首 token）。每轮耗时用 Decode 总时间除以验证轮数推算，包含常规步开销，未单独测量每次 GPU 验证耗时。

对照上文 D 组 128-token 历史中位数，192K 从 179.88 降到 141.46 tok/s（−21.36%），256K 从 229.36 降到 197.15 tok/s（−14.04%）。接受率分别下降 10.73、13.17 个百分点。本轮 256K 每轮平均多产出约 74%，平均耗时增加约 25%，完成同样长度少用 151 轮，实测 Decode 快 39.4%。动态 K=7 的轮数占比分别为 109/356 与 185/205。接受率和动态草稿宽度共同解释了本轮速度差。每档仅一次，输入尾部、输出长度与缓存条件影响比较，无法单独归因于 KV 或引擎缺陷。

### 262144-token 串行稳定性

从追加请求结束后开始计时，300 秒内连续发起请求并等最后一条完成。**302.30 秒内 75/75 成功**，每次服务端确认输入 262144、输出 512，合计 38400 输出 tokens。含 Prefill、传输和采样的吞吐 127.02 tok/s，按各次首 token 后输出数与 Decode 时间汇总为 207.57 tok/s。首个请求命中 196656 tokens，耗时 51.21 秒；其余 74 次命中 261136（99.62%），全组耗时中位数 3.35 秒。每次仅替换倒数第 1000 个输入 token，全部以 length 结束。成功判据为流正常结束且输入输出计数准确，未评估代码质量。

独立采样器记录稳定窗口内 621 组双卡及主机数据，约 0.5 秒一次。两卡各用 15810–15816 MiB，最低剩余 329 MiB；平均功耗 235.92 / 235.54 W，瞬时读数最高 286.58 / 301.08 W，功率上限始终 250 W，最高温度均 53°C。主机 RAM（总量减可用）12.45–17.00 GiB，系统 Swap 已用 5.70–8.14 GiB，服务 RSS 1.28–4.18 GiB，进程 Swap 0.51–1.36 GiB。内存和 Swap 仅作观测。原始数据在 `$HOME/models/.1cat-bench/phase2-resume/supplemental-v1/` 的 `requests.jsonl`、`prompt-hashes.json` 和 `resources.jsonl`。
