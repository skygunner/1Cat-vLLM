# cache_salt 验证记录

2026-12-29，隔离开发分支 `feat/request-cache-salt`。使用合成输入与独立的回环地址实例。未接入 Trident，未上传榜单、推送、发布或部署。参见 [API、路径和回退](../cache-salt.md)、[逐请求 CSV](cache-salt.csv)、[测试脚本](../../../deploy/dual-v100-glimmer/check-cache-salt.mjs)。

## 版本和硬件

| CSV 标识 | 源码版本 | 范围 | onecat 二进制 SHA-256 |
|---|---|---|---|
| base | `d91d355a98df` | 修改前，和分支起点 `aa38e3c02585` 的 `crates/`、`csrc/` 完全一致 | `067bff52893faea7aa1ec7f33b39a6dd376b88b81b95b2d8fcc1b89f0892a6a0` |
| bench | `c541c1c13170` | 首版隔离实现，长上下文对照 | `4b3628bc65c5bfa38dcb4dcc8838dec9e8e6a44020cd1f12006ea768e20abbc5` |
| plain、spec1、spec1b、spec2、spec192 | `eba207315ee8` | 含路由、PD 混用保护、阶段计量及 DP 计数修订 | `c56b96f3f4279a5c09f7ce1872df4336eced66f390baec02fecfbd6afbf87b06` |

共用 SM70 后端 SHA-256 为 `f050f49552013e93e0b169a1ac5325201b7a9def240b018cd5c722b5d995bc33`。未修改内核、模型权重或模型打包产物。长测和最终构建分开报告，最终版本没有重跑所有长测。

- 两张 Tesla V100 SXM2 16 GB，250 W/卡，TP2，Muse-Glimmer 1.5 30B NVFP4，INT8 KV，动态 DFlash2 K≤7，4096 分块，前缀槽 8，阈值 1537，未启用 CUDA Graph 和视觉塔。长测 `max_context=262144`、`max_concurrency=1`、`gpu_memory_util=0.96`。两版实测驻留容量均为 47,424 页 × 16 token。
- 固定 `temperature=0`、`seed=42`、`max_tokens=32`，默认 high 和思考预算 8192。相同长度的消息和渲染后 token ID 摘要一致。98.44 Ki token 取最接近整数 100,802。最大输入留出 32 个输出，合计 262,144。每次用独立随机 16 字节小写十六进制字符串，重测仅复用本组值。
- A、B 为修改前后不带 salt 的对照。实例已预热，每个长度首测一次，随后连续重测五次。首测共用 144 个公共 token，不能当成零命中。C、D 为每种长度分别五个新组，每组首次一次、同组立即重测一次。不同长度或实例中的相同组号不表示相同 salt。矩阵标签 A/B/C 与性能组名分开解释。
- 从独立的 `/tokenize` 响应计算输入 ID 摘要。请求分别核对用量、计时、速率公式、别名和前后 `/v1/telemetry` 计数差。并发时只核对整批增量。调度器测试另查位置向量、页转移、状态恢复与实际传给计算步骤的 token 数。计时为引擎阶段墙钟，TTFT 含队列，单位 ms。所有速率单位为 token/s。

## 修改前后不带 salt

| 输入 | 首测实际计算 | A 首测 Prefill | B 首测 Prefill | 变化 | A/B 热测 Prefill 中位 ms | A/B 热测 Decode 中位 |
|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 880 | 2,472.30 | 2,398.00 | −3.01% | 17.80 / 17.88 | 463.35 / 463.10 |
| 32,768 | 32,624 | 2,753.19 | 2,736.08 | −0.62% | 19.72 / 19.90 | 241.42 / 240.48 |
| 100,802 | 100,658 | 2,361.79 | 2,349.30 | −0.53% | 14.94 / 15.01 | 188.60 / 188.23 |
| 131,072 | 130,928 | 2,221.38 | 2,211.10 | −0.46% | 22.61 / 23.23 | 205.06 / 203.90 |
| 262,112 | 261,968 | 1,768.41 | 1,763.60 | −0.27% | 25.77 / 26.16 | 176.24 / 175.39 |

32K 至最大长度首测差值在 0.27% 到 0.62% 之间。1K 首测相差约 11 ms。两次进程的预热顺序和采样负载不同，首测每长度只有一个样本，不足以推断统计显著性。重测仅需计算 2 或 16 个 token，故以毫秒对比，不能用尾块的瞬时速率代表完整 Prefill。

## 独立空间与同组重测

| 输入 | C 新组 Prefill 中位数 [最小, 最大] | C TTFT 中位 ms | D 复用 | D 计算 | D Prefill 中位 ms | C/D Decode 中位 |
|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 2,648.17 [2,639.21, 2,659.65] | 386.70 | 1,008 | 16 | 29.59 | 437.41 / 447.34 |
| 32,768 | 2,718.19 [2,715.69, 2,719.78] | 12,055.37 | 32,752 | 16 | 26.39 | 267.72 / 276.39 |
| 100,802 | 2,337.92 [2,336.19, 2,338.72] | 43,117.01 | 100,800 | 2 | 20.57 | 180.94 / 185.91 |
| 131,072 | 2,202.59 [2,202.04, 2,203.60] | 59,510.07 | 131,056 | 16 | 28.91 | 195.78 / 202.21 |
| 262,112 | 1,759.69 [1,758.90, 1,761.78] | 148,955.37 | 262,096 | 16 | 26.94 | 170.45 / 175.16 |

25 个新组首测全为零命中，25 次同组重测均命中。每个新组仅紧接着重测一次，和 A/B 中接连五次命中的状态不同。新组压入相同容量的缓存，会增加正常的槽位与页面替换。比如 1K 配对重测耗时 19.21 至 35.36 ms，高于连续复用同一前缀的中位数。不能把 C/D 与 A/B 的差额全部归因于 salt 的计算。

## 验证缓存匹配的证据

下表是相同的 1,024 token 输入，JSON 与带最终 usage 的 SSE 交替。旧引擎没有声明此能力，传入字段被忽略。受控热身后首行复用模板的 144 个 token。每行修改后实际计算数还匹配 `prompt_tokens_total` 的独立差分。

| 顺序 | 范围 | 协议 | 旧引擎命中 | bench 命中 | bench 计算 |
|---:|---|---|---:|---:|---:|
| 1 | 无 | JSON | 144 | 144 | 880 |
| 2 | A | SSE | 1,008 | 0 | 1,024 |
| 3 | A | JSON | 1,008 | 1,008 | 16 |
| 4 | B | SSE | 1,008 | 0 | 1,024 |
| 5 | B | JSON | 1,008 | 1,008 | 16 |
| 6 | A | SSE | 1,008 | 1,008 | 16 |
| 7 | C | JSON | 1,008 | 0 | 1,024 |
| 8 | 无 | SSE | 1,008 | 1,008 | 16 |

同 A 换内容后实际命中 0，另一个 D 组显式将思考预算调为 8，SSE 首测命中 0，JSON 重测命中 1,008，两次均报告预算 8 并有推测草稿。模型用量和 `timings` 分帧到达时分别读取，避免把尾帧没有的字段当零。

## 工作区回归与边界

全工作区 1,589 项通过，0 失败，28 项忽略。重点覆盖错误输入和脱敏、同范围复用、不同范围拒绝、未传值、LoRA 代次、后继 token 键、稀疏状态恢复、Mini-PD、DP 主机层回迁、路由亲和、跨节点帧版本、抢占后初始统计、取消和淘汰。8 页小池合成测试连续调度 258 次，含周期取消，最后回访首个已淘汰的范围仍从位置 0 开始。跨范围断言同时检查了未恢复旧 GDN 状态、未发生旧 L2 页迁入。

多机 PD/RDMA、跨节点 DP 迁移、独立 NVMe L3、真实 LoRA 热换和图像请求没有在本机多集群或实模条件下重测。相关路径的证据是源码检查与适用的调度器、编解码器和状态恢复测试。没有完成跨平台联调或长期泄漏压力测试，未用本次短合成输入推断正式评测准确率。

## 最终构建的实机检查

### 普通解码和异常输入

`plain` 取 `MTP=0 CTX=32768 CONC=1`，启动计划确认 Spec 关闭。以下行为由直接 HTTP 请求和引擎全局计数共同验证。

- `null`、数字、布尔、数组、对象、空串、纯空白、257 字节、两个名称冲突共 9 个请求全部 HTTP 400，返回体包含参数名，不含原值，累计 Prefill 无增长。256 字节混合 UTF-8 和 32 字符随机串均成功，别名可复用主名的缓存。抽查本进程日志和遥测未发现哨兵原值。
- 在空实例依次请求盐 E、无盐、别名 E、盐 F，命中为 0、0、1,008、0。E、无盐和 F 冷请求的 32 个生成 token 摘要均为 `5a799fc1d323de42`。打开 `return_token_ids` 只供本地核对，原始 ID 未保存。
- 另一组 SSE 读到首包后客户端主动取消，等待 HTTP 与引擎运行数归零。随后新组 G 命中 0，旧组 F 仍命中 1,008。被中断的请求没有终帧，不填写完成用量。普通解码下再次通过交错、改写和预算 8 的矩阵。
- `spec1` 上实际运行 [curl 示例](../cache-salt.md)，三次输入均为 665，分别复用 0、656、0，计算 665、9、665。此示例只收集 HTTP 字段。

### 连续创建作用域与正常淘汰

在同一普通解码实例中，固定输入 512、生成上限 1，连续试 257 个不同随机值。257 次均为全量计算。第 0、32、64、96、128、160、192、224、256 组之后，全局空闲页均为 61,627 / 61,658。首组回访已被淘汰，命中 0，再次重复命中 496。此实例启用了原有的按需分配主机状态层，每卡上限 47 槽。进程 RSS 在前 32 组由约 2,899 MiB 增至 3,831 MiB，最后 32 组约 3,828 MiB。第 32 组后双卡已用显存采样稳定在 15,570 / 15,546 MiB。该观察能排除本次窗口内持续线性增长，不能证明长期零泄漏。

### 32K 的额外对照

长测中 144 token 公共前缀命中时提出 49 个草稿 token，独立冷请求提出 42 个，解码速度随之不同。为了避免错误归因，在最终版本请求相同输入并记录 32 个输出 ID 的摘要。第一轮 `contrast` 先用 1K 预热 W，再测 32K。W 未命中，测试对 W 有公共块的预期失败。对应的 5 条测量完整保留。仅有公共文本不保证存在可恢复的状态检查点。A、无盐、B、W 四次实际冷请求都提出 42 个草稿，输出摘要均为 `b10dac004ec968ab`。

在另一个全新实例 `spec1b` 运行脚本的 `contrast` 模式。输入完全相同，A、无盐、B 都从空前缀开始。W 在 32K 前单独使用同一 W 短问候预热，153 token 短问候与主输入共享 144 token。随后按 A、无盐、B、W 的顺序交错重复五轮。

| 范围 | 首次命中 | 首次实际计算 | 首次 Prefill | 每次提出草稿数 | 后五次每次命中 |
|---|---:|---:|---:|---:|---:|
| A | 0 | 32,768 | 2,736 | 42 | 32,752 |
| 无 | 0 | 32,768 | 2,732 | 42 | 32,752 |
| B | 0 | 32,768 | 2,733 | 42 | 32,752 |
| W | 144 | 32,624 | 2,723 | 49 | 32,752 |

24 次 32K 生成摘要完全相同。改变实际复用的前缀会改变分块、数值路径或草稿工作量。本例只观测到草稿工作量不同，无法仅凭该现象归因于某个数值算子，也不能把 Decode 差额当成 salt 带来的加速。

### 两个调度槽和生产参数

`spec2` 按 `p13-c2-256k` 使用 `MTP=7 CTX=262144 CONC=2`。两个请求同时提交，一个 JSON、一个 SSE，输入都是 4,096、输出都是 512，都实际走了 DFlash2。观察到 `running_reqs=2`、`inflight=2`，并发组两条的命中都是 0，整批引擎计算增量 8,192、命中增量 0。各自回访命中 4,080。额外用一个新组测试 `n=2`，JSON 与 SSE 的输入均为 4,096，分别命中 0 和 4,080，各返回两条候选共 64 个输出，没有填入无法单独归属的阶段耗时。

`spec192` 使用仓库登记的 `phase2-prefill-192k` 计算配置，`MTP=7 CTX=196608 CONC=1`。独立回环实例通过 1K 交错矩阵和五组新范围及重测。SSE 不带 `stream_options` 时另测两次 665 token 输入，命中 0 和 656，实际计算 665 和 9，两次均无 usage，均只有一帧 timings。

CSV 按测试组整理，共 485 条有单请求计时及用量的记录。其中 480 条独立串行请求的全局计算增量、命中增量均与本次响应相符。另有两条并发请求只记录单次响应，三条 curl 示例未采集全局差分。非法请求、取消、多候选和未请求 usage 的额外协议检查在正文列出。组代号仅在同一实例与对应实验中有意义，`pairs` 内另按输入长度区分。`scope=none` 表示未传 salt。`run=red` 中旧引擎忽略了传入的值。

## 复验

在仓库根目录运行。使用已经构建好的匹配 SM70 CUDA 库，设置 `ONECAT_SM70_LIB_DIR` 和运行时库搜索路径。以下检查无需占用模型的 GPU 实例。已完成全工作区测试、格式、Clippy、源文件和可执行文件检查以及发布模式 CLI 构建。未修改 CUDA，未重建算子库，未运行全套 CTest 和 PTX 审计。

```bash
cargo fmt --manifest-path crates/Cargo.toml --all -- --check
CUDA_VISIBLE_DEVICES='' cargo test --manifest-path crates/Cargo.toml --workspace --locked --no-fail-fast
CUDA_VISIBLE_DEVICES='' cargo clippy --manifest-path crates/Cargo.toml --locked --workspace --all-targets -- -D warnings
cargo build --manifest-path crates/Cargo.toml --locked --release -p onecat-cli
bash tools/v2/check_v2_hygiene.sh --check-source .
bash tools/v2/check_v2_hygiene.sh --check-elf crates/target/release
shellcheck -s bash --severity=error tools/v2/*.sh
node --check deploy/dual-v100-glimmer/check-cache-salt.mjs
```

检查 GPU 和端口空闲后，在单独终端启动所需版本。设置 `MODEL_DIR`、`PACK_DIR` 指向同一模型和兼容的已打包目录。两个终端使用相同的临时 `ONECAT_API_KEY`。测试脚本仅访问本机，不修改服务配置。每个实例结束后在它自己的终端按 Ctrl-C 停止。

```bash
export CUDA_VISIBLE_DEVICES=0,1 ONECAT_VISION=0 ONECAT_PARTS_MIN=1537 ONECAT_GLIMMER_PREFIX_SLOTS=8
export ONECAT_BACKEND_LIB="$ONECAT_SM70_LIB_DIR/lib1cat_sm70.so"
"${BIN:-crates/target/release/onecat}" serve --model "$MODEL_DIR" --pack-dir "$PACK_DIR" \
  --tp 2 --mtp-steps "${MTP:-7}" --max-context "${CTX:-262144}" --max-concurrency "${CONC:-1}" \
  --prefill-chunk 4096 --gpu-memory-util 0.96 --kv-codec int8 --no-cudagraph \
  --host 127.0.0.1 --port 18973 --served-name salt-test --default-max-tokens 32768 \
  --default-thinking-budget 8192 \
  --default-chat-template-kwargs '{"enable_thinking":true,"reasoning_effort":"high"}'
```

在另一终端用 Node 22+ 运行相应组。`edges` 和 `contrast` 各自需要全新实例，因为它们还断言不带 salt 的首次请求零命中。`matrix`、`pairs` 可以直接用现有隔离实例。`parallel` 要求两个实际调度槽。`churn` 允许原条目被正常淘汰，会检查回访后的下一次重复命中。`SERVER_LOG` 可指定该实例的日志进行随机哨兵扫描。

```bash
export BASE_URL=http://127.0.0.1:18973 MODEL=salt-test
probe=deploy/dual-v100-glimmer/check-cache-salt.mjs
out=$(mktemp -d)
# 每个命令向自己的文件追加脱敏测量行
node "$probe" matrix "$out/matrix.jsonl"
node "$probe" pairs "$out/short.jsonl" 1024
```

长测控制组在开始前各发一个无 salt 的短问候，保证模板已预热。按以下顺序分实例运行，勿在同一进程间切换二进制。全矩阵耗时明显长于短测。

```bash
sizes=(1024 32768 100802 131072 262112)
# base
node "$probe" before "$out/before.jsonl" "${sizes[@]}"
node "$probe" red "$out/red.jsonl"
# bench
node "$probe" matrix "$out/matrix.jsonl"
node "$probe" after "$out/after.jsonl" "${sizes[@]}"
node "$probe" pairs "$out/pairs.jsonl" "${sizes[@]}"
# 最终版本，各实例独立启动
# spec1b
node "$probe" contrast "$out/recheck.jsonl"
# plain
node "$probe" edges "$out/edges.jsonl"
node "$probe" matrix "$out/ordinary.jsonl"
node "$probe" churn "$out/churn.jsonl"
# spec2
node "$probe" parallel "$out/parallel.jsonl"
node "$probe" matrix "$out/final.jsonl"
# spec192
node "$probe" matrix "$out/profile.jsonl"
node "$probe" pairs "$out/profilerepeat.jsonl" 1024
```

系统资源由独立观察进程约每 0.23 秒读取一次 `nvidia-smi --query-gpu=memory.used` 和进程 `VmRSS`。CSV 中取落在本次请求时间窗内的样本最大值，口径为每卡总已用 MiB，不能排除两个采样点之间的瞬时峰值。旧版本没有同口径采样，短请求也可能没有落入样本。空白表示未知或不适用。输入和可选的生成结果只保留 token ID 数组的 SHA-256 前 16 个十六进制字符。生产日志、密钥和原始 salt 均不纳入结果。
