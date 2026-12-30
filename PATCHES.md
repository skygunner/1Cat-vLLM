# 1CatRT 补丁台账

由 `bash tools/fork/forkctl.sh render` 生成，编辑 [源清单](docs/fork/patches.tsv)。[维护流程](docs/fork/README.md) · [生产回执](docs/fork/production.json)

完整集成基线 `52387981e00a6bc56c6c2be0b5b3ed14a910f4b5`。生产 `dual-v100-glimmer-p13.4`，构建 `a5a87869d4334bf69de0891bbfeecfa6413d9a47`。状态描述本地职责，PR 合并后仍须复评。

| ID | 状态 | 本地职责 | 关联 PR | 复评重点 | 回归 |
|---|---|---|---|---|---|
| tp-overlap | active | 双段传输及按行分工（外部贡献） | [#2204](https://github.com/1CatAI/1CatRT/pull/2204) | 上游通用异步集合通信尚未接入 Glimmer，两条路径共存，保留按行交换和中止清理 | test_row_copies，连续前缀、跨段与短尾 TP2 |
| glimmer-budget | paused | 按布局预留 LM head 和 INT8 草稿副本 | [#2236](https://github.com/1CatAI/1CatRT/pull/2236) [#2239](https://github.com/1CatAI/1CatRT/pull/2239) | 采用 #2239 的实测分配与 manifest 识别，停用旧手算预留。纯 main 未能启动，仍需满长验证 | 原 200704 与 266240 启动、8 槽、缓存和长输入 |
| keep-dequant | active | 两段共享 Gate/Up、Down 解量化 |  | 通用缓存接口与 Glimmer 保留权重路径并存，后者还利用激活缓冲空间 | test_gemm_moe_norm，workspace 不足、双段数值和耗时 |
| d128-global | active | SM70 全局 INT8 D128、warp vote 与动态分片 | [#2261](https://github.com/1CatAI/1CatRT/pull/2261) | 目标未含 #2261，保留长度边界、零工作区回退及长 KV 校验 | test_prefill_d128、longkv、1792×65536、4096×192K/256K 和单字节边界 |
| swa-edit | paused | 编辑后缀时额外 SWA 快照 | [#2260](https://github.com/1CatAI/1CatRT/pull/2260) | 采用 #2260。对照加 #2379 后通过编辑回归，纯 main 受编译阻塞。长命中另见 swa-long-hit | tail_snapshot_tests，短改写与长命中后改写 |
| deploy-profiles | local | 双卡生产配置、认证、GPU 校验、C1/C2/C4 |  | 保留默认 C1 192K；区分试用包、旧 C1 1024 回退和 256K 可选配置 | test-config.sh、GPU UUID 顺序、NVLink、IPv6、无密钥拒绝 |
| budget-api | shrunk | 多段 Harmony 共用思考预算与服务默认值 | [#2278](https://github.com/1CatAI/1CatRT/pull/2278) | 采用 #2278 的计数机制，保留默认预算、显式关闭优先级与 Responses 用量 | 多轮、推测验证、0 预算、流式与非流式 |
| hardened | active | 非回环强制密钥、最小探测、Hardened 空 401 和构建指纹 | [#2437](https://github.com/1CatAI/1CatRT/pull/2437) | 监听校验先于后端初始化，保持 CORS、路由心跳及监控兼容。按进程缓存实际文件摘要 | 八种启动组合、鉴权与预检、休眠唤醒、浏览器 SSE、程序和加载库独立核验 |
| telemetry | active | 发现接口、计时字段及前台速率 | [#2394](https://github.com/1CatAI/1CatRT/pull/2394) [#2436](https://github.com/1CatAI/1CatRT/pull/2436) | #2394 涉及模型发现与只读探测，#2436 在此基础上提供已鉴权的构建指纹。保留实测阶段计时，缺测省略，DP 按分块计算，PD 传递预填充耗时。名称另见 tarnik | models、timings、空闲状态、SSE、抢占重入、实际新增 token |
| cache-salt | active | Chat 请求级 KV 缓存隔离和按模型能力声明 |  | 按原有块链隔离，复核路由、状态快照和分层缓存，旧 PD 节点须拒绝带 salt 的新帧 | 新组零命中、交错重测、普通与推测解码、双并发、取消、淘汰 |
| tiered-kv | shrunk | 热区分区内读写与 scale stride | [#2331](https://github.com/1CatAI/1CatRT/pull/2331) | 采用 #2331 的热区边界。保留每 token 完整浮点 scale 校验及 32 字节负例 | test_tiered_kv，满池、溢出与错误 stride |
| gpu-gates | active | SM70 跳过缺卡测试、传递失败、PCI 设备对应 |  | 保留 PCI 对应及失败传递。新四卡路径缺卡时以 77 标记跳过 | 双卡跳过四卡用例、注入构建失败、反序 UUID |
| responses | active | Responses 和 Chat 的推理、阶段、截断与 usage |  | 保留阶段与预算输出，合入上游命名空间和工具优先的 JSON 验证，Realtime 不转发阶段标记 | Harmony、隐式推理、截断头、JSON、工具、流式终止与 usage |
| router-deadline | paused | DP 和 PD 的 503 响应体共享截止时间 | [#2332](https://github.com/1CatAI/1CatRT/pull/2332) | 采用 #2332 的 DP 与 PD 联合挂起测试，对照加 #2379 后通过，待纯 main 复核 | 503 返回头后挂起、504、正常流式响应 |
| parallel-plan | active | 拒绝重复设备和不支持的拓扑 |  | 保留同一 TP 组重复设备和非法拓扑拒绝，跨阶段设备规则不变 | 重复设备、非法并行组合、合法 TP2 |
| http-port | local | 服务、路由及容器示例统一默认端口 |  | 核对默认值、显式覆盖以及 #2364 的端口预占 | serve 和 router 的 CLI 与示例一致性 |
| greedy-softcap | active | 稠密 FP16 取整、保留 QPN 认证、避免 replay 重复 softcap | [#2359](https://github.com/1CatAI/1CatRT/pull/2359) [#2341](https://github.com/1CatAI/1CatRT/pull/2341) | #2359 尚未合入，保留稠密头单次 softcap 及 QPN 认证 | 模型路由单测、同序逐 token 与 logprobs、graph 与 eager、QPN 独立实机 |
| prefix-parity | local | 推测回退、前缀命中和数值对照 |  | 上游快照及缓存路径变化时更新夹具 | 跨页拒绝、相同 hit 的不同历史、同 ID 和 top logprobs |
| tp-threshold | local | 双段预填默认从 1537 行启用 |  | 检查上游新的分段入口是否仍消费该阈值 | 1025、1536、1537 和 4096 行；同前缀跨历史 |
| capacity-preflight | active | 允许打包后实际容量裁定原始权重估算 |  | 检查 #2239 的预估和最终严格拒绝语义 | 原始与已打包启动、最终页数、真实不足时拒绝 |
| swa-long-hit | active | P13 保留前一页与前一 chunk 的编辑恢复点 |  | 与 #2260 分开复评保留终点、距离和槽位压力 | 长命中后编辑、精确重复、紧池及跨 chunk |
| short-batch | active | 2 至 4 序列、9 至 32 行等长 INT8 请求逐序列分派 |  | 防止同步 #2261 时覆盖 P13 分支 | 8/9/32/33 行、ragged、SWA、C2/C4、单并发回退 |
| audit-dec30 | active | 审计整改、遥测、启动检查和验收基线 |  | 复评 15 项整改及 Glimmer 回放命中边界 | 工作区测试、启动负例、前缀回放和遥测 |
| verify-clocks | active | 本地基准严格检查时钟，HTTP 低频告警 |  | 保留功率、ECC、活跃样本及温度记录 | 双 V100 基准、HTTP 和 Prefix |
| verify-prefix | active | 按分块边界校验前缀，复查延迟归还的 KV 块 |  | 保留同分块精度及完整 QA ID 检查，算术题仍有分叉 | 分块上限 1024 与 4096、延迟归还与持续占用、冷暖回放 |
| evidence | history | 文档、验证资料和试用记录 |  | 保留测量条件与时间边界，核对 ABI 与命令有效性 | 文档链接、无私有材料、历史结果不作当前通过证据 |
| integration | history | 通信、显存与上游 main 历史整合 |  | 保留两次整合的父链，见 docs/fork/evidence/tarnik-1.md | 上游祖先与变更覆盖 |
| pp2-init | active | 补齐 PP=2 调度初始化 | [#2379](https://github.com/1CatAI/1CatRT/pull/2379) | 上游恢复编译后复核并去重 | 纯 main 的 E0063 与修正后工作区编译 |
| tarnik | local | 引擎名 1CatRT，版本后缀 +tarnik.N |  | 同一稳定版递增 N，新稳定版重置为 1。保留模型 ID 和协议标识 | CLI、props、telemetry、version 一致性 |
