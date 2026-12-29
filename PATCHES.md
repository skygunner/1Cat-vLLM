# 1CatRT 补丁台账

由 `bash tools/fork/forkctl.sh render` 生成，编辑 [源清单](docs/fork/patches.tsv)。[维护流程](docs/fork/README.md) · [生产回执](docs/fork/production.json)

完整集成基线 `1d2d3ab242d737f3fcea40acb1986aa937ee091f`。生产 `dual-v100-glimmer-p13.2`，构建 `20329090b7887bbe9caa62cb35e6a08edb90c298`。状态描述本地职责，PR 合并后仍须复评。

| ID | 状态 | 本地职责 | 关联 PR | 复评重点 | 回归 |
|---|---|---|---|---|---|
| tp-overlap | active | 双段传输及按行分工（外部贡献） | [#2204](https://github.com/1CatAI/1CatRT/pull/2204) | 核对 9b999ae726 与 #2348，检查同步、阈值和尾段重叠 | test_row_copies，连续前缀、跨段与短尾 TP2 |
| glimmer-budget | active | 按布局预留 LM head 和 INT8 草稿副本 | [#2236](https://github.com/1CatAI/1CatRT/pull/2236) [#2239](https://github.com/1CatAI/1CatRT/pull/2239) | #2236 因 #2239 替代而关闭；上游旧测试只覆盖启动和短复用，另查 P13 容量预检 | 原 200704 与 266240 启动、8 槽、缓存和长输入 |
| keep-dequant | active | 两段共享 Gate/Up、Down 解量化 |  | 对比 9b999ae726 的 KeepDequant 实现与回退 | test_gemm_moe_norm，workspace 不足、双段数值和耗时 |
| d128-global | active | SM70 全局 INT8 D128、warp vote 与动态分片 | [#2261](https://github.com/1CatAI/1CatRT/pull/2261) | 单独核对 #2261 的两次提交，保留 short-batch 独立分派 | test_prefill_d128、longkv、1792×65536、4096×192K/256K 和单字节边界 |
| swa-edit | active | 编辑后缀时额外 SWA 快照 | [#2260](https://github.com/1CatAI/1CatRT/pull/2260) | 上游 6a82e909f2 已合入，核对 checkpoint 漂移、页对齐和 P13 新增职责 | tail_snapshot_tests，短改写与长命中后改写 |
| deploy-profiles | local | 双卡生产配置、认证、GPU 校验、C1/C2/C4 |  | 保留默认 C1 192K；区分试用包、旧 C1 1024 回退和 256K 可选配置 | test-config.sh、GPU UUID 顺序、NVLink、IPv6、无密钥拒绝 |
| budget-api | active | 多段 Harmony 共用思考预算与服务默认值 | [#2278](https://github.com/1CatAI/1CatRT/pull/2278) | 核对 f992ae1a1d 覆盖的计数范围和本地默认项 | 多轮、推测验证、0 预算、流式与非流式 |
| telemetry | active | 发现接口、计时字段及前台速率 |  | 逐端点比较别名、单位、缓存命中和客户端兼容 | models、timings、空闲状态、SSE、实际新增 token |
| tiered-kv | active | 热区分区内读写与 scale stride | [#2331](https://github.com/1CatAI/1CatRT/pull/2331) | 对照 3c85a7669a 的实现、边界与 ABI | test_tiered_kv，满池、溢出与错误 stride |
| gpu-gates | active | SM70 跳过缺卡测试、传递失败、PCI 设备对应 |  | 核对上游 CI、测试注册和硬件计数器 | 双卡跳过四卡用例、注入构建失败、反序 UUID |
| responses | active | Responses 和 Chat 的推理、阶段、截断与 usage |  | 检查 #2222、#2244 等相同语义及协议差异 | Harmony、隐式推理、截断头、JSON、工具、流式终止与 usage |
| router-deadline | active | DP 和 PD 的 503 响应体共享截止时间 | [#2332](https://github.com/1CatAI/1CatRT/pull/2332) | 核对 c8683f14af 两条路由和后续回归 | 503 返回头后挂起、504、正常流式响应 |
| parallel-plan | active | 拒绝重复设备和不支持的拓扑 |  | 核对新设备、PP 默认值、并行预检 | 重复设备、非法并行组合、合法 TP2 |
| http-port | local | 服务、路由及容器示例统一默认端口 |  | 核对默认值、显式覆盖以及 #2364 的端口预占 | serve 和 router 的 CLI 与示例一致性 |
| greedy-softcap | active | 稠密 FP16 取整、保留 QPN 认证、避免 replay 重复 softcap | [#2359](https://github.com/1CatAI/1CatRT/pull/2359) [#2341](https://github.com/1CatAI/1CatRT/pull/2341) | 核对 #2359 的 PR 分支与本地适配；#2341 提供部分依赖 | 模型路由单测、同序逐 token 与 logprobs、graph 与 eager、QPN 独立实机 |
| prefix-parity | local | 推测回退、前缀命中和数值对照 |  | 上游快照及缓存路径变化时更新夹具 | 跨页拒绝、相同 hit 的不同历史、同 ID 和 top logprobs |
| tp-threshold | local | 双段预填默认从 1537 行启用 |  | 检查上游新的分段入口是否仍消费该阈值 | 1025、1536、1537 和 4096 行；同前缀跨历史 |
| capacity-preflight | active | 允许打包后实际容量裁定原始权重估算 |  | 检查 #2239 的预估和最终严格拒绝语义 | 原始与已打包启动、最终页数、真实不足时拒绝 |
| swa-long-hit | active | P13 保留前一页与前一 chunk 的编辑恢复点 |  | 与 #2260 分开复评保留终点、距离和槽位压力 | 长命中后编辑、精确重复、紧池及跨 chunk |
| short-batch | active | 2 至 4 序列、9 至 32 行等长 INT8 请求逐序列分派 |  | 防止同步 #2261 时覆盖 P13 分支 | 8/9/32/33 行、ragged、SWA、C2/C4、单并发回退 |
| evidence | history | 文档、验证资料和试用记录 |  | 保留测量条件与时间边界，核对 ABI 与命令有效性 | 文档链接、无私有材料、历史结果不作当前通过证据 |
| integration | history | #2203 基线并入通信和显存分支 |  | 核实合并父链及冲突解决 | 上游祖先与变更覆盖 |
