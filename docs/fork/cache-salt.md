# 请求级 KV 前缀缓存隔离

适用接口为 `POST /v1/chat/completions`。客户端按模型探测，可按一次实验、会话或授权的租户分配复用范围。不传参数沿用旧缓存。需要一次真正的冷启动计量时，用新的不可预测随机值。重测时复用同一值，换组时重新生成。

## 探测和契约

`GET /v1/models` 在主模型和每个已加载的 LoRA 模型项上声明以下扩展。`supported_parameters` 只列出已声明的可选扩展。原有模型字段保持不变。以下为隔离实例响应节选。

```json
{
  "object": "list",
  "data": [{
    "id": "salt-test",
    "object": "model",
    "input_modalities": ["text"],
    "max_model_len": 262144,
    "supported_parameters": ["cache_salt"]
  }]
}
```

- 请求顶层 `cache_salt` 接受 1 至 256 个 UTF-8 字节的字符串。按解码后的字节精确区分大小写，保留首尾空格，不做 Unicode 归一化。推荐 16 字节安全随机数编码为 32 个小写十六进制字符。
- 不传与传值分属不同范围。空串、纯空白、`null`、数字、布尔、数组、对象、超长值都会在生成前拒绝。兼容单独传 `cache_namespace`，两个名字一起传会触发重复字段错误，即便相等也只应传一个。错误指出 `cache_salt`，不回显其值。
- 仅对上述 Chat 接口承诺此能力。JSON、SSE、普通解码、推测解码和思考预算共用同一个请求入口。`n > 1` 的多个候选继承同一范围。保持请求历史、模板、模型、适配器、采样、预算和实际输入不变。
- 命中仍受模型、LoRA 加载代次、文本、图像内容、完整块对齐、状态检查点、缓存容量、节点选择和正常淘汰约束。禁用前缀复用的实例不会因传入 salt 自动开启。旧版本可能静默忽略未知字段，严格测量必须同时验证模型声明和实际命中量。
- 隔离针对 KV 和依赖它的复用状态。鉴权、配额、显存配额、请求调度、公平性及非 KV 缓存仍由原策略负责。多租户由可信网关鉴权并分配或绑定 salt，禁止把客户端自选值当作权限证明。同一池内不同范围仍可能相互挤出旧条目。
- 内部键为有限位数，沿用现有 64 位块链。不同输入理论上存在哈希碰撞风险。需要强制物理隔离的场景应使用独立受控实例。不要在访问日志、监控标签或客户端测试记录中保存原值。

## 本地复现

需要 Bash、curl、jq 和 openssl。使用已启动的隔离测试实例，若启用鉴权先在环境中设置 `ONECAT_API_KEY`。以下命令不记录 salt。请求体通过标准输入传递。首测和重测同组，最后一轮换组。

```bash
set -euo pipefail
base=${BASE_URL:-http://127.0.0.1:18973}
auth=()
if [[ -n ${ONECAT_API_KEY:-} ]]; then
  auth=(-H "Authorization: Bearer $ONECAT_API_KEY")
fi
model=$(curl -fsS "${auth[@]}" "$base/v1/models" |
  jq -er '.data[0] | select(.supported_parameters | index("cache_salt")) | .id')

chat() {
  SCOPE="$1" jq -nc --arg model "$model" --argjson stream "$2" '
    {model:$model, messages:[{role:"user",content:("repeat " * 512)}],
     temperature:0, seed:42, max_tokens:32, cache_salt:env.SCOPE, stream:$stream}
    + (if $stream then {stream_options:{include_usage:true}} else {} end)' |
  curl -fsSN "${auth[@]}" -H 'Content-Type: application/json' \
    "$base/v1/chat/completions" --data-binary @-
}
a=$(openssl rand -hex 16)
chat "$a" false | jq '{usage,timings}'
chat "$a" true | sed -n 's/^data: //p' | grep -v '^\[DONE\]' |
  jq -s '{usage:map(.usage|select(.!=null))[-1],timings:map(.timings|select(.!=null))[-1]}'
chat "$(openssl rand -hex 16)" false | jq '{usage,timings}'
unset a
```

新组要求 `cached_tokens = cache_n = 0` 且 `prompt_n = prompt_tokens`。在缓存未淘汰且有可复用块的情况下，重测应命中。SSE 要读到 `[DONE]`，分别提取结束帧的 `timings` 和用量帧的 `usage`。两者可能分帧。

## 内部路径与取舍

[vLLM APC](https://docs.vllm.ai/en/latest/design/prefix_caching/) 在首块引入隔离值，使整个后继链继承范围。[SGLang 请求定义](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/entrypoints/openai/protocol.py#L1102)经 [Chat 转换](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/entrypoints/openai/serving_chat.py#L2589) 和[调度器](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/managers/scheduler.py#L3985)将其传入 [RadixKey](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/mem_cache/radix_cache.py#L302)，与其他匹配条件并列。[TensorRT-LLM](https://nvidia.github.io/TensorRT-LLM/latest/features/kvcache.html) 也在块键匹配时约束复用范围。1CatRT 已有跨存储层共享的 LoRA 键和链式块哈希，因此复用同一个入口。

```mermaid
flowchart LR
    A[Chat JSON] --> B[模板与分词]
    A --> C[校验 salt 并计算摘要]
    C --> D[请求范围]
    L[LoRA 加载代次] --> D
    B --> E[原始 Token 与图像跨度]
    D --> F[块链根]
    E --> G[前缀块键]
    F --> G
    G --> H[调度与匹配]
    H --> I[KV 页与状态快照]
    H --> J[未命中部分 Prefill]
    I --> K[Decode 与真实用量]
    J --> K
```

1. [反序列化](../../crates/onecat-serve/src/openai_types.rs)时只保留不可直接打印的摘要。复用锁文件已有的 `ring` SHA-256。`SamplingParams` 仅用作跨队列传递载体。模型输入、随机数和会话软保护键都不参与 salt 编码。
2. [GenerateRequest::prefix_scope](../../crates/onecat-engine/src/request.rs) 无 salt 原样返回适配器 ID。带 salt 时以摘要生成高位为 1 的 63 位范围标识，有适配器时同时纳入其加载代次。该值进入 [PrefixKey](../../crates/onecat-kv/src/unified_radix.rs) 的原有根种子。保留文本、图像内容、MTP 后继 token 等原有条件。
3. 调度器的等待与同批共享、Mini-PD 预填充通道、稀疏检查点、GDN/SWA、Decode 尾部快照、取消后留存块、抢占重入均使用同一范围。TP 各 rank 消费相同页表。DP 路由估计、同前缀调度、跨分区迁移及分层存取使用同一键。引擎没有为每个 salt 建树或常驻页池。已有 PromptKeys 最多 128 项、合计 16 Mi 个 token，GPU 页、状态槽和主机层继续依照原预算回收。
4. 路由器的分词与字节回退路径都区分范围，最终命中由 worker 判断。分离式 PD 的 Decode 预留与 Prefill 节点同时带范围。内部 `1CPD` 带 salt 用 v2 帧，只发送摘要，旧节点拒绝。无 salt 沿用 v1。网关与所有后端需同步升级，禁止在支持情况不一致的服务池中依赖统一声明。

## 计量与回退

单阶段中 `usage.prompt_tokens = usage.prompt_tokens_details.cached_tokens + timings.prompt_n`。`prompt_cache_hit_tokens` 和 `cache_n` 等于实际命中，`prompt_cache_miss_tokens` 等于 `prompt_n`。`prompt_per_second` 和 `prefill_tokens_per_second` 共享 `1000 × prompt_n / prompt_ms`。Decode 按首 token 之后的输出步数计算。计时不可用或分母为零时省略相应字段。

`prompt_ms` 为引擎调度至首 token 的阶段墙钟时间，包含该阶段的等待和恢复开销，排除入队等待。`usage.timings.ttft_s` 含排队，客户端全链路时延还包含网络与 HTTP 处理。PD 用 Prefill 节点实测阶段，不把远端传输或 Decode 激活时间充当预填充。缺少远端测量、多个并行候选无单一阶段时，不用 HTTP 首包时间填补。

抢占重入保留初始 prompt 与命中计数。重新预填充增加执行工作量，不重复记入用户输入。首 token 后的重算开销包含在首末 token 的墙钟区间内，未单独测得重算毫秒数。全局 `/v1/telemetry` 增量只适合无并发、无取消、无重算时与逐请求统计交叉核对。

随时省略字段即可恢复默认共享行为，已留存的隔离块随正常淘汰释放。当前开发分支未更换任何生产二进制。要完整回退，使用原分支或独立构建 `aa38e3c02585` 的引擎和配套库。无需更改权重、模型文件或者清理全局缓存。

[验证记录与脱敏逐请求数据](evidence/cache-salt.md) · [遥测字段定义](../design/telemetry-endpoints.md)
