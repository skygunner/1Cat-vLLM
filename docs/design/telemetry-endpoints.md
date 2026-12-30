# 1CatRT 模型发现、探测与遥测端点设计

适用于 `onecat serve` 的直接 HTTP 服务。路由见 [lib.rs](../../crates/onecat-serve/src/lib.rs) 和 [telemetry.rs](../../crates/onecat-serve/src/telemetry.rs)，准入与鉴权见 [ops_middleware.rs](../../crates/onecat-serve/src/ops_middleware.rs)。反向代理、分离式路由器可能只转发部分路径。兼容路径只承诺本文列出的字段，不代表实现了对应产品的全部 API。

**最小采集流程**：用 `/ready` 判断能否接单，用 `/v1/models` 选择模型，再从 `/props` 读取配置。运行时轮询 `/v1/telemetry`，需要累计 token 时读 `/v1/usage`。单次请求的成本和耗时应读取该请求的 `usage`。只读探测无需生成 token。

## 路由和访问控制

以下路径相对于服务根地址，已包含所需的 `/v1`。同一行的别名调用同一处理函数，各次调用独立采样。成功响应均为 HTTP 200，除 Prometheus 外均返回 JSON 对象。

| 方法与主路径 | 等价路径 | 结果 | 访问 |
|---|---|---|---|
| GET `/health` | `/v1/health`、`/api/health` | 引擎存活与队列 | 标准模式允许最小匿名探测 |
| GET `/ready` | 无 | 是否接收新请求 | 标准模式允许最小匿名探测 |
| GET `/metrics` | 无 | Prometheus 文本 | 受保护 |
| GET `/v1/radix_digest` | 无 | 前缀缓存摘要 | 受保护 |
| GET `/v1/models` | `/models`、`/api/v0/models` | OpenAI 风格模型卡 | 受保护 |
| GET `/api/v1/models` | 无 | LM Studio 风格实例列表 | 受保护 |
| GET `/api/tags` | 无 | 模型及服务创建时间 | 受保护 |
| GET `/api/ps` | 无 | 已加载模型 | 受保护 |
| GET、POST `/api/show` | 无 | 模型详情与能力 | 受保护 |
| GET `/props` | `/v1/props` | 启动配置与能力摘要 | 受保护 |
| GET `/version` | `/api/version` | 引擎版本 | 受保护 |
| GET `/v1/telemetry` | `/telemetry`、`/metrics.json`、`/v1/status`、`/api/inference/status`、`/api/usage/token`、`/server_info`、`/get_server_info` | 实时快照 | 受保护 |
| GET `/v1/usage` | 无 | 累计用量及统计范围 | 受保护 |

注意 `/metrics.json` 返回遥测快照，`/metrics` 返回文本。`/api/usage/token` 也返回遥测快照，获取 `total_tokens` 请用 `/v1/usage`。原生 `/v1/1cat/status` 和 `/v1/sm70/acceleration` 保留独立结构，详见[部署指南](../sm70_deployment_guide.md)。

- 标准模式仅在回环监听时允许不设密钥。设置 `ONECAT_API_KEY` 后，使用 `Authorization: Bearer <key>` 或 `x-api-key: <key>`。仅四条存活与就绪路径的 GET、HEAD 可匿名探测。主动提供错误或冲突凭据时，这些路径也返回 401。
- `--hardened` 或 `ONECAT_HARDENED=true` 要求所有监听地址都配置密钥，并取消匿名探测。鉴权失败均携带 `WWW-Authenticate: Bearer`，标准模式返回简短 JSON，Hardened 返回空正文。浏览器应先检查 HTTP 状态，再决定是否解析 JSON。
- 表中探测均不占推理准入槽位。存活、就绪、指标和缓存摘要绕过推理准入及排空拦截。其余受保护路径仍受排空检查约束，关停期间可能收到 503、`server_draining` 和 `Retry-After: 5`。睡眠期间可查配置，路由选择应依据 `/ready`。
- 配置 CORS 时，符合来源、方法和请求头策略的 OPTIONS 预检无需密钥，返回 204，允许 GET、POST、OPTIONS，预检缓存 600 秒。实际请求仍按上表鉴权。客户端可记录响应头 `X-Request-Id` 排错，避免记录密钥。

## 字段约定

表中 `string`、`bool`、`int`、`number` 分别表示 JSON 字符串、布尔值、非负整数和数值，`[]` 表示数组。除标明可选的字段外，各表列出常规成功响应的字段。点号表示对象层级，只有 `model_info` 中的键含字面量点号。token 数按引擎分词器计，比例为 0 至 1，时间以秒为单位，速率以 token/s 为单位。消费端应忽略未知字段，区分字段缺失、零值与 `false`。

## 存活与就绪

标准模式带密钥实例的匿名 GET 仅返回 `{"status":"ok"}` 或 `{"status":"unavailable"}`，就绪仅返回 `{"ready":true}` 或 `{"ready":false}`，对应 200 或 503。休眠时可存活但未就绪。HEAD 不返回正文。下表描述完整响应。

| 路径 | 字段 | 类型和语义 |
|---|---|---|
| 两者 | `model` | string，主模型服务名 |
| `/health` | `status` | string，200 为 `ok`，503 为 `stalled` 或 `unavailable` |
| `/health` | `ready_secs` | number，启动到引擎就绪的用时，启动完成后保持稳定 |
| `/health` | `plan_summary` | string，TP、SM、内核、KV 和图捕获的可读摘要。程序应优先读取结构化字段 |
| `/health` | `kv_blocks_free`、`kv_blocks_total` | int，可用、总 KV 块数 |
| `/health` | `running_reqs`、`waiting_reqs` | int，调度器运行、等待请求数 |
| `/ready` | `status` | string，200 为 `ready`，503 为 `draining`、`unavailable`、`sleeping` 或 `stalled` |
| `/ready` | `ready`、`sleeping` | bool，是否就绪、是否睡眠。停滞分支固定返回两个 false |
| `/ready` | `inflight` | int，HTTP 已准入且尚未释放的请求数 |

健康检查成功仍可能处于排空或睡眠状态。就绪不保证下一条请求一定能拿到并发槽位。

## 模型发现与能力协商

列表首先返回主模型，再列出已加载的 LoRA 适配器。适配器使用自己的 ID，配置和架构信息来自同一底座。查询模型列表不会加载或切换模型。

| 路径 | 字段 | 类型和语义 |
|---|---|---|
| `/v1/models` | `object`、`data` | string 固定 `list`，对象数组 |
| 同上 | `data[].id`、`data[].object`、`data[].owned_by` | string，模型 ID、固定 `model`、主模型 `1cat-vllm` 或适配器 `1cat-lora` |
| 同上 | `data[].created`、`data[].max_model_len` | int，服务创建时的 Unix 秒数、引擎解析后的上下文上限 |
| 同上 | `data[].input_modalities` | string[]，含 `text`，加载视觉塔时另含 `image` |
| 同上 | `data[].supported_parameters` | string[]，按模型声明扩展。含 `cache_salt` 表示 Chat 支持[请求级 KV 隔离](../fork/cache-salt.md) |
| `/api/v1/models` | `models[].key`、`models[].display_name`、`models[].type` | string，前两项为模型 ID，类型固定 `llm` |
| 同上 | `models[].loaded_instances[].id`、`models[].loaded_instances[].config.context_length` | string 模型 ID，int 上下文上限。每项列出一个实例 |
| 同上 | `models[].capabilities.vision` | bool，是否加载视觉塔。不报告无法验证的训练属性 |
| `/api/tags`、`/api/ps` | `models[].name`、`models[].model`、`models[].details` | 前两项为同一 string 模型 ID，详情为下述对象 |
| 仅 `/api/tags` | `models[].modified_at` | string，服务创建时间，UTC RFC 3339，秒精度。不能据此判断权重文件是否发生过更新 |

两个列表共用 `/api/show` 的详情结构。读取 `models[].details.parent_model`、`models[].details.family`、`models[].details.families` 和 `models[].details.quantization_level` 即可取得每项的父模型占位值、模型族、族列表和原始量化名称。

### GET 与 POST /api/show

GET 接受查询参数 `model` 或 `name`，省略或去除首尾空白后为空时返回当前模型。POST 接受 JSON 对象，例如 `{"model":"muse-glimmer-1.5-30b"}`，要求非空字符串。两者优先读取 `model`，建议只传一个键。匹配区分大小写，接受主模型、已加载适配器及其带 `:latest` 的名称。选择适配器只校验是否存在，返回底座的模型信息。

POST 正文上限 64 KiB，超限可返回 413。JSON 无法解析、非对象、缺少有效名称时分别返回 400 和 `{"error":"invalid JSON body"}`、`{"error":"request body must be a JSON object"}`、`{"error":"model is required"}`。未知模型返回 404 和 `{"error":"model not found"}`。框架层的正文或查询参数错误可能是纯文本。

| 字段 | 类型和语义 |
|---|---|
| `parameters` | string，`num_ctx <上下文上限>` |
| `details.parent_model` | string，当前为空字符串 |
| `details.family`、`details.families` | string 族名和包含该族名的 string[] |
| `details.quantization_level`、`quantization_level` | string，执行计划中的原始权重量化标识 |
| `capabilities` | string[]，始终包含 `completion`，非 Generic 解析器加入 `tools` 和 `thinking`，加载视觉塔时加入 `vision`。解析器支持不保证模型在具体任务上的表现 |
| `architecture` | string，模型架构名，例如 `MuseGlimmerForConditionalGeneration` |
| `context_length`、`vocab_size`、`embedding_length`、`block_count` | int，上下文上限、词表大小、隐藏维度、层数 |
| `head_count`、`head_count_kv` | int，注意力头数、KV 头数 |
| `model_info` | 对象。键 `general.architecture` 的 string 值为族名。用该值替换下文的 `F` |

`model_info` 的整数字段为 `F.context_length`、`F.vocab_size`、`F.embedding_length`、`F.block_count`、`F.attention.head_count`、`F.attention.head_count_kv` 和 `F.attention.key_length`。前六项对应上表同名或同后缀字段，最后一项是每个头的维度。例如用 jq 读取 `.model_info["muse_glimmer.attention.key_length"]`。

## 配置与版本

`/version` 仅返回 `version`（string）。`/props` 返回以下字段。

| 字段 | 类型和语义 |
|---|---|
| `engine` | string，固定 `1CatRT` |
| `engine_version`、`version`、`build_info` | string，均为服务 crate 版本（例如 `2.1.0+tarnik.1`），与 `/version` 一致。同一版本可有不同生产补丁，复现实验另记 Git 提交及二进制摘要 |
| `model_alias` | string，主模型服务名 |
| `default_generation_settings.n_ctx` | int，上下文总上限，输入与输出共享。不能将其直接用作最大输入长度 |
| `modalities.vision` | bool，是否加载视觉塔 |
| `total_slots`、`prefill` | int，最大并发请求数、配置的预填充分块 token 数。实际执行块可以更小 |
| `quant`、`kv` | string，规范化权重量化、KV 编码 |
| `prefix_cache` | bool，是否启用前缀缓存 |
| `spec`、`spec_method` | bool，是否启用有名称的投机方法。为 true 时附带 string 方法名，例如 `dflash2` |

`/props` 和 `/v1/telemetry` 共用下列名称映射。未列出的标识原样返回。要区分同类权重布局，请读取 `/api/show` 的 `quantization_level`。

| 原始标识 | 对外标识 |
|---|---|
| `nvfp4_group16`、`nvfp4_planar` | `nvfp4` |
| `fp8_e4m3_block`、`fp8_e4m3` | `fp8` |
| `mxfp4_ue8m0` | `mxfp4` |
| `int8_per_token_head` | `int8` |
| `awq_w4a16`、`gptq_w4a16` | 分别为 `awq`、`gptq` |

## 实时快照 /v1/telemetry

P13.4 在顶层增加三个可选字符串。`engine_build` 是构建时的 40 位小写 Git 提交 SHA，`engine_binary_sha256` 和 `engine_backend_sha256` 分别是运行程序与实际加载的计算后端文件的 64 位小写十六进制摘要。无法核实的字段直接省略。文件摘要在引擎加载后按进程缓存，可与[独立登记清单](../fork/evidence/p13.4.json)核对。自报值无法证明远端硬件和服务可信。

开发版另有五个可选硬件字段。按模型执行计划中的设备顺序解析 PCI 总线 ID，同一进程复用已解析的映射。相同有序设备列表的并发请求共用一次采集，结果（含空结果）缓存 5 秒。每次请求最多等待 1 秒。等待超时、采集失败或卡的对应关系缺失、重复时，响应省略这五项，仍返回其余统计。单个指标缺值只影响对应字段。缺失值不能按零计。

JSON 为单层字段加一个 `tokens_scope` 对象。模型配置、引擎统计和 HTTP 计数分别读取。并发下各计数可能在采样间发生变化。服务重启或统计对象重建会使累计计数归零。跨采样计算增量前先比较实例和计数，发现重启或回退就重新建立基线。

| 字段 | 类型和语义 |
|---|---|
| `status` | string，来自运维状态的 `ok` 或 `unavailable`。该处理函数不执行停滞检测，也不根据此字段切换 HTTP 状态码 |
| `engine`、`engine_version`、`service` | string，前两项与 `/props` 一致，服务标识固定 `1cat-vllm-v2` |
| `model`、`family`、`architecture` | string，主模型服务名、模型族、架构名 |
| `pid`、`uptime_sec` | int，进程号、距服务状态创建的整秒数，按 Unix 时间差算，最小为 0 |
| `sleeping`、`draining` | bool，当前引擎睡眠、服务排空标志 |
| `gpu_name`、`tp` | string 计划中的 GPU 名称，int 张量并行度。不能由这两个字段推断物理卡清单、显存用量或使用率 |
| `gpu_count` | 可选 int，匹配到的计划设备数，只含本进程选用的卡 |
| `gpu_power_limit_w` | 可选 number，全部所选卡的功率上限之和，单位 W，不表示实时功耗。任一卡缺值时省略 |
| `vram_gb` | 可选 number，所选卡显存总容量，MiB 之和除以 1024 得到 GiB。与功率上限一样四舍五入至两位小数，任一卡缺值时省略 |
| `gpu_driver` | 可选 string，第一张所选卡报告的驱动版本，如 `580.196.11` |
| `pcie` | 可选 string，按计划顺序以空格、竖线、空格分隔各卡的当前链路。已知最大规格且与当前不同才附上，如 `Gen3 x16 &#124; Gen3 x8 (max Gen3 x16)`。任一卡当前规格缺失时省略 |
| `quant`、`kv` | string，规范化标识，见上表 |
| `max_seq`、`context_length` | int，同一上下文总上限 |
| `prefill`、`parallel` | int，分块 token 数、并发上限，后者对应 `/props.total_slots` |
| `spec`、`vision` | bool，具名投机方法是否生效、视觉塔是否已加载 |
| `spec_method`、`draft_tokens` | 可选 string 方法名、可选 int 计划草稿宽度。仅启用具名方法时给出名称，宽度还要求计划值大于零。实际每轮接受数可能不同 |
| `vocab_size`、`embedding_length`、`block_count` | int，词表大小、隐藏维度、模型层数 |
| `head_count`、`head_count_kv` | int，注意力头数、KV 头数 |
| `requests_total` | int，Chat Completions、Completions、Responses、Anthropic Messages 和 Tokenize 五类 HTTP 入口累计请求数。探测轮询不增加此数 |
| `requests_ok`、`requests_err` | int，HTTP 层已记录的累计成功、错误数。请求开始与完成时点不同，不能强求两者之和始终等于总量 |
| `active_requests`、`inflight` | int，尚未结束的 HTTP 请求计数、已占用准入槽位数。流式连接可能仍在发送数据 |
| `running_reqs`、`waiting_reqs` | int，调度器正在运行、排队的请求数 |
| `prompt_tokens_total`、`decode_tokens_total` | int，引擎累计实际预填充的未缓存 token、解码阶段提交的 token。后者排除每个选择在预填充阶段产生的首 token。取消或超时前已执行的工作仍可计入 |
| `http_prompt_tokens_total`、`http_completion_tokens_total` | int，HTTP 层累计记录的逻辑输入（含缓存命中）、输出（含首 token） |
| `tokens_scope` | 对象，以上四个 token 计数器的同名 string 说明，详见下表 |
| `last_prefill_tps`、`last_decode_tps` | number，最近一次相应执行步骤的未缓存预填充、首 token 后解码速率。初始可为 0，空闲可保留上次值，两个样本可能来自不同请求 |
| `kv_blocks_free`、`kv_blocks_total`、`kv_util` | 前两项为 int 空闲、总块数，末项为 number 已使用比例。块数不能直接当作可用 token 数或显存字节数 |
| `prefix_cache_hit_tokens`、`prefix_cache_total_prompt_tokens` | int，前缀缓存累计命中 token 和对应累计输入 token |
| `prefix_cache_hit_rate` | number，上述两数相除，分母为零时返回 0。按 token 加权，不能推断最近一个请求是否命中 |

### 累计用量 /v1/usage

| `/v1/usage` 字段 | `/v1/telemetry` 对应计数 | `tokens_scope` 中的值 |
|---|---|---|
| `prompt_tokens` | `http_prompt_tokens_total` | `http_served_logical_prompt_tokens` |
| `completion_tokens` | `http_completion_tokens_total` | `http_served_output_tokens_including_prefill_first_token` |
| `engine_prompt_tokens` | `prompt_tokens_total` | `engine_uncached_prefill_tokens` |
| `engine_decode_tokens` | `decode_tokens_total` | `engine_decode_steps_excluding_prefill_first_token` |
| `prompt_tokens_details.cached_tokens` | `prefix_cache_hit_tokens` | 无对应说明键 |
| `total_tokens` | 前两行 HTTP 计数的饱和加法之和 | 无对应说明键 |

表中用量均为 int。`/v1/usage` 另有 `scope` 对象，包含表中除 `total_tokens` 外的五个字段名，值为 string 口径说明。缓存说明键含字面量点号，jq 取法为 `.scope["prompt_tokens_details.cached_tokens"]`。实际缓存数字位于嵌套对象 `.prompt_tokens_details.cached_tokens`。

### 单次请求的用量与速度

Chat 和 Text Completions 的 OpenAI 用量字段为 `usage.prompt_tokens`、`usage.completion_tokens`、`usage.total_tokens` 与 `usage.prompt_tokens_details.cached_tokens`。Responses 使用 `usage.input_tokens`、`usage.output_tokens`、`usage.total_tokens` 与 `usage.input_tokens_details.cached_tokens`。计数为非负整数。

速度使用 [llama.cpp 顶层 timings](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md#post-v1chatcompletions-openai-compatible-chat-completions-api) 扩展。只在单提示、单选择且有有效引擎计时的请求上输出。错误、截断的传输和多选择结果没有可合并的单次速率。正常达到输出上限仍有计时。

| POST 路径 | 非流式 | 流式 |
|---|---|---|
| `/v1/chat/completions`、`/v1/completions` | 响应顶层 `timings` | 含 `finish_reason` 的结束帧顶层 `timings`，只发一次，与 `include_usage` 无关 |
| `/v1/responses` | 响应顶层 `timings` | `response.completed` 或 `response.incomplete` 事件的 `response.timings` |

Chat 和 Text 流式请求建议带上 `"stream_options":{"include_usage":true}`。普通模式的 `usage` 在后续 `choices: []` 尾帧，开启连续用量后读结束帧的累计值。客户端应读到 `[DONE]`，分别合并 `usage` 和 `timings`，避免后一帧覆盖前一帧。Chat 有单请求阶段测量时返回 `usage.timings`，缺测时省略。分离式 PD 使用 Prefill 节点实测值，多候选流不会用 HTTP 首包时间代替 Prefill。其中 `queue_s`、`prefill_s`、`decode_s`、`inference_s`、`ttft_s` 为排队、预填充、解码、推理和首 token 耗时，单位秒。

| `timings` 字段 | 类型、单位与口径 |
|---|---|
| `cache_n`、`prompt_n` | 非负整数，分别为复用和实际预填充的 token 数，合计等于输入总数 |
| `predicted_n` | 非负整数，生成总数，包含首 token |
| `prompt_ms`、`predicted_ms` | 非负数，毫秒。调度到首 token、首 token 到末 token，均排除排队时间 |
| `prompt_per_second`、`predicted_per_second` | 正数，token/s。分别为 `1000 × prompt_n / prompt_ms` 和 `1000 × (predicted_n - 1) / predicted_ms`，与 [llama.cpp 解码步数](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/server-common.h) 一致 |
| `prompt_per_token_ms`、`predicted_per_token_ms` | 正数，ms/token，分别为 1000 除以对应速率 |
| `prefill_tokens_per_second`、`decode_tokens_per_second` | Tarnik 兼容别名，和两项 `*_per_second` 速率同值、同时省略 |
| `draft_n`、`draft_n_accepted` | 非负整数，有草稿时提供，分别为本次推测解码提出、接受的草稿 token 数 |

首 token 在预填充末尾产生。某阶段没有实际工作量或耗时为零时省略该阶段的速率、别名和单 token 耗时。只请求一个 token 的能力探测通常看不到解码速率。服务级 `last_*_tps` 为最近一步的速度，不能填入单请求测量。

实测示例中输入 1149 个 token，复用 1136 个，预填充 13 个用时 23.57862 ms，得到 551.35 token/s。输出 384 个，解码 383 步用时 1416.196313 ms，得到 270.44 token/s。

## Prometheus 与前台终端

`GET /metrics` 返回 `text/plain; version=0.0.4; charset=utf-8`。保留原有 [onecat_* 指标](../../crates/onecat-serve/src/metrics.rs)，追加以下十个兼容指标。均带 `model` 标签，标签值为主模型服务名。相同来源的指标只采集一份，避免重复计数。

| 指标 | 类型 | 来源和单位 |
|---|---|---|
| `llamacpp:prompt_tokens_total` | counter | `prompt_tokens_total`，未缓存 token |
| `llamacpp:tokens_predicted_total` | counter | `http_completion_tokens_total`，含首 token |
| `llamacpp:prompt_seconds_total` | counter | 已记录的各请求预填充时间之和，秒 |
| `llamacpp:tokens_predicted_seconds_total` | counter | 已记录的各请求解码时间之和，秒 |
| `llamacpp:n_decode_total` | counter | `decode_tokens_total`，首 token 后的已提交 token 数，不能当作 GPU 轮次 |
| `llamacpp:requests_total` | counter | 上述五类 HTTP 请求总数 |
| `llamacpp:requests_processing` | gauge | `active_requests`，个 |
| `llamacpp:requests_deferred` | gauge | `waiting_reqs`，个 |
| `llamacpp:prompt_tokens_seconds` | gauge | `last_prefill_tps`，token/s |
| `llamacpp:predicted_tokens_seconds` | gauge | `last_decode_tps`，token/s |

秒数保留六位小数。两项速率只在值有限且大于零时输出，保留两位小数。并发请求的耗时之和可能大于墙钟时间。按时间窗计算整机吞吐时使用对应累计 token 增量除以窗口秒数。客户端需容忍缺失的序列，例如本服务未提供 `llamacpp:n_busy_slots_per_decode`。

仅标准输出连接到 TTY 时启动前台采样，每 5 秒检查一次。有运行、等待或 GPU 步骤在执行，或预填充、解码、缓存命中计数变化时才打印。重定向标准输出和后台启动不会产生该行。实测示例：

```text
[1cat] last-step prefill(uncached)=1346 decode=486.1 tok/s cache=63.5% (1520/2393) queue=1run/0wait kv=0.2% (34457/34526 free)
```

速率为最近步骤值，cache 是累计命中占比，queue 对应运行与等待数，kv 是使用率，括号内为剩余及总块数。尚无有效速率或比例分母为零时显示 `n/a`。

## 只读验收

从仓库根目录执行以下命令。示例使用双 V100 部署脚本加载已有配置和请求头，不把密钥写到 curl 参数或终端。其他部署可直接按上表发 HTTP 请求。

```bash
source deploy/dual-v100-glimmer/lib/common.sh
base="http://${CLIENT_HOST}:${SERVE_PORT}"
api_curl -fsS "$base/ready" | jq -e '.ready == true'
api_curl -fsS "$base/v1/models" | jq '.data[].id'
api_curl -fsS "$base/props" | jq '{engine,engine_version,model_alias,quant,kv,prefill,spec}'
api_curl -fsS "$base/v1/telemetry" | jq '{engine,engine_version,model,engine_build,engine_binary_sha256,engine_backend_sha256,tp,parallel,last_prefill_tps,last_decode_tps}'
api_curl -fsS "$base/v1/usage" | jq '{total_tokens,scope}'
api_curl -fsS "$base/api/show" | jq '.capabilities'
api_curl -fsS -H 'Content-Type: application/json' -d "$(jq -nc --arg model "$SERVED_NAME" '{model:$model}')" "$base/api/show" | jq '.details'
api_curl -fsS "$base/metrics" | grep '^llamacpp:'
```

检查已配置密钥的服务时，可额外确认无凭据访问 `/props` 返回 401。不要通过切换生产服务的睡眠、排空或故障状态来测试上述异常分支。离线回归命令为 `cargo test --manifest-path crates/Cargo.toml --locked -p onecat-serve --lib telemetry`，构建环境见[部署指南](../sm70_deployment_guide.md)。

## 单次生成验收

沿用上面的配置。以下请求会消耗算力并预热缓存。检查两次相同提示的计数和速率，第二次是否复用取决于缓存策略。

```bash
payload=$(jq -nc --arg model "$SERVED_NAME" '{
  model:$model, messages:[{role:"user",content:"List the integers from 1 to 200."}],
  max_tokens:64, temperature:0, stream:true, stream_options:{include_usage:true}
}')
for run in 1 2; do
  api_curl -fsS -H 'Content-Type: application/json' -d "$payload" "$base/v1/chat/completions" |
    sed -n '/^data: \[DONE\]/d; s/^data: //p' |
    jq -es 'map(select(.timings)) as $frames | $frames[0].timings as $t |
      map(select(.usage))[-1].usage as $u |
      if ($frames|length) == 1 and $t.cache_n == $u.prompt_tokens_details.cached_tokens
        and $t.prompt_n + $t.cache_n == $u.prompt_tokens and $t.predicted_n == $u.completion_tokens
      then $t else error("inconsistent timings or usage") end'
done
```

离线回归使用 `cargo test --manifest-path crates/Cargo.toml --locked -p onecat-serve --lib issue_1944_chat_sse`。
