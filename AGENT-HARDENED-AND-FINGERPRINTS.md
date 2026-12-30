# 1CatRT 安全策略升级、Hardened 模式及引擎构建指纹遥测

> 历史需求存档。下文基线为 P13.3，所述授权仅适用于原任务。当前部署基线见 [production.json](docs/fork/production.json)。

项目目录：

当前 1CatRT 仓库根目录

请在 1CatRT 仓库内完成以下功能的设计复核、代码实现、自动化测试、
实际构建及隔离环境验收。

本次要求已经由项目业主讨论并最终确定，可以直接执行实现，无需再次
询问是否采用这些方案。

本提示词完整替代此前有关匿名健康检查、API Key、Hardened、
静默断开连接及引擎构建指纹的所有旧方案。

最终采用 Hardened + 空 HTTP 401 方案。
不采用未授权请求静默断开、长时间挂起或者故意超时的方案。

## 一、项目现状与工作要求

开始工作前：

1. 阅读项目 AGENTS.md、HANDOFF.md 及相关部署、构建、验收文档。

2. 核实当前 Git 分支、HEAD、远端目标、工作区状态和已有未提交修改。

3. 查询 Hindsight 中与 1CatRT、当前生产构建、P13.3、
   API Key、CORS、Trident 联调相关的历史决策。

4. 使用 codebase-memory 定位真实调用链，并回到源码核实。

5. 以当前可验证的代码和实际运行情况为准。
   不要覆盖、回退或删除其他 Agent 的修改。

6. 遵循项目已有的分支及部署纪律，不擅自建立新分支或额外 worktree。

7. 本次只负责 1CatRT 引擎侧。
   不修改 Trident 仓库，也不要修改 Trident 排行榜及积分规则。

8. 不擅自升级或替换其他无关组件。
   不做与本次需求无关的重构。
   优先复用现有鉴权、中间件、构建、遥测和部署机制。
   保持实现简单，避免增加不必要的抽象、框架和依赖。

当前已知生产基线如下，开始前请重新核实：

Engine：
1CatRT

Engine version：
2.1.0+tarnik.1

本地生产部署标签：
dual-v100-glimmer-p13.3

生产构建 Git Commit：
eba207315ee89f4e94f097e46040f55b4fdc7524

启动 Profile：
phase2-prefill-192k

启动命令：

cd "$(git rev-parse --show-toplevel)"
bash deploy/dual-v100-glimmer/start-server.sh phase2-prefill-192k

当前已知硬件：
2 × Tesla V100-SXM2-16GB
32 GiB 总显存

当前已验收主程序：

crates/target/release/onecat

SHA-256：

c56b96f3f4279a5c09f7ce1872df4336eced66f390baec02fecfbd6afbf87b06

当前已验收 GPU 后端动态库：

build/cpp/lib1cat_sm70.so

SHA-256：

f050f49552013e93e0b169a1ac5325201b7a9def240b018cd5c722b5d995bc33

相关生产清单：

docs/fork/production.json

相关验收回执：

docs/fork/evidence/p13.3.md
docs/fork/evidence/cache-salt.md

上述资料用于理解当前基线。

如果当前实际生产版本已发生变化，以重新核实的结果为准，
不得为了匹配上述记录而回退现有代码或生产构建。

## 二、本次工作的目标

完成以下五项功能：

A. 收紧默认 API Key 鉴权范围并保护遥测和运行信息。

B. 新增自主选择开启的 --hardened 严格安全模式。

C. 在引擎自身启动入口强制执行非回环地址必须配置 API Key 的规则。

D. 保持浏览器 CORS 直连以及正确的 HTTP 认证失败反馈。

E. 在 /v1/telemetry 中加入真实的引擎构建指纹，
   与 Trident 已完成的服务端核验机制对接。

总体目标：

- 普通个人电脑本地使用保持方便。
- 局域网部署默认具备合理的安全保障。
- 保持外部健康检查、监控平台和负载均衡器的兼容性。
- 提供可自主选择开启的高安全模式。
- 未经授权的访问者无法取得有实际价值的引擎运行信息。
- 不影响现有推理、GPU 调度、缓存、模型兼容性和性能。

## 三、启动安全策略

### 3.1 新增参数

新增布尔型服务启动参数：

--hardened

默认值：

false

启用方式举例：

onecat serve \
  --model /path/to/model \
  --host 0.0.0.0 \
  --port 8080 \
  --hardened

API Key 继续通过现有 ONECAT_API_KEY 环境变量以及项目已支持的
正式配置机制提供。

不得要求用户将真实 API Key 明文写在命令行参数中。

--hardened 是自主选择的安全选项，默认关闭。

不得因为服务监听非本机地址就自动开启 Hardened。

不得新增以下一系列冗余参数：

--allow-anonymous-health
--require-api-key
--public-metrics
--disable-public-metrics
--stealth
--hardened-allow-cors
--allow-insecure-network

本次新增的安全模式参数只需要 --hardened。

如现有 CLI 框架和部署体系支持环境变量映射，可以按项目既有命名约定
支持 ONECAT_HARDENED，但必须与 --hardened 作用于同一份配置，
默认关闭，不能产生两套不同的安全策略。

### 3.2 监听地址安全限制

当服务绑定到非回环地址时，必须设置非空且有效的 API Key。

这一规则适用于直接调用 onecat serve 及所有现有服务启动入口，
不能仅在 deploy shell 脚本中检查。

以下地址属于允许无密钥运行的回环监听范围：

- 127.0.0.1
- 127.0.0.0/8 中其他真正的回环地址
- ::1
- 仅解析到回环地址的 localhost

以下监听地址必须配置 API Key：

- 0.0.0.0
- ::
- 192.168.0.0/16
- 10.0.0.0/8
- 172.16.0.0/12
- 非回环 IPv6 地址
- 公网 IPv4 地址
- 公网 IPv6 地址
- 其他任何非回环监听地址

优先使用 Rust 标准库提供的 IP 地址判断能力。

根据实际解析及绑定的监听地址进行判断，
不要只根据用户提供的字符串进行白名单判断。

正确处理：

- IPv4
- IPv6
- IPv4-mapped IPv6
- 主机名解析
- 同一个主机名解析到多个地址
- IPv6 双栈监听
- 通配监听地址
- 配置为空或省略 host 时实际采用的默认地址

如果实际监听集合包含任何非回环地址，就必须要求 API Key。

地址解析结果和实际绑定地址应当保持一致，
避免检查一个地址、实际监听另一个地址。

### 3.3 Hardened 模式启动要求

启用 --hardened 时，无论绑定什么地址，都必须配置有效 API Key。

包括仅监听：

127.0.0.1
::1
localhost

未设置 API Key、空字符串、仅包含空白字符的 Key，
均视为未提供有效密钥。

复用现有 API Key 校验方式，不擅自新增密码复杂度规则，
不改变现有合法 API Key 的兼容性。

### 3.4 启动校验时机

尽早执行安全检查。

在能够确定监听配置及 API Key 后立即检查，
尽可能在加载模型、分配大量 GPU 显存及开放服务端口之前完成。

不满足启动条件时：

- 返回明确的本地启动错误；
- 使用非零退出状态；
- 不进入正常服务状态；
- 不打印真实密钥；
- 不允许自动降级为不安全监听；
- 不自动关闭用户要求的 Hardened 模式。

本地启动错误可以明确告诉用户如何设置 ONECAT_API_KEY。

示例：

API key is required when listening on a non-loopback address.
Set ONECAT_API_KEY before starting the server.

或：

Hardened mode requires an API key.
Set ONECAT_API_KEY before enabling --hardened.

### 3.5 必须满足的启动行为矩阵

| 监听范围 | API Key | Hardened | 结果 |
|----------|---------|----------|------|
| 回环     | 无      | 关闭     | 允许 |
| 回环     | 有      | 关闭     | 允许 |
| 回环     | 无      | 开启     | 拒绝 |
| 回环     | 有      | 开启     | 允许 |
| 非回环   | 无      | 关闭     | 拒绝 |
| 非回环   | 有      | 关闭     | 允许 |
| 非回环   | 无      | 开启     | 拒绝 |
| 非回环   | 有      | 开启     | 允许 |

## 四、默认标准安全模式

### 4.1 基本原则

默认使用标准安全模式。

当用户没有开启 --hardened，且已配置有效 API Key 时：

允许外部监控系统匿名进行最小健康检查和就绪检查。

除此之外，所有具有实际运行信息、版本信息、硬件信息、
模型信息、监控指标、缓存信息、推理和管理能力的接口，
都必须执行 API Key 鉴权。

### 4.2 现有鉴权豁免范围

已知当前源码入口：

crates/onecat-serve/src/ops_middleware.rs

现有 is_ops_exempt_path() 中包括：

/health
/v1/health
/api/health
/ready
/metrics
/v1/radix_digest

请首先核实当前实际实现和调用链。

区分以下两个概念：

- 是否需要身份认证；
- 是否需要进入推理队列及资源调度。

不要简单地从一个共用豁免列表删除全部端点，
导致原本轻量的监控和健康检查请求意外进入推理资源调度。

### 4.3 标准模式下允许匿名访问的端点

仅保留以下健康检查和就绪检查端点的最小匿名响应：

GET /health
GET /v1/health
GET /api/health
GET /ready

如现有框架支持对应 HEAD 请求，也应保持同等权限语义，
并遵守 HEAD 不返回响应正文的 HTTP 规范。

上述匿名权限只适用于只读探测方法。

不得因为某个 URL 路径属于公开探测路径，
就自动放行所有 HTTP 方法和其他操作。

### 4.4 最小匿名健康响应

健康正常：

HTTP 200
Content-Type: application/json

{"status":"ok"}

健康异常：

HTTP 503
Content-Type: application/json

{"status":"unavailable"}

匿名就绪检查正常：

HTTP 200
Content-Type: application/json

{"ready":true}

匿名就绪检查未就绪：

HTTP 503
Content-Type: application/json

{"ready":false}

上述响应只保留最少的信息。

保留现有真实的引擎健康及就绪判断逻辑，包括正常运行、
初始化、异常、卡死、休眠、唤醒、排空请求及不可用等状态。

不得把 Liveness 和 Readiness 简单合并，
不得为了让测试通过而无条件返回健康或就绪。

不同内部异常原因可以统一映射为匿名不可用响应，
具体原因仅供已鉴权请求和本地管理员日志查看。

### 4.5 已鉴权健康响应

当用户提供正确 API Key 时，
保留目前完整的健康检查和就绪检查信息。

例如现有：

status
ready_secs
model
plan_summary
kv_blocks_free
kv_blocks_total
running_reqs
waiting_reqs

以及现有其他正式字段均应继续兼容。

确保已有正确鉴权的监控客户端、部署脚本、
运维工具和诊断工具不受影响。

### 4.6 错误 API Key

标准模式中，如果请求主动携带了错误或者无效的凭据，
包括访问健康检查接口，应返回 HTTP 401。

不要把错误凭据默认为匿名访问。

标准模式可使用简短、统一的错误响应：

HTTP 401 Unauthorized
Content-Type: application/json
WWW-Authenticate: Bearer

{"error":"Unauthorized"}

如项目现有错误格式已经满足简短、安全且兼容的要求，
可以复用既有结构。

不得包含具体密钥错误原因、密钥片段或引擎信息。

### 4.7 必须取消匿名访问的端点

以下接口必须取消现有的匿名鉴权豁免：

/metrics
/v1/radix_digest

必须提供正确 API Key 才能读取。

尤其需要注意 /v1/radix_digest 当前可能包含：

worker_id
block_size
hash_kind
l1_blocks
l2_blocks
hot_hashes
uses_shifted_mtp_prefix
lora_prefix_seeds

这些属于引擎内部缓存及运行信息，不能匿名公开。

### 4.8 其他所有受保护端点

除明确允许的最小健康检查和合法 CORS 预检之外，
其他业务 API 均须鉴权。

检查当前真实路由注册情况，包括但不限于：

/version
/api/version
/props
/metrics
/v1/models
/v1/telemetry
/v1/usage
/v1/1cat/status
/v1/sm70/acceleration
/v1/radix_digest
/v1/sleep
/v1/wake
/v1/sleep_status
/v1/chat/completions
/v1/completions
/v1/responses
/v1/embeddings
/v1/messages
/v1/messages/count_tokens
/tokenize
/api/tags
/api/ps
/api/show
/api/v1/models

以及项目目前已有的：

- OpenAI 兼容接口
- Anthropic 兼容接口
- Ollama 兼容接口
- 模型加载及卸载接口
- LoRA 管理接口
- 缓存及调度管理接口
- 实时推理和 WebSocket 接口
- 调试及诊断接口
- 其他已有服务入口和路由别名

如果某些例子在当前版本中不存在，不要为此新增对应功能。

### 4.9 回环监听且未配置 API Key

保留现有本机免密钥运行方式，
满足个人用户的本地开发、测试及现有客户端使用需要。

此次不擅自改变无密钥本机模式已有的 CORS 来源策略。

如果发现本机免密钥模式与现有跨域策略存在安全方面的问题，
在最终报告中单独说明，提出最小改动建议，
不要在没有业主确认的情况下额外改变此项兼容行为。

## 五、Hardened 严格安全模式

### 5.1 设计目标

--hardened 是一个可选的严格鉴权及最小信息暴露模式。

适用于：

- 公网部署
- 不完全可信的局域网
- 多用户服务器
- 需要限制健康状态及运行信息访问的环境
- 对引擎及模型信息保密要求较高的部署

默认关闭。

### 5.2 所有业务接口强制鉴权

启用 --hardened 时，取消匿名最小健康检查例外。

以下四个端点同样必须鉴权：

/health
/v1/health
/api/health
/ready

所有其他业务接口均执行严格鉴权。

唯一允许的无凭据协议例外是符合现有安全策略的合法 CORS OPTIONS
预检请求。

不允许匿名 HTTP 请求读取业务健康状态、就绪状态、
产品说明、版本、硬件、模型、构建指纹或运行信息。

### 5.3 未授权行为

最终确定采用：

Hardened + 空 HTTP 401

无 API Key、错误 API Key、格式无效的认证凭据，
统一返回 HTTP 401 Unauthorized。

示例：

HTTP/1.1 401 Unauthorized
Content-Length: 0
WWW-Authenticate: Bearer

响应体必须为空。

不得返回：

- JSON 错误消息
- HTML 错误页面
- 文本错误说明
- 产品名称
- 版本信息
- 模型信息
- GPU 信息
- 运行状态
- 内部异常原因
- 任何诊断详情

允许正常 HTTP 协议运行所必需的最少响应头，
以及获准跨域请求所需的 CORS 响应头。

不同 HTTP 协议版本按照相应规范表达空响应体。

不得为追求固定响应头形式而破坏 HTTP/2 等协议兼容性。

### 5.4 明确不采用静默断开方式

以下旧方案已经取消，不要实现：

- 未授权请求直接静默断开 TCP 连接；
- 故意让客户端超时；
- 长时间挂起连接；
- 使用随机延迟模拟服务不存在；
- 未授权请求返回空 HTTP 200；
- 未授权请求返回空 HTTP 204；
- 未授权请求统一伪装成 HTTP 404；
- 通过其他方式阻止合法浏览器获得 HTTP 401 状态码。

保留明确的 HTTP 401 是为了兼容：

- Trident 浏览器 CORS 直连
- OpenAI SDK
- Anthropic SDK
- curl
- CLI
- 外部监控系统
- 已有业务客户端

客户端需要能够明确区分认证失败和普通网络连接失败。

### 5.5 鉴权执行顺序

Hardened 模式下，在应用能够处理的正常 HTTP 请求范围内，
应尽早完成鉴权。

优先顺序原则：

1. HTTP 协议正常解析；
2. 合法 CORS 预检判断；
3. API Key 鉴权；
4. 具体业务路由及方法处理；
5. 业务参数解析、模型状态判断和资源调度；
6. 正式业务执行。

未授权请求不应因为不同的业务路由、模型加载状态、
模型是否休眠、请求参数内容或推理队列状态，
获得不同的引擎业务错误信息。

对于未知业务路径和已存在业务路径，
未授权访问原则上统一返回空 HTTP 401。

正确鉴权后，保留原有的 404、405、400、422、429、503
及其他正常业务语义。

不要为了统一 API 鉴权而破坏 HTTP 协议层自身必须执行的
请求大小限制、格式检查、安全检查和资源保护。

### 5.6 未授权响应头

检查应用层主动添加的响应头。

避免未授权响应包含：

- Server: 1CatRT/...
- X-Powered-By 或类似产品标识
- 引擎版本
- Git Commit
- 构建标签
- GPU 信息
- 模型信息
- 当前排队状态
- 当前容量
- 推理性能统计
- 其他自定义运行诊断信息

保留必要的认证、协议及 CORS 响应头。

不要为了删除普通 HTTP 必需头而破坏客户端兼容性。

### 5.7 正确鉴权后的行为

Hardened 模式下，正确携带 API Key 的请求应保留完整现有能力。

包括：

- 原有模型列表
- 推理请求
- 流式 SSE
- 工具调用
- 多轮对话
- OpenAI / Anthropic 兼容行为
- 健康检查和完整就绪信息
- 监控及遥测
- 模型管理
- 休眠及唤醒
- 缓存相关业务接口
- 构建指纹
- 其他已经存在的正式接口

已有更细粒度权限控制的功能，继续遵守原权限规则。

Hardened 不改变模型生成行为，
不改变推理参数和模型默认设置，
不改变 GPU 调度、KV Cache 或采样机制。

## 六、CORS 与认证错误反馈

### 6.1 必须保持 Trident 浏览器直连兼容

Trident 生产站点：

https://ai.tarnik.au/new

现有使用方式：

用户在浏览器中填写自己运行的 OpenAI 兼容模型服务地址，
例如：

http://127.0.0.1:8080/v1

或：

http://192.168.1.100:8080/v1

并在浏览器中填写 API Key。

浏览器直接通过 CORS 请求模型服务。

模型 API Key 留在用户浏览器和引擎之间，
不需要经过 Trident 服务端。

标准模式和 Hardened 模式都必须支持这种连接方式，
前提是浏览器自身允许相应的网络访问，
且来源符合现有 CORS 配置。

### 6.2 合法 OPTIONS 预检

浏览器进行跨域 Authorization 请求前，
通常需要先执行不携带实际 API Key 的 OPTIONS 预检。

因此两种模式均须允许合法的 CORS 预检请求。

示例：

OPTIONS /v1/models
Origin: https://ai.tarnik.au
Access-Control-Request-Method: GET
Access-Control-Request-Headers: authorization

预期响应：

HTTP 204 No Content

附带当前请求所需并符合既有 CORS 来源策略的响应头。

保留既有支持的必要 CORS 请求头及方法，包括：

Authorization
Content-Type
X-API-Key
Anthropic-Version
Anthropic-Beta

以及项目当前已正式支持的其他必要请求头。

保留当前 Trident 所需的 GET、POST、OPTIONS 等方法。

不要因为 Hardened 模式而禁止正常预检。

不要将所有任意 OPTIONS 请求都等同于合法跨域预检，
需要复用或完善现有 CORS 预检判断。

预检不返回任何模型、引擎、硬件、版本或业务运行信息。

不得为了本次兼容需求擅自扩大现有 CORS 来源及方法白名单。

### 6.3 错误响应必须支持 CORS

这是一项关键验收要求。

即使正式 API 请求返回 HTTP 401，
符合 CORS 来源策略的请求也必须获得正确的 CORS 响应头。

否则浏览器 JavaScript 只能得到通用网络错误，
无法正确提示 API Key 错误。

确保相关 401、403 及其他正式 API 错误响应，
在允许的 Origin 下遵循一致的 CORS 处理。

不要通过 CORS 暴露额外敏感响应头。

### 6.4 Trident 预期交互

标准模式及 Hardened 模式均应满足：

未填写 API Key：
浏览器能够读取 HTTP 401。

填写错误 API Key：
浏览器能够读取 HTTP 401。

填写正确 API Key：
浏览器成功读取 /v1/models、
/props、/v1/telemetry 等已授权接口。

Hardened 返回的 401 响应体即使为空，
Trident 也已经能够根据 HTTP 状态码处理。

特别注意：

Trident 在模型检测时可能先尝试 Bearer 鉴权，
再进行兼容 Anthropic X-API-Key 的请求。
必须保留引擎目前已经支持的正式鉴权方式。

### 6.5 CORS 不是身份认证

不得仅凭 Origin、Referer、Host 或 User-Agent
判断客户端是否有权读取受保护信息。

即使请求来自 https://ai.tarnik.au，
也必须通过正常 API Key 鉴权。

不增加 Trident 域名免鉴权特例。
不增加 localhost 免鉴权特例，
除非实例本身明确以允许的本机无密钥方式启动。

## 七、API Key 处理与隐私要求

1. 继续使用项目已有的鉴权中间件和密钥校验实现。

2. 保留现有正式支持的鉴权方式，包括：

   Authorization: Bearer <API_KEY>
   X-API-Key: <API_KEY>

   以及当前项目已有的其他合法客户端鉴权机制。

3. 检查空凭据、无效格式和冲突凭据的处理，
   避免因为增加 Hardened 而弱化现有鉴权。

4. 不接收 URL 查询字符串中的 API Key，
   除非项目已有明确的、经过批准的特定协议要求。
   不新增这种鉴权方式。

5. 不将 API Key 写入：

   - Git
   - 普通日志
   - 异常信息
   - 终端调试输出
   - 测试报告
   - 请求追踪
   - 部署回执
   - HTTP 响应
   - 公开遥测
   - 可被其他进程直接读取的命令行参数

6. 自动化测试使用专用测试密钥。
   不得把当前真实生产密钥复制到测试 fixture。

7. 不新增用户账户体系、RBAC、管理员 API Key、
   OAuth、JWT 或其他独立身份认证框架。

8. 服务端认证失败日志不得记录原始认证请求头。
   如需记录，使用已有的安全、脱敏日志方式。

## 八、引擎构建指纹遥测

### 8.1 背景

Trident 已经实现：

- 浏览器只读引擎配置；
- 引擎版本读取；
- 模型及硬件规格探测；
- 服务端测试前配置快照；
- 测试后重新探测；
- 成绩提交时三阶段核验；
- 可持久化的测试凭据；
- 配置核验回执；
- 引擎构建登记清单；
- 主程序和后端二进制摘要比对；
- 五语言构建信息展示；
- 构建指纹随成绩保存和导出。

当前需要 1CatRT 正式提供实际运行的构建身份信息。

请严格遵守以下既定接口协议，
不要擅自重新命名、修改字段含义或改为嵌套 JSON。

### 8.2 遥测端点

使用现有：

GET /v1/telemetry

无需新增独立遥测端口。
无需新增新的 HTTP 服务。
无需新增单独的指纹查询接口。

将以下三个字段直接加入现有 JSON 顶层：

engine_build
engine_binary_sha256
engine_backend_sha256

保留现有其他字段。

### 8.3 engine_build

含义：

实际用于构建当前引擎主程序的完整 Git commit SHA。

要求：

- 字符串；
- 恰好 40 个字符；
- 小写；
- 十六进制；
- 对应真实构建所使用的源码提交；
- 不使用短 commit；
- 不使用版本号代替；
- 不使用本地部署标签代替；
- 不允许通过运行时用户填写的任意参数伪造；
- 不在进程启动后读取当前工作区 HEAD 冒充构建时 commit。

优先复用项目现有构建信息生成机制。

如需通过 Cargo build.rs 等构建期机制获取，
必须确保 Git commit 变化后能够正确触发构建信息更新。

注意区分：

- 构建引擎主程序对应的源码 commit；
- 构建完成后补充文档或部署回执的 commit；
- 部署标签；
- 上游基础版本 commit。

应报告真实构建来源，以便 Trident 在登记时正确区分。

如果当前构建存在未提交的源码修改，
不得将 engine_build 单独解读为文件与该 commit 完全一致。
在验收报告中明确说明工作区状态。

无法可靠确定构建提交时，省略该字段，
不要提供虚构的 40 位字符串。

### 8.4 engine_binary_sha256

含义：

当前正在运行的引擎主程序可执行文件的实际 SHA-256 摘要。

要求：

- 字符串；
- 恰好 64 个字符；
- 小写十六进制；
- 基于实际运行的可执行文件进行计算；
- Linux 优先基于 /proc/self/exe 等可靠运行时来源；
- 避免跟随错误的启动脚本、符号链接替代文件或后来被覆盖的路径；
- 不直接使用预期生产清单中的 SHA 作为实测值；
- 不依靠包含文件名或版本号的字符串计算伪摘要。

必须计算最终生成的实际可执行文件的 SHA-256，
不要试图在编译期将最终文件自身的 SHA 直接嵌入该文件，
避免形成构建自引用问题。

### 8.5 engine_backend_sha256

含义：

当前引擎实际加载并承担主要 GPU 推理计算的后端动态库文件
的真实 SHA-256 摘要。

当前双 V100 SM70 环境对应：

lib1cat_sm70.so

现有已知生产路径：

build/cpp/lib1cat_sm70.so

要求：

- 字符串；
- 恰好 64 个字符；
- 小写十六进制；
- 确认实际加载的计算后端；
- 优先复用项目现有动态库加载逻辑及真实加载记录；
- 如有必要，使用操作系统已有的模块映射信息进行核实；
- 避免仅根据文件名、默认目录、环境变量或工作目录猜测；
- 不得读取另一份未实际加载的同名动态库作为当前运行后端；
- 对文件被替换、路径无法确认、已删除或运行时不可读取的情况，
  不能用未经确认的文件冒充真实加载文件。

如果对应平台不存在独立 GPU 后端动态库，
或无法可靠确定实际计算后端文件，则省略该字段。

不要将主程序摘要复制给后端摘要。
不要把 CUDA 驱动库摘要作为 1CatRT 后端摘要。

如果当前平台同时加载多个不同用途的库，
请先依据真实计算后端选择明确的主要后端，
不要擅自增加未经 Trident 约定的新数组协议。

### 8.6 计算开销控制

优先复用项目已有 SHA-256 库和构建工具。

在确认实际文件后，每个引擎运行实例只计算一次摘要并缓存。

不要：

- 每次请求 /v1/telemetry 都重新计算；
- 每次聊天推理重新计算；
- 每次请求模型列表重新计算；
- 每个 token 计算；
- 每个 GPU worker 重复计算同一份文件；
- 为摘要计算增加长期后台服务；
- 增加新的网络访问；
- 将整个大文件一次性读入内存；
- 在长期持有推理相关锁时执行大量磁盘 I/O。

优先使用简单的流式文件读取和标准 SHA-256 实现。

选择适当的初始化或一次性延迟计算时机，
确保 GPU 后端已经实际加载，避免第一次获取时尚未初始化，
导致错误缓存一个永久缺失结果。

不得因为非必要的指纹计算失败而阻止正常推理服务启动。

### 8.7 遥测协议示例

下面使用当前已经验收的 P13.3 清单作为字段形式示例：

{
  "engine": "1CatRT",
  "engine_version": "2.1.0+tarnik.1",
  "model": "muse-glimmer-1.5-30b",
  "engine_build": "eba207315ee89f4e94f097e46040f55b4fdc7524",
  "engine_binary_sha256": "c56b96f3f4279a5c09f7ce1872df4336eced66f390baec02fecfbd6afbf87b06",
  "engine_backend_sha256": "f050f49552013e93e0b169a1ac5325201b7a9def240b018cd5c722b5d995bc33"
}

这是部分 JSON 示例，不代表删除其他现有字段。

特别注意：

新增本次代码并重新编译后，实际构建 commit 和主程序摘要会发生变化。

新版本必须返回真实新值。

不得为了匹配 Trident 当前登记的 P13.3 清单，
而使用示例中的旧 commit 或旧 SHA。

保留现有：

engine
engine_version
model

三个字段，并确保它们与当前服务实际运行的引擎及模型一致。

Trident 浏览器端会核对遥测中的 model、
engine、engine_version 与选定测试对象是否一致。

### 8.8 字段缺失及降级

对于无法可靠获得的指纹字段，直接省略。

不要填入：

null
unknown
N/A
空字符串
全零摘要
任意占位符
根据版本号模拟生成的摘要

不要将缺失信息伪装为实测信息。

保留其他可以可靠取得的字段。

### 8.9 隐私保护

新的构建指纹字段必须位于受保护的正式遥测接口内。

不允许匿名用户通过以下任何入口获得构建指纹：

- 匿名健康检查
- 匿名就绪检查
- OPTIONS 预检
- 未授权 HTTP 错误
- 响应头
- 公开首页
- 其他未鉴权的状态接口

不得新增以下遥测信息：

- 主程序绝对路径
- GPU 动态库绝对路径
- 本地用户名
- 主机名
- Git 仓库本地路径
- 私有仓库凭据
- API Key
- 环境变量完整内容
- 主机或 GPU 序列号
- MAC 地址
- 机器唯一标识
- 其他与构建身份无关的隐私信息

### 8.10 构建身份和远程证明的边界

SHA-256 用于准确识别文件及与 Trident 登记清单比对。

不要在文档中将它描述成远程硬件认证、
可信执行环境证明或绝对不可伪造的身份认证。

Trident 会对这些自报字段进行前后配置核验，
但目前仍然保留浏览器参与积分与可信工作站奖励的区别。

本次不实现 TPM、TEE、远程证明、代码签名基础设施、
证书中心或其他额外可信计算体系。

## 九、部署脚本和监控兼容性

检查并更新现有部署及运维脚本。

重点检查：

deploy/dual-v100-glimmer/start-server.sh
deploy/dual-v100-glimmer/lib/common.sh
deploy/dual-v100-glimmer/config.example.env
deploy/dual-v100-glimmer/check-health.sh

以及已有：

- monitor 脚本
- benchmark 脚本
- 部署脚本
- 启动等待逻辑
- 实际调用 /health、/ready、/metrics 的位置
- 其他服务管理和检查入口

已知 common.sh 中存在 api_curl()，
优先复用现有鉴权请求函数。

目前某些启动脚本直接匿名 curl /ready，
需要确认并处理 Hardened 启用后的兼容性。

具体要求：

1. 原有标准模式启动命令保持可用：

   bash deploy/dual-v100-glimmer/start-server.sh phase2-prefill-192k

2. 支持通过现有部署配置机制自主启用 Hardened。

3. 默认不启用 Hardened。

4. 配置了 API Key 后，启动脚本和有权限的监控脚本
   优先通过已有鉴权方式读取完整状态。

5. 标准模式启动等待正常。

6. Hardened 模式启动等待同样正常。

7. 读取完整监控指标的脚本必须正确携带 API Key。

8. 不将密钥直接展开到可通过进程列表读取的 curl 参数中。

9. 不修改已经存在的真实生产 API Key。

10. 不覆盖用户现有的 config.env 或删除既有配置。

11. 保持当前默认 Profile 和用户显式使用的 Profile。

12. 不改变以下与本次任务无关的参数：

    - 模型路径和模型选择
    - 上下文长度
    - Tensor Parallel
    - Prefill 分块
    - KV Cache 配置
    - 缓存槽位
    - HiCache
    - CUDA Graphs
    - SM70 GPU 内核
    - Thinking 设置
    - Cache salt
    - 推测解码
    - 现有性能优化开关

13. 不改变 P13.3 已验收的其他运行行为。

## 十、安全边界和公网部署说明

Hardened 模式的目标是严格访问控制和最小信息暴露。

它不承诺：

- TCP 端口无法被发现；
- HTTP 层能够隐藏操作系统的 TCP 握手；
- 自动提供 TLS；
- 自动实现防火墙；
- 自动实现 VPN；
- 使未加密 HTTP 传输变得安全；
- 自动阻止全部网络攻击。

请在相关文档中明确说明：

1. 公网传输应使用 HTTPS 或其他受保护的加密通道。

2. 需要隐藏原始服务监听端口时，
   应采用防火墙、VPN、反向代理、受保护隧道等网络层措施。

3. 可采用 1CatRT 仅监听 127.0.0.1，
   配合 HTTPS 反向代理或 Cloudflare Tunnel 的部署方式。

4. 不得因为本次实现擅自修改用户宿主机的防火墙、
   SSH、网络路由、Cloudflare、DNS、系统权限或其他网络基础设施。

5. 不为此新增独立网络服务或运维组件。

## 十一、自动化测试要求

测试应优先复用仓库现有测试框架和 fixture。

保留原有行为测试。
不要为了让新测试通过而删除现有有价值的测试。

对于功能行为发生变化的旧断言，应根据新的正式规格更新，
同时覆盖修改前发生的问题。

至少覆盖以下测试范围。

### 11.1 启动校验

覆盖完整的八种启动组合：

回环 / 无 Key / 标准：允许
回环 / 有 Key / 标准：允许
回环 / 无 Key / Hardened：拒绝
回环 / 有 Key / Hardened：允许
非回环 / 无 Key / 标准：拒绝
非回环 / 有 Key / 标准：允许
非回环 / 无 Key / Hardened：拒绝
非回环 / 有 Key / Hardened：允许

增加必要的地址解析测试：

- 127.0.0.1
- 127.0.0.2
- ::1
- localhost
- 0.0.0.0
- ::
- 普通局域网地址
- 非回环 IPv6
- 项目支持的 IPv4-mapped IPv6
- 空 API Key
- 仅空白 API Key

不需要为了测试实际对公网开放服务端口。
优先使用已有的纯函数检查、隔离监听和本地测试环境。

### 11.2 标准模式接口测试

针对各个实际存在的相关端点，验证：

- 无 Key；
- 错误 Key；
- 正确 Key；
- Authorization Bearer；
- X-API-Key；
- 合法 OPTIONS 预检；
- 允许来源下的错误响应 CORS 头。

重点验证：

/health
/v1/health
/api/health
/ready
/metrics
/v1/radix_digest
/version
/props
/v1/models
/v1/telemetry
/v1/1cat/status
/v1/sm70/acceleration

验证匿名健康响应严格限制在约定范围内。

验证已鉴权响应仍保留原有完整能力。

### 11.3 Hardened 模式接口测试

验证：

- 无 Key 时全部业务接口返回 HTTP 401；
- 错误 Key 时全部业务接口返回 HTTP 401；
- 响应体字节长度为 0；
- 正确的 WWW-Authenticate 认证提示；
- 合法 CORS 错误响应头；
- 未授权请求不泄露产品、版本、模型、硬件和运行状态；
- 未授权访问未知业务路径不会获得详细的引擎路由信息；
- 正确鉴权后恢复正常 API 行为；
- 正确鉴权后完整健康检查正常；
- 正确鉴权后 /metrics 正常；
- 正确鉴权后 /v1/radix_digest 正常；
- 合法 CORS OPTIONS 无需实际 API Key，返回 204；
- 已有 WebSocket 或其他正式访问入口继续遵守相应鉴权要求。

使用自动化测试断言真实状态码、响应正文及必要响应头，
不要只通过阅读源码推断测试通过。

### 11.4 浏览器 CORS 实际兼容测试

使用隔离浏览器上下文或项目已有的浏览器自动化测试环境。

模拟 Trident 的实际请求：

Origin：
https://ai.tarnik.au

API 地址：
隔离环境中的本机测试端点。

分别验证标准模式和 Hardened 模式下：

A. 合法预检成功。

B. 不填写 API Key：
   JavaScript fetch 能够获得 HTTP 401 状态码。

C. 填写错误的 API Key：
   JavaScript fetch 能够获得 HTTP 401 状态码。

D. 填写正确的 API Key：
   JavaScript fetch 能够读取模型列表。

E. 正确鉴权后能读取：

   /props
   /v1/telemetry
   /v1/1cat/status

F. 正确鉴权后流式请求可以正常工作。

G. 错误响应不会因为缺少 CORS 响应头而只表现为
   TypeError: Failed to fetch。

如果当前测试环境无法完成真实 HTTPS Origin 下的完整浏览器测试，
应尽可能完成本地隔离的跨域浏览器测试和 HTTP 预检矩阵，
并在最终报告中准确区分已验证部分和未验证部分。

不要向生产 Trident 排行榜提交测试数据。

不要把真实生产 API Key 交给外部网站或测试服务。

### 11.5 构建指纹测试

验证：

- engine_build 为完整 40 位小写 Git SHA；
- engine_binary_sha256 为 64 位小写 SHA-256；
- engine_backend_sha256 为 64 位小写 SHA-256；
- API 返回的摘要与独立文件测量一致；
- 实际加载的 SM70 动态库与被测文件一致；
- 重复请求获得相同结果；
- 多次遥测查询不会反复读取并计算二进制摘要；
- 主程序变化后使用真实的新摘要；
- 无法可靠取得的字段正确省略；
- API Key 不正确时无法读取指纹；
- 匿名健康检查响应不包含指纹；
- 不泄露文件路径及其他敏感信息；
- 原有 engine、engine_version 和 model 保持正确。

不能只用预先写好的模拟 SHA 字符串就宣称真实二进制验证通过。

### 11.6 容量、性能及行为回归

重点确认：

- 正常推理功能没有退化；
- 流式 SSE 行为没有退化；
- 首 token 行为没有退化；
- 不重复计算文件摘要；
- 不为未授权请求启动模型推理；
- 不为匿名健康检查采集不必要的详细硬件和运行信息；
- 不增加 GPU 推理热路径开销；
- 不改变多卡识别；
- 不改变缓存隔离及 Cache salt 行为；
- 不改变原有 Thinking 策略；
- 不改变现有默认配置；
- 不改变模型推理结果和采样设置。

如果具备隔离 GPU 实测条件，使用项目已有基准测试对照验证。

如果 GPU 正被生产服务使用，不要为测试擅自停止它，
不要启动竞争显存的第二个大型模型实例。

不能将未执行的真实 GPU 性能回归测试标记为通过。

## 十二、构建、生产保护和版本管理

1. 使用项目现有安全构建与验收流程。

2. 当前生产版本及其回滚能力必须保留。

3. 不得覆盖或删除以下正在使用或已经验收的文件：

   - 当前生产 onecat 可执行文件
   - 当前生产 lib1cat_sm70.so
   - 当前 production.json
   - 已验收的部署标签
   - 既有回退文件
   - 用户实际 config.env

4. 新构建优先使用项目已有候选构建目录或隔离输出路径。

5. 构建前核实默认 Cargo 输出路径是否会覆盖当前生产二进制，
   如存在覆盖风险，使用安全的隔离构建输出。

6. 不擅自停止、重启、替换当前生产引擎。

7. 不擅自上线新生产版本。

8. 不修改用户未要求修改的上游版本策略。

9. 保留当前 engine_version 的既定版本管理方式。
   如本次需要修改版本号，先依据项目现有正式版本规则处理，
   不要仅仅为了获得一个新的构建指纹就修改版本号。

10. 引擎构建指纹和公开语义版本相互独立。

    同一个 engine_version 下允许存在不同 Git Commit、
    不同编译参数及不同二进制摘要。

11. 按现有项目交付流程记录可复现的构建来源和测试证据。

12. 新候选构建验收完成后，生成独立的候选构建清单，
    不覆盖当前生产清单。

13. 不修改 Trident 的构建登记清单。
    将候选构建清单交给业主，由 Trident 侧单独核验和登记。

14. 如果当前会话已有明确授权的提交、推送流程，
    按项目约定执行。
    否则不要擅自推送、合并或者发布生产标签。

## 十三、Trident 构建登记所需交付物

本次 1CatRT 修改和验收完成后，
请提供一份可以直接交给 Trident Agent 的候选构建清单。

建议 JSON 格式如下：

{
  "engine": "1CatRT",
  "engine_version": "<实际引擎版本>",
  "engine_build": "<实际40位源码Git commit>",
  "engine_binary_sha256": "<实际主程序64位SHA-256>",
  "engine_backend_sha256": "<实际GPU后端64位SHA-256>",
  "build_tag": "<实际候选构建标签>",
  "backend": "<实际计算后端>",
  "profile": "phase2-prefill-192k",
  "validation": "<实际验收状态>"
}

上述 JSON 是构建交接清单。

其中只有以下三个字段是本次要求加入 /v1/telemetry 的新增字段：

engine_build
engine_binary_sha256
engine_backend_sha256

build_tag、profile、validation 等交接信息，
无需额外加入公共遥测接口。

提供以下核对证据：

- 构建对应的真实 Git Commit；
- 构建时是否存在未提交源码；
- 主程序独立 SHA-256 校验结果；
- 后端动态库独立 SHA-256 校验结果；
- 确认实际 GPU 后端文件的依据；
- API 返回摘要与独立校验值的逐项比较；
- 实际脱敏后的 /v1/telemetry 返回样例；
- 当前构建使用的编译目标和后端架构；
- 已执行的真实测试和未执行的测试。

不得虚构构建身份、验收结果或摘要值。

## 十四、最终汇报格式

最终使用简体中文报告。

至少包括：

1. 总体结论
   - 哪些功能已完成；
   - 哪些功能受条件限制尚未完成。

2. Git 状态
   - 当前分支；
   - 修改前 HEAD；
   - 修改后 HEAD；
   - 提交 SHA；
   - 是否推送；
   - 是否存在未提交修改；
   - 是否保留其他 Agent 的工作。

3. 修改文件清单
   - 每个主要文件修改的目的；
   - 关键鉴权和遥测实现位置。

4. 启动参数及实际用法
   - 回环免密钥模式；
   - 标准 API Key 模式；
   - Hardened 模式；
   - 双 V100 Glimmer Profile 的使用方法。

5. 启动安全矩阵
   报告八种组合的实测结果。

6. HTTP 鉴权测试矩阵
   分别报告标准模式和 Hardened 模式下：

   - 未携带 API Key；
   - 错误 API Key；
   - 正确 API Key；
   - OPTIONS 预检；
   - CORS 401 响应；
   - 健康检查；
   - 监控接口；
   - 版本及遥测；
   - 推理及管理接口。

7. 构建指纹结果
   提供实际构建清单及 SHA-256 独立核对结果。

8. Trident 联调兼容性
   - 能否继续 CORS 连接；
   - 浏览器能否读取 API Key 错误状态；
   - 三个指纹字段是否符合既定协议。

9. 测试结果
   - 自动化测试；
   - 构建测试；
   - 隔离 HTTP 实测；
   - 浏览器测试；
   - GPU 及性能回归；
   - 跳过或未执行的项目及原因。

10. 部署状态
    - 当前生产引擎是否保持运行；
    - 原生产文件是否保持完整；
    - 是否存在新的候选构建；
    - 候选构建位置；
    - 当前回退版本是否保留；
    - 是否实际部署。

11. 单独提供一段可直接转交 Trident Agent 的交接信息，
    包括新版本实际构建 commit 和两个 SHA-256，
    供 Trident 独立核验并登记。

## 十五、最终验收标准

本次工作最终应实现：

默认模式：

- 兼容普通个人电脑无密钥回环运行。
- 非回环监听强制要求 API Key。
- 配置 API Key 后只允许匿名最小健康检查和就绪检查。
- 其他全部有实际价值的运行信息均需要鉴权。
- 正确鉴权后保留原有完整功能。

Hardened 模式：

- 默认关闭，由用户自主开启。
- 无论监听地址如何，必须配置 API Key。
- 所有业务信息和运行状态都必须鉴权。
- 无 Key 或错误 Key 统一返回空 HTTP 401。
- 保留合法的 CORS OPTIONS 预检。
- Trident 能够正确提示 API Key 错误。
- 不通过匿名响应泄露引擎身份、版本、硬件和运行状态。

引擎构建指纹：

- 返回实际构建 Git commit。
- 返回实际运行主程序 SHA-256。
- 返回实际加载 GPU 计算后端 SHA-256。
- 与 Trident 现有协议完全兼容。
- 文件摘要只计算一次。
- 不引入推理热路径性能开销。
- 不泄露本机路径及敏感信息。
- 不通过自报摘要宣称绝对可信的远程硬件认证。

保持实现简单、可维护、可验证、可回退。

请直接开始执行以上工作。
