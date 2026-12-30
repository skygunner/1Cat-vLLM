# 1CatRT · 12 月 30 日审计整改与 P13.4 交接

核对时间 2026-12-30 13:55 +10:00。唯一开发分支 `dev`，整改前基线 `f47d5cd11ea185cadad15727346d063ac4f125a9`。提交与推送状态以 `git log -1` 和 `git ls-remote fork refs/heads/dev` 为准。P13.4 仍为生产版本，两个文件摘要核对通过。8080 无监听，双卡各 5 MiB、250 W。未部署、未启动生产，未改 Trident。

## 审计与验收

- [15 项整改及验证](docs/fork/evidence/audit-2026-12-30.md)第 8 至 10 节依次记录离线、150 W 和 250 W 结果。主工作树外的四个贡献审查工作树未动。审计前本地改动见报告第 1 节，原始副本在本地 `build/audit-cpu.np3XcsEm/prior.tar`，勿覆盖后续工作。
- Rust 工作区 1,604 项通过、28 项忽略。每卡 250 W 下 D128 与标准、Hardened 单服务前缀检查通过。实际运行的是提交前的隔离构建，程序及库 SHA-256 见报告第 10 节。完整 Nightly、带基线的 3% 回退和部署脚本实机启停未验证。
- **尚未通过硬件验收**。先对照本地 `build/verify250.jOmSuySG/pair3/paired.json`，区分算术题推理序列分叉、同分块 top-5 对数概率差 0.087401、两端各 67 个非空闲 KV 块。检查可回收缓存与实际占用的统计口径。13 组独立冷暖进程只做数值诊断，冷命中均为零。
- 再对比 `std2/`、`hard1/` 的 HTTP 与前缀负载和 `profile.json` 的固定宽度基准。HTTP 两轮各答对 4 题，时钟中位数低于 1,350 MHz。保持现行阈值、D128 加速比和 3% 容差，按负载评估时钟门槛。普通启动与性能验收的功率要求不同。

## P13.4 历史状态（05:08 +10:00，非本轮在线检查）

- 本地和 fork/prod 及注解标签 `dual-v100-glimmer-p13.4` 的构建均为 `a5a87869d4334bf69de0891bbfeecfa6413d9a47`。当时的 dev 为 `8fdd22e9835772ec25740061d4bd602fb76a0bcd`。`forkctl.sh check`、`deployed` 和 `remote` 均通过。私有回退目录 `build/p13-production/hardened-p13.4/rollback/` 保存 P13.3 程序、库、启动文件、配置和清单。回退前校验 SHA256SUMS 并成对恢复，切换 profile 无法回退二进制。旧 P13.3 标签留在本地。
- 8080 无监听，无 onecat 进程。默认 192K、C1、TP2、INT8 KV、动态 DFlash2。私有配置未变，Hardened 默认关闭。非回环监听必须有密钥，严格模式无论地址均要求密钥。监控须带密钥，合法 CORS 预检可匿名，严格模式鉴权失败返回空 401。生产与隔离验收见 [P13.4 回执](docs/fork/evidence/p13.4.md) 和 [登记清单](docs/fork/evidence/p13.4.json)。Rust 1596 通过、28 忽略；CTest 67 通过、2 项四卡跳过。未做生产在线测试。

## P13.3 历史验收边界

Chat 顶层 `cache_salt` 限定 KV 复用范围，不改变输入。新组首测必须零命中，同组命中还要求可恢复的检查点。双 V100 首版 `c541c1c131` 的 1K 至 256K 长测中，25 组首测全零，重测全命中。最终安装版补路由、PD 与计量修正，验证 JSON、SSE、普通与推测解码、取消及 32K 对照，未重跑完整长测。工作区测试记录 1589 通过、0 失败、28 忽略。多机与长期泄漏未实测。见 [验收](docs/fork/evidence/cache-salt.md)、[485 条记录](docs/fork/evidence/cache-salt.csv)和[安装回执](docs/fork/evidence/p13.3.md)。

接手先只读核对 `git status -sb`、部署校验和 `ss -ltnp 'sport = :8080'`，按当前 PID 查可执行文件，简报后等待指令。勿沿用历史授权切换服务、推送或另建工作树。
