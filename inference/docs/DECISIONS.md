> 本文从 v2 设计工作区迁入，保留设计、阶段裁决与历史状态。当前代码入口及两人协作方式见 [文档导航](README.md)，可执行命令见 [使用说明](usage.md)。未发布的本地实验与任务书出处见删除前固定 Git 提交中的 [历史引用索引](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md)，其出处保留。

本文记录当时的配置、命令和验收范围。现行命令与目录管理规则见[使用指南](usage.md)。


# 决策记录（DECISIONS）

> 所有"已定"与"待定"事项的唯一登记处。设计文档中任何标注为决策的内容都应在此有条目。
> 格式：D = 已定决策；Q = 待用户拍板的问题。

## 已定决策

### D1 — 参照 nsys 的"schema 即产品"，但扩展为三合一

**日期**：2026-10-09
**决策**：v2 的核心资产是事件 schema，而非任何一段采集或分析代码。与 nsys 不同之处：同一条关联链上额外承载**数值**（tensor 事件）与**路由**（FlagGems 命中/回退），使性能、精度、故障三类诊断共用一套数据。
**理由**（**2026-10-10 修订**：原理由称"`.nsys-rep` 的表结构稳定"，这是事实错误 —— NVIDIA 公开文档说明导出的 SQLite schema 会随版本变化，并为此提供了版本标识与迁移说明。结论不变，但理由须换成下面这条）：nsys 可长期演进的原因不是表结构从不变，而是**采集与分析之间存在一份公开、带版本、自描述的契约**：采集器与 UI 各自换代时，两侧只需各自遵守该契约的当前版本，不需要知道对方的实现。我们要的是同一件事 —— 不是"schema 永不变"，而是"schema 的变更受控且可被读取方识别"（版本见 [03 §8](03-event-schema.md)）。
而我们的需求（R52 精度 + R53 性能 + R31 回退 + R32 故障）如果各做一套采集，关联无法互通，无法回答"误差大的算子是不是刚好是回退的那个"。
**影响**：[02](02-architecture.md) P1、[03](03-event-schema.md) 全文。

### D2 — attach 为第一优先，而非后置

**日期**：2026-10-09（**修订**：当日早些时候的草案把 attach 列为后置能力）
**决策**："不改被测代码即可观测"是第一优先能力，与内置运行器同期交付，不是后续增强。`record --seal` 作为并列模式存在。
**理由**：500 个模型的接入成本是本项目成败的关键；attach 决定了工具能否观测 vLLM 这类我们不控制的进程。若后置，早期架构会围绕"工具自己发起前向"设计，再加 attach 就要动地基。
**影响**：[02 §3/§4](02-architecture.md)、[05](05-probes-and-vendors.md)、[09](09-cli-and-campaign.md)。
**约束**：禁止出现 seal 专用探针（[02](02-architecture.md) P7）。

### D3 — 历史产物不兼容，全部重新生成

**日期**：2026-10-09
**决策**：v1 的 `oracles/`、`performance_baselines/`、`result/` 不迁移、不做格式转换。需要的数据在 v2 中重跑。
**理由**：v1 产物的形状与分析代码耦合（[01 §2.3](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/01-diagnosis.md)），做兼容层等于把旧结构带进新地基。重跑的成本远低于维护兼容层的长期成本。
**影响**：[01 §4](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/01-diagnosis.md)；`retention.py`、`report_replay.py`、`repack-reference` 不迁移。

### D4 — schema v1 一次性包含全部事件类型，不分期冻结

**日期**：2026-10-09
**决策**：第一版 schema 即定义 13 类事件（`meta`/`sig`/`span`/`op`/`opsum`/`route`/`compile`/`kernel`/`memop`/`comm`/`counter`/`tensor`/`health`），允许某些类型在早期阶段"已定义但无探针产出"。
**理由**：新增字段便宜，新增**关联语义**昂贵。tensor/route/health 若后补，会反向污染已有事件的关联设计，并导致历史数据全部重生成。
**影响**：[03 §1](03-event-schema.md)、[10](10-roadmap.md) 的阶段划分（类型定义早于探针实现）。

### D5 — 新建 inference_v2，与 v1 并行演进

**日期**：2026-10-09
**决策**：不在 `inference/` 内原地重构，新建 `inference_v2/`。v1 保持可用直到 P6 的退役条件满足。
**理由**：v1 在当前 4 模型 2 设备范围内是可用的生产工具，原地重构会有较长的不可用期；并行演进允许随时对比两者结论以验证 v2 的正确性。
**代价**：一段时间内两套代码并存。
**影响**：[10 P6](10-roadmap.md) 的退役条件；[12 §1](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/12-codex-handoff.md) 禁止修改 v1。

### D6 — 新增 `opsum` 聚合事件类型

**日期**：2026-10-09
**决策**：在核心五类之外增加 `opsum`（按 scope×sig×route 的周期聚合），作为 dispatch 探针 `summary` 等级的产出。`opsum` 不参与关联链。
**理由**：自回归生成每 token 触发数千次 aten 调用，逐次记录 `op` 的开销会让性能数字失真（N1），且长稳运行下事件量无上限。
**影响**：[03 §4.3b](03-event-schema.md)、[05 §2.1](05-probes-and-vendors.md)、[07 §2](07-analyzers-and-reports.md) 的 `coverage.op_granularity`。
**约束**：分析器必须同时处理 `op` 与 `opsum` 两种来源并标注粒度。

### D7 — 回退原因与关联状态必须是枚举

**日期**：2026-10-09
**决策**：`route.reason`、`route.decision`、`link.status` 全部为封闭枚举；自由文本只能进 `detail`，分析器不得解析 `detail`。
**理由**：R47 要求回退原因可聚合，R18/R22 要求区分算子级/实现级/芯片级。自由文本无法满足。
**影响**：[03 §4.4](03-event-schema.md)、[04 §2](04-correlation.md)。新增枚举值走 minor 演进，读取方把未知值归入 `other`。

### D8 — v1 的 preview 阶段降级为分析器产物

**日期**：2026-10-09
**决策**：取消独立的 preview 搜索流程（v1 的 5 个模块）。FlagGems 不可用算子清单由一次普通 run 的 `route.coverage` 分析器给出；隔离验证作为分析器驱动的二次 run。
**理由**：有了 `route` 事件后，一次 run 即可得到全部回退项与原因，不再需要逐算子开关搜索。
**影响**：[01 §4](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/01-diagnosis.md)、[07 §3.2](07-analyzers-and-reports.md)、[09](09-cli-and-campaign.md)（少一个顶层命令）。

### D9 — CLI 按动词扩展，固定 5 个顶层命令

**日期**：2026-10-09
**决策**：`record` / `report` / `campaign` / `watch` / `inspect`。新增分析能力只增加分析器名或预设，不增加顶层命令。
**理由**：v1 的 10 个命令是按分析种类长出来的，命令数随能力线性增长（[01 §2.4](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/01-diagnosis.md)）。
**影响**：[09](09-cli-and-campaign.md)。

**2026-11-25 单卡工作流增补。** 新增顶层动词 `init` 与 `run`。`init` 从安装包生成配置，`run` 把 Schema v1 的 `single` 任务编译为既有采集、校验、runner 和报告命令，并记录各步骤实际产物。任务执行状态与报告证据状态分别保存。首批模板为 quickstart、custom-script 和 cpu-demo。[使用示例](usage.md#单卡工作流)

**2026-11-25 对照与双卡增补。** 同一入口支持 `compare` 模式和 `single` 的 TP2 场景，增加 compare 和 tp2 两份模板。Oracle 接受同类 Store 或完整组，性能报告按可核对的共同计时口径比较。工作流沿用实际采集、launch、inspect 和报告命令。组报告按显式 rank 核对 runner 和 Store 的原始身份，并保留双方已知的组件源码摘要。[使用示例](usage.md#双卡与对照)

**2026-11-25 计算图与批量运行增补。** 三批场景验收完成后，冻结工作流 Schema v1 的四种模式和七份模板。`export` 调用独立 CPU 导出器，使用图包 manifest 中的格式、验证和文件记录。`batch` 将内联、内置或外部名册交给原生 A/A 驱动，沿用逐模型身份、passed/failed/blocked 计数及退出码。复跑使用新的输出目录，并按原始来源定位输入。[使用示例](usage.md#计算图与批量运行)

### D10 — 先做 Spike-C，再冻结 schema

**日期**：2026-10-09
**决策**：在任何主包代码之前执行 CANN 算子级关联验证（[11](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/11-spike-cann-correlation.md)），其结论回填 [03](03-event-schema.md)/[04](04-correlation.md) 后才冻结 schema。
**理由**：host→device 关联是架构的最大未知（[02 §9](02-architecture.md)）。v1 只验证到模块级与 HCCL，Triton kernel 路径从未验证。若冻结后才发现做不到，`kernel.link`、`ext` 键、分析器归因口径全部返工。
**影响**：[10 S1](10-roadmap.md)、[12 §8](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/12-codex-handoff.md)。

### D11 — schema 分三层冻结，不是一次性整体冻结

**日期**：2026-10-10
**决策**：schema 的冻结粒度分三层，各层的变更代价与审批不同：

| 层 | 内容 | 冻结时点 | 变更方式 |
|---|---|---|---|
| **L-核心** | 信封字段、13 类事件的集合、`corr` 语义、`link.status`/`segments` 语义、时钟与 id 命名空间规则 | **随 P0 开工冻结** | 只能 major；需新建 D 条目 |
| **L-字段** | 各事件类型的具体字段集与枚举值 | P0 结束时定为 `1.0` | 加字段/加枚举值走 minor；**不删、不改已有字段语义** |
| **L-厂商** | `ext` 键、厂商关联规则 id、能力矩阵取值 | **不冻结** | 随厂商接入自由增加，不影响 schema 版本 |

**理由**：[D4](#d4--schema-v1-一次性包含全部事件类型不分期冻结)"类型齐全"的判断成立，但"类型齐全"不等于"字段已验证"。截至本日，只有 CANN 一家的 `op→launch→kernel` 链路有实测证据（[Spike-C](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/11-spike-cann-correlation.md)），`tensor`/`health`/`compile` 三类**尚无任何实测**。若把三层一起冻结，第二家厂商（[Q3](#q3--第二家厂商选哪个) = 平头哥）接入时必然触发 major，而真正该稳定的只是 L-核心。反过来，若因为"还没全验证"而推迟冻结 L-核心，关联语义会在 P0 期间反复漂移，这正是 [D10](#d10--先做-spike-c再冻结-schema) 要避免的。
**影响**：[03 §8](03-event-schema.md)、[10 S1/P0](10-roadmap.md)、[12 §8](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/12-codex-handoff.md)。
**约束**：L-核心的任何改动都必须先改 PLAN 正文再改代码（[12 §7–8](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/12-codex-handoff.md)）；codex 不得自行变更 L-核心。

### D12 — 关联降级是二维的（主机归因 × 设备链接）

**日期**：2026-10-10
**决策**：取消一维的 A/B/C 级别。降级状态为 `link.segments = {host_attr, device_link}`，各取 `ok`/`broken`/`not_applicable`，映射为 A（ok/ok）、B+（broken/ok）、B（ok/broken，仅 kernel 名可用）、C（broken/broken）。完整定义见 [04 §6](04-correlation.md)。
**理由**：`op→launch`（前段）与 `launch→kernel`（后段）由**不同机制**保证，可以独立失效。[Spike-C](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/11-spike-cann-correlation.md) 实测的 `TASK_QUEUE_ENABLE=1` 且无 Enqueue/Dequeue 桥的情形恰好落在"前段断、后段通"：设备侧 8,016 个 kernel 的耗时完全可用，只是无法归因到层。一维级别会把这种情形与"两段全断"一起判成 C 而丢弃可用数据。原 [11 §2](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/11-spike-cann-correlation.md) 的"H-A/H-B/H-C 任一成立即 A 级"判据在逻辑上不成立（H-A/H-B 只闭合后段，H-C 只闭合前段），已作废。
**影响**：[03 §4.8](03-event-schema.md)、[04 §6](04-correlation.md)、[07 §2](07-analyzers-and-reports.md)、[11 §2](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/11-spike-cann-correlation.md)。
**约束**：**C 级不得按主机 span 窗口切分设备时间**（实测 20 个 fixture 中有 511 个 kernel 的起始时刻晚于其主机标记的结束时刻），该情形下层耗时报"不可得"。
**修订（2026-10-11 第二轮，[D15](#d15--t1t3-之后的契约回填r1r8)）**：段状态与级别**逐事件**判定，不是 run 级标签；`ok` 要求归属唯一，两个候选各有完整链仍是 ambiguous。设备事件只有 A / B+ / C 三种，B 是主机侧 launch 记录的级别；run 级报 `level_distribution` 与 `launch_attr_ratio`。H4 为独立能力位 `kname_aggregate`。

### D13 — 工具不改变被测系统的运行配置

**日期**：2026-10-10
**决策**：`VendorAdapter.required_env()` 必须返回空。采集不得为了让自己好关联而修改被测进程的运行时开关；实际生效的开关值记入 `meta.env`，并据此选择关联规则。v1 草案中"强制 `TASK_QUEUE_ENABLE=0`"的要求**取消**。
**理由**：被测配置是被测对象的一部分，改了它测的就不是用户要测的系统（与 [D2](#d2--attach-为第一优先而非后置) 的 attach 第一优先直接冲突 —— attach 根本没有改环境的机会）。[Spike-C](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/11-spike-cann-correlation.md) 证明强制关闭并无必要：queue=1 下通过 `Enqueue → Dequeue` 的 `correlation_id` 桥，8,016 个 kernel 全部关联成功。另：`TASK_QUEUE_ENABLE` 与 `TRITON_ENABLE_TASKQUEUE` 是两个互相独立的开关，必须分别记录实际值。
**影响**：[05 §4.1](05-probes-and-vendors.md)、[04 §3](04-correlation.md)。

### D14 — 扰动按指标类分流，不是整份 run 的布尔标签

**日期**：2026-10-10
**决策**：`coverage.perturbed: bool` 改为 `coverage.perturbation` 结构，分别标注设备侧与主机侧指标。设备侧时长单次 run 即可报告；主机侧时长须有同配置无标记基线。详见 [07 §2.1](07-analyzers-and-reports.md)。
**理由**：[Spike-C](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/11-spike-cann-correlation.md) 的 17 组配对实测，单 kernel 设备时长之比 0.926–1.034，而端到端之比 0.97–3.86。把两者绑在一个布尔上，要么让可用的设备数据被判为不可信，要么让被放大 3.9 倍的端到端数字被当作可信。另：采集开销是 per-workload 的（微基准 M1 高达 3.9×，真实模型 M3 为 1.13×），不是工具常数，禁止跨 workload 外推校正。
**影响**：[05 §3](05-probes-and-vendors.md)、[07 §2.1](07-analyzers-and-reports.md)、[09](09-cli-and-campaign.md) 的配对调度。
**修订（2026-10-11 第二轮，[D15](#d15--t1t3-之后的契约回填r1r8) R7）**：上文「设备侧时长单次 run 即可报告」只成立于「报告观测值」这一层。17 组对照只证明**那些配置**下的设备时长稳定，不能推出设备指标天然无扰动 —— tensor 探针、通信等待、并发调度都可能改变设备侧行为。现规定：设备时长是「该采集配置下的观测值」；`perturbation.host`/`device` 各取 `present`（有扰动证据）/ `controlled`（有同配置对照）/ `not_evaluated`（默认），**不设「无扰动」值**；分析器 `status` 只看数据完整性，不由扰动标注推出。

### D15 — T1–T3 之后的契约回填（R1–R8）

**日期**：2026-10-11（第二轮）
**背景**：codex 执行了 [T1–T3](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-e29c4a8c676e) 并提交 [review](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-1bb29bac8d48)。设计者审核结论：

| 任务 | 审核结论 |
|---|---|
| T1 分段消融 | 实验有效，**设计门禁未通过**。X7 复现了真实缺陷：两个不同调用的 launch 共享同一 `connection_id` 时，spike linker 因「候选不唯一」整体跳过该规则，flow 规则先成功，冲突消失，报成 `linked`（I6 失败 25 次）；280 次执行全部缺 `segments`/`level`。另外门禁本身不够格：退出码不看 segments/level 预期；全部 baseline 都是全 linked，白名单（I4）从未被测到；I1 的分母来自旧 parser 自己选出的行 |
| T2 形状分类 | 90 条 mismatch 都得到了有证据的语义解释（C2 广播 32、C3 辅助 kernel 57、C6 参数顺序 1），这一点成立。但 `triage.py` 把 C5 的两个判据输入在构造时固定为 `False`，**「C5=0」只说明未检出，不说明检出能力**。151 条 unavailable 中 143 条是 TensorList 未递归采集，是确定的探针缺口 |
| T3 口径修正 | 有效。它同时揭示：PLAN 中 51.7% 的用法是设计者的错误（见下表 R5） |

review 的 R1–R8 逐条核对后**全部采纳**；正文按下表修改。

**决策**：

| # | 问题 | 裁决 | 去向 |
|---|---|---|---|
| R1 | linker 按优先级取第一条成立的规则，冲突被吞掉；级别属于哪个粒度没有定义 | **候选并集**：每条规则都算，同 corr 合并、不同 corr 保留为 `ambiguous`；「一个候选 + 一条归属未知的 launch」也是 `ambiguous`；结果与规则顺序、输入顺序无关。**级别逐事件判定**，设备事件只有 A / B+ / C，B 属于 launch 记录，run 只报分布 | [04 §3.6](04-correlation.md#36-linker-算法候选并集与判定)、[04 §6](04-correlation.md#6-降级与可信度两段链路四个级别)、[03 §4.8](03-event-schema.md#48-kernel--memop--设备执行)；附录 A #9、#10 |
| R2 | 「分片头部写全部 sig」做不到；`seq` 只在取号时有序，落盘可乱序；尾读用 `last_ts` 判断读完 | **可解码不变式**（同一分片内 sig 先于引用它的事件），由写盘线程惰性写出；字典有预算。`seq` 取号与入队/丢弃计数同一临界区；控制记录不带 `seq`。`drop_report` 累计、周期写出，未正常关闭时报下界 + `tail_unknown`。尾读按 `records` 判断读完 | [03 §2](03-event-schema.md#2-事件信封)、[03 §4.2](03-event-schema.md#42-sig--算子调用签名字典)、[03 §6.3–6.4](03-event-schema.md#63-写入丢弃与崩溃)、[08 §3](08-online-and-fault.md#3-在线尾读协议)；附录 A #2、#16–#18 |
| R3 | 多机时 `writer_id` 取 rank，同 rank 的被测进程与 counter 进程冲突，重启后复用；多 writer 同改 manifest 会互相覆盖 | writer = 进程实例，`writer_id` run 内唯一、不复用、与 rank 无关；分片按 writer 分目录；**每个文件只有一个写者** | [03 §3](03-event-schema.md#3-corr关联-id)、[03 §6.1–6.2](03-event-schema.md#61-目录布局)、[05 §2.2](05-probes-and-vendors.md#22-counter-探针为什么是独立进程)；附录 A #1、#19 |
| R4 | 信封要求 `ts` 必填，§5.2 又要求时钟不成立时不写 `ts` | `ts` 为 `int\|null`，信封新增 `clk`；`ts=null` 的事件照常写出、留在一切分母中、不参与时间排除 | [03 §2](03-event-schema.md#2-事件信封)、[03 §5.2](03-event-schema.md#52-时钟来源)、[04 §3.6](04-correlation.md#36-linker-算法候选并集与判定)；附录 A #5 |
| R5 | 51.7% 被当成单 run 的时间覆盖率；`marked_scope_ratio` 本身不可算 | 关联指标按集合 R/E/X/A/L 定义（`linked_count_ratio`、`linked_time_ratio`、`import_completeness`、`dur_missing`）；**取消 `marked_scope_ratio`**，采集范围报 `profiled_window`；跨 run 统计量一律带 `campaign_` 前缀 | [04 §2](04-correlation.md#2-关联状态)、[07 §2](07-analyzers-and-reports.md#2-coverage每个结论自带的可信度)；附录 A #12；[T6](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-19c0f007c655) |
| R6 | sig 没有容器递归规则（TensorList 漏采会重演）；`sid` 去了设备，sig 记录却仍含设备 | **规范参数树**（参数路径 + 节点类型，容器递归，`None` 也是节点），`sid` 算法冻结；签名中不含任何设备信息，设备记在 `op.dev` | [03 §4.2](03-event-schema.md#42-sig--算子调用签名字典)、[03 §4.3](03-event-schema.md#43-op--aten-算子调用)；附录 A #20；[T5](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-dd13c52d9c06) |
| R7 | D14、05 §3、07 §2.1 把设备时长写成天然无扰动；accuracy 预设不开 vendor profiler 却承诺设备时长 | 设备时长是「该采集配置下的观测值」；`perturbation.host/device` 取 `present` / `controlled` / `not_evaluated`（默认），**没有「无扰动」这个值**；分析器 `status` 与扰动标注相互独立；未启用的来源对应指标为 `unavailable` | 本文件 D14 修订、[05 §2.3、§3](05-probes-and-vendors.md#3-预设preset)、[07 §2.1](07-analyzers-and-reports.md#21-扰动按指标类单独标注不自动判定为无扰动) |
| R8 | 证据引用跨不过 compact 与精简 | 事件身份 `(run_id, writer_id, seq)`、来源身份 `(trace_uid, loc)`；compact 不删除、不重编号；精简是显式步骤，记入 `manifest.retention`，之后分析器降级 | [03 §6.5](03-event-schema.md#65-事件身份)、[03 §7](03-event-schema.md#7-保留与压缩策略)；附录 A #24（新增） |

**设计者自查的补充修正**（review 未提出）：

| 位置 | 原文的错误 | 修正 |
|---|---|---|
| 04 §5 图回放 | 回放期 kernel 标 `not_applicable`。这违反附录 A #13（`not_applicable` 只能来自白名单），还把真实计算从分母中拿掉，关联率被虚高 | 标 `unlinked`，`reason=graph_replay`；03 §4.8 的 reason 枚举同步增加 |
| 04 §7 第 2 条 | 「可插拔函数 + 优先级」，与 04 §8 第 3 条已建议的「flow/connection 冲突保留为 ambiguous」相互矛盾 | 规则全部求值取并集；优先级只决定检查顺序，不决定结果 |
| 03 §5.1 | `cann.connection_id` 曾写作 run 内唯一 | 它由 CANN decoder 自增合成，只在单次导出会话内有意义，命名空间到 `trace_uid` |
| spike 的 `queue_owner` | 与 `direct` 分支同样是 `len(...) == 1` 才接纳，多候选被静默丢弃 | 列入 [T4](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-3f0433ab6328) 的修复范围 |

**对 T2 裁决请求的答复**：T2 提议「确认误归因时增加独立核验失败字段，不伪造多候选」。**采纳前半句的原则，不加到 `link` 上。** `link` 只表达显式 ID 证据的结论；形状一致与否是独立核验，属于分析器结论，由 P1 的归因核验分析器输出（字段属 L-字段，P1 定义）。核验失败**不改写** `link.status`，但该调用的设备时间在性能报告中须单列为「归因未通过独立核验」。形状一致也不是归属的充分条件：相邻两次同形状调用互换，形状检查仍会通过（[T5](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-dd13c52d9c06) 要把它记为已知盲区）。

**理由**：R1–R4、R6、R8 若按原文进入 L-核心，日后修复就必须改语义或重写已落盘数据，这正是 [D11](#d11--schema-分三层冻结不是一次性整体冻结) 要避免的 major 变更。R5、R7 是口径错误，会直接产出误导性的数字。
**影响**：附录 A 由 23 条增至 24 条，其中 #1、#2、#5、#6、#9、#10、#12、#13、#16–#21 改写；[10](10-roadmap.md) P0 验收扩为 9 项；[12 §8](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/12-codex-handoff.md#8-当前待办) 的当前任务为 T4–T7。
**不变**：review 第 5 节列出的无需重议事项（包名、首轮框架范围、第二家厂商、blob 二次重跑、vLLM 延后）维持原裁决。

### D16 — 封口分片的压缩编码记在分片条目上，默认 gzip

**日期**：2026-10-11
**决策**：writer 片段的每个分片条目增加 `codec`（`none` / `gzip` / `zstd`）。读取方**按 `codec` 选择解码方式，不按文件后缀猜测**。默认 `gzip`（Python 标准库）。`zstd` 仅在写入环境可用时作为可选项；读取环境不支持某个分片的 `codec` 时，该分片报告为不可读并计入 `truncated`，不得静默跳过。
**理由**：上一版把封口分片定为 `.zst`。设计者核对已验证镜像 `flagperf/inference-ascend:20260922`：Python 3.11.15，**未安装 `zstandard`**，3.11 的标准库也没有 zstd。若坚持 zstd，`store/` 就要依赖一个 C 扩展包，与 N3（无 torch、只用标准库的环境也能读 store）冲突，还要改镜像（违反项目规则「基于已验证的镜像」）。gzip 的压缩率与速度不如 zstd，但封口压缩在后台线程完成，不在被测进程的关键路径上。
**影响**：[03 §6.1–§6.4、§7](03-event-schema.md#61-目录布局)、[08 §3](08-online-and-fault.md#3-在线尾读协议)、[12 §4](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/12-codex-handoff.md#4-代码规范)。附录 A #18 的措辞与编码无关，不受影响；本条属 L-字段。

### D17 — `sid` 写为十六进制字符串

**日期**：2026-10-11
**决策**：`sid` 由「SHA-256 前 64 位按无符号整数写出」改为「前 8 字节写为 16 位小写十六进制字符串」。哈希算法与规范 JSON 不变。`corr` 仍是整数，但导出到不能精确表示 64 位整数的环境时必须转成十进制字符串。
**理由**：`sid` 是纯身份，从不参与运算；一个随机 64 位值几乎必然超过 2⁵³，报告页面中的 JS 一旦按数字解析就会静默丢精度，不同签名被合并而不报错。十六进制字符串与 `trace_uid`（[T4](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-3f0433ab6328) §3.4）的写法一致，也便于人读和 grep。`corr` 的位结构有意义（高位是 writer），保留整数，只约束导出。现在 P0 尚未开工，改动没有存量数据。
**影响**：[03 §3、§4.2](03-event-schema.md#42-sig--算子调用签名字典)；附录 A #20 措辞（L-核心，冻结前修订）；[T5](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-dd13c52d9c06) 的 sid 黄金向量按本条生成。

### D18 — 关联在导入时完成，厂商主机侧记录不转成 store 事件

**日期**：2026-10-11
**决策**：
1. 导入器是 `kernel`、`memop` 与 `comm(phase=device)` 的唯一产生者。导入一份厂商 trace 的步骤固定为：枚举原始清单 R（写进 `traces/<trace_uid>.json` 的 `inventory`）→ 规范化 → 调用 linker → 写出带 `link` 的设备事件。`link` 随事件**一次写出**，之后不再改写 `events/` 中的设备事件。
2. 厂商主机侧记录（launch API、Enqueue/Dequeue、`Node@launch`、marker 等）**不转成 store 事件**。它们留在 `vendor_raw/`，由 `link.evidence` 以 `{trace_uid, loc}` 引用。13 类事件中没有它们的位置，转写一份只会多出第二套身份。
3. linker 的主机侧输入有两类：`vendor_raw/` 中的厂商主机侧记录，以及同一 run 中探针写出的 `op` 事件（从 store 读）。`link.corr` 取归属源（marker、`record_function`）中携带的 id；attach 模式下它就是探针注入的 corr（[11 §5.1](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/11-spike-cann-correlation.md#51-e1marker-注入与-launch-归属h-c)）。只导入 fixture、没有探针的 run 中，这个 corr 在 store 中找不到对应的 `op`，这是预期的；追溯经 `evidence` 走到原始记录。
4. 同一 run 中同一 `trace_uid` 只导入一次：`traces/<trace_uid>.json` 以 `O_EXCL` 创建。它记录本次关联所用的 `linker`：`{rules_version, registry_sha256}`。
5. 规则或白名单变更后的**重新关联**不在 P0 范围。届时作为派生输出设计（与 compact 一样不修改 `events/`），不得改写已写出的设备事件。

**理由**：[T7](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-9e5e65bd1a6f) Stage B 需要决定 `link` 写在哪里。03 §4.8 已规定设备事件由导入器离线产出、`link` 必填，04 §7 已规定 linker 是离线的；把两者接在导入这一步，既不需要新的事件类型，也不违反单写者。另一种做法是先写不带 `link` 的设备事件，再由另一个 writer 写「关联结果」：那需要第 14 类事件，并且每次读取都要做一次连接。
**影响**：[03 §4.8、§6.2](03-event-schema.md#48-kernel--memop--设备执行)、[04 §7](04-correlation.md#7-实现要点给-codex)、T7 Stage B。本条属 L-字段；它依赖的「事件身份不变」「文件单写者」已在附录 A。

### D19 — 需求文档是参考，不绑定设计

**日期**：2026-10-13
**背景**：当日新增两份项目文档：`<私有开发工作区>/docs/实施方案_运行时+模型适配工具链-0902.md`（运行时与模型适配工具链的实施方案，含招标技术指标）、`<私有开发工作区>/docs/功能拆分表-运行.xlsx`（运行时模块的建设内容拆分；工具链部分尚未补入）。设计者对照后发现，其中有一部分要点 v2 尚未覆盖（登记在 [00 §6](00-requirements.md#6-需求池参考文档补充)）。
**决策**：
1. 项目文档（`功能模块拆分_批注V4.xlsx`、上述两份新文档、任务拆分表）是**需求参考**。v2 的义务是**实现其中的能力**，不是复刻其结构。
2. 不照搬参考文档的组件划分、采集分档、命名与分类枚举。例如：
   - 实施方案把观测分成"运行监控 / Profiling 工具 / 性能分析助手"三档。v2 不设与之对应的三套入口或三种模式，这些能力由同一套探针、预设与分析器组合满足。
   - 实施方案中的错误四级分级、设备四态、五段式恢复，实现 P3 时可作参考，但默认不直接成为 schema 枚举。
3. 需求编号继续用 V4 表的 `R<n>`，现有引用不重编号。新文档中 V4 未覆盖的要点，用能力的表述登记到 [00 §6 需求池](00-requirements.md#6-需求池参考文档补充)，并标层级（[D20](#d20--分阶段推进主线先行)）。
4. 判断标准：一项设计如果只能用"参考文档这么写"来解释，而追溯不到一项需求能力，就视为过度绑定。

**理由**：参考文档服务于招标和跨团队分工，它的划分方式和 v2 的抽象不在同一层次。v2 的抽象是：事件账本、显式关联、纯函数分析器、带证据的 Finding。按文档结构设计，v2 会随文档版本变化而改结构，还会把文档里设计得不好的划分带进地基。
**影响**：[00](00-requirements.md) 头部与 §6、[README](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/design-history.md) 的上游约束。

### D20 — 分阶段推进：主线先行

**日期**：2026-10-13
**决策**：
1. **主线**是推理全链路诊断（性能 + 精度），要在腾昇 + NVIDIA 上成立，对应 S1 → P0 → P1 → P2 → P4。
2. 主线完成后依次推进**扩展**：P5 规模化 → P6 第二家厂商与 v1 退役 → P3 故障、在线与长稳。
3. 阶段编号只是**标识**，不代表顺序。保留原编号，避免破坏 D11–D18、任务单和 progress 报告里的引用。
4. 推进规则：
   - 新需求先进 [00 §6 需求池](00-requirements.md#6-需求池参考文档补充) 并标层级（主线 / 扩展 / 暂不做），不直接进入当前阶段；
   - 主线阶段对扩展项只承担"不阻碍"的义务：不做与扩展项冲突的假设，也不为它预先实现或预留复杂结构；
   - 每个阶段的验收只覆盖本阶段的条目，不因扩展项没完成而推迟退出。
5. 已定契约不受影响：D4（schema 一次性定义 13 类事件）和附录 A 不变。类型先定义、探针按阶段实现，本身就是"不阻碍"的做法。

**理由**：需求清单很长，如果每个阶段都想同时照顾全部需求，进度会被拖慢，工程复杂度也会激增。性能与精度诊断是 FlagGems / FlagTree / FlagCX 开发组最直接的需求，也是后续规模化、多厂商和故障判定共用的事实基础。故障检测读的是同一批事件，放到后面做不会造成返工。
**代价**：P3 后移后，P5 的 campaign 在 P3 之前只能做基于退出状态和超时的重试与跳过，做不了基于规则判定的隔离（[10 P5](10-roadmap.md#6-p5--规模化)）。
**影响**：[00 §0–§2](00-requirements.md)、[10](10-roadmap.md) 全文、[08](08-online-and-fault.md) 头部、[09 §5](09-cli-and-campaign.md)。

### D21 — 范围边界：暂不做与不做清单

**日期**：2026-10-13
**决策**：下表是 v2 当前的范围边界。本条是这些边界的**唯一权威出处**，其他文档只链接，不重述理由。任何一项要重新打开，需要用户裁决。

| # | 边界 | 性质 | 说明 |
|---|---|---|---|
| B1 | 不承担统一运行时"监控诊断模块"本体 | 暂不做 | 不实现运行时层的监控诊断组件，也不定义运行时各组件（设备执行上下文、调度、显存池、通信）的观测契约或事件格式。将来如果要消费这些组件发出的事件，按导入器方式接入（与 vendor trace 导入器同构，见 [D18](#d18--关联在导入时完成厂商主机侧记录不转成-store-事件)），不改 L-核心 |
| B2 | 不做精度修正、自动调优、自动修复 | 不做 | 包括局部高精度回退、高精度累加、重新校准和量化修正，v2 只诊断。seal 下的对照实验（如 FlagGems off/on、[07 §3.2](07-analyzers-and-reports.md) 的 `verify-route`）用来确认诊断结论，属于诊断，不算修正 |
| B3 | 不执行恢复动作 | 不做 | 重试、迁移、隔离由运行时或调度方执行；v2 只做检测，并给出证据和建议动作（[08 §1](08-online-and-fault.md#1-边界工具做什么不做什么)）。例外是 v2 自己 campaign 作业域内的重试与跳过 |
| B4 | roadmap 不锚定外部里程碑日期 | 不做 | 阶段只按退出条件推进（[10](10-roadmap.md)），外部里程碑只作排期参考 |
| B5 | TensorFlow / ONNX Runtime 探针 | 暂不做 | 见 [Q2](#q2--tensorflow--onnx-runtime-的范围)；schema 保留 `fw` 字段 |
| B6 | 训练、微调、强化学习场景 | 暂不做 | 见 [Q4](#q4--训练场景是否纳入)；设计中不得引入阻碍训练接入的假设 |
| B7 | vLLM 等推理引擎适配 | 暂不做 | 见 [Q6](#q6--vllm-等引擎的-attach-时机与版本策略) |
| B8 | 自研 UI 与时间轴渲染器 | 不做 | `perf.timeline` 只产出数据，渲染用现成方案 |
| B9 | 图模式内部的算子级归因 | 暂不做 | 见 [04 §5](04-correlation.md) |

**理由**：
- B1：运行时组件由其他方向建设，它们的观测契约属于运行时工程。v2 先把推理全链路诊断做好（D20），用导入器方式保留以后接入的可能，不必现在就背上跨团队接口。
- B2：修正策略要改变被测系统的图、算子或精度配置，与 [D13](#d13--工具不改变被测系统的运行配置)（工具不改变被测系统的运行配置）方向相反。工具也会从诊断者变成参与者，诊断结论的独立性会下降。
- B3–B9：理由见各自的原条目或 [10 §10](10-roadmap.md#10-不在本轮范围内)。

**影响**：[00 §6](00-requirements.md#6-需求池参考文档补充)、[07 §3.3](07-analyzers-and-reports.md)、[08 §1](08-online-and-fault.md#1-边界工具做什么不做什么)、[10 §10](10-roadmap.md#10-不在本轮范围内)。

### D22 — 采集层复用官方 profiler，不做源码级融合

**日期**：2026-10-14
**背景**：以下审查结论一致：
- codex 的三份 review：[profiler 复用实验](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-5c3f718c65c0)、[自研与复用边界](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-268394df660f)、[cross_vendor 复核](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-47afb6f332f8)；
- 两份独立审查：[GPT](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-d3460fd97571)、[GLM](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-c0a14c121a60)。

一致的结论有两条：
- 腾昇、A100、P800、PPU 四家的官方 profiler 已能逐调用给出 op→launch→kernel 关系。v2 生产 linker 在四家样本上，device→launch 段已全部打通（B+）。
- 全量逐调用项目探针（B3）的配对增量为 +34% 到 +263%，而且不是回答这些问题的必要条件。

用户另提出"把 PyTorch profiler 与厂商 profiler 的源码融合"的方案。经评估不采纳，理由见下。

**决策**：
1. **采集只走官方 profiler 的公开接口。**
   - 主线为 `torch.profiler`（NVIDIA）与 `torch_npu.profiler`（腾昇）。
   - 不修改其源码，不 fork PyTorch / Kineto / 厂商 profiler，不替换被测进程的框架二进制。
   - 底层确有缺口时，按此顺序评估：公开接口或标记 → 独立插件（如 Kineto `IActivityProfiler`）→ 向上游或厂商提接口 → fork。走到 fork 必须新增 D 条目。
2. **单一会话所有者。**
   - 同一进程内、同一设备活动源，同一时刻只有一个由工具启停的采集会话。
   - 检测到用户已自行开启 profiler 时不叠加，并记录冲突状态。检测不了的组合在能力声明中标 `not_detectable`，不假设无冲突。
   - 会话守卫是 [12 §4](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/12-codex-handoff.md#4-代码规范)「不新增全局单例」的**第二个例外**（第一个是 writer 的 attach 守卫）。两者同构：只记录本进程已开的会话，fork 后在子进程中清空。
3. **按窗口采集、分段导出。**
   - 使用官方 schedule 机制。每个窗口独立导出、校验、封存；窗口 k 的有效性记录落盘之后，才开始窗口 k+1。
   - 采集是否成功由退出状态、日志与预期产物内容共同判定；exit 0 不等于有效产物。
4. **采集前置条件与执行策略开关分列。**
   - 采集前置条件（collector prerequisites）指采集器正常工作所需的环境设置。适配器逐项声明理由与作用范围，由启动方设置并原样记录，其扰动计入该采集配置。
   - 改变被测执行策略的开关仍按 [D13](#d13--工具不改变被测系统的运行配置) 禁止工具设置，`required_env()` 仍必须为空。
   - 主线两家预期没有前置条件。
5. **主机侧算子记录优先用 profiler 自带的记录。**
   - perf 场景用官方 profiler 的 cpu_op（`RecordFunction`）、形状与原生 id，回答"哪个调用产生了哪个 kernel"。
   - `dispatch(each)` 降为按需模式：只在精度采集，或原生记录回答不了的指定缺口时开启。
   - 具体预设表随 P1 修订（[05 §3](05-probes-and-vendors.md#3-预设preset)）。

**理由**：
- 源码融合这件事厂商已经做了：
  - `torch_npu.profiler` 本身是 `torch.profiler` 的扩展；
  - P800、PPU 的 trace 能被未修改的 NVIDIA Chrome 导入器读入，走的是 CUDA 兼容路径；
  - PyTorch 上游给厂商留的正式接入点是 PrivateUse1 + Kineto 插件。
- 自己融合的代价很高：
  - 每家、每个版本都要维护 fork 并重编整套框架。四家栈分别是 torch 2.10 + torch_npu、2.8 + cu126、2.9 + torch_xray、2.10 + PPU SDK。
  - 部分厂商组件拿不到源码或修改授权。
  - fork 会冻结版本，拿不到厂商后续修复，隐藏问题反而由我们来维护。
- 要求用户换成我们重编的框架，测的就不再是用户的系统，与 [D2](#d2--attach-为第一优先而非后置)、D13 冲突。
- 实验暴露的问题都在 collector 之上的读取与记账层：原生关系不可查询、导入器格式硬编码、来源记录无去向、证据回查成本高。融合 collector 解决不了它们。

**代价**：
- 官方 profiler 的固有开销不由我们控制（本轮各固定栈下同步前向约 +36% 到 +116%），只能通过窗口与配置来控制。
- 采集能力随厂商版本变化，须按版本登记能力。

**影响**：[02 §1/§2/§6](02-architecture.md)、[05 §2/§3/§4](05-probes-and-vendors.md)、[10 P0/P2](10-roadmap.md)、[12 §4](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/12-codex-handoff.md#4-代码规范)、任务单 [T8](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-24a77204cd82)。

### D23 — 原生关系作为一等证据，与项目绑定分立

**日期**：2026-10-14
**背景**：问题出在 corr 没有生产者，而不是厂商没有关联能力。
- 来源同 D22。四家实验中，原生调用关系逐条成立，项目 corr 却全部为 0：厂商栈里没有项目 marker。
- 现行设计下，这条已经存在的原生调用链在 store 中无处表达：
  - [D18](#d18--关联在导入时完成厂商主机侧记录不转成-store-事件) 第 2 条不把厂商主机侧记录转成事件；
  - `link` 只在有项目 corr 时成立；
  - [02 P3](02-architecture.md#1-设计原则) 规定分析器只读事件。
- 结果是用户只能看到全部 `unlinked`，已有的诊断信息被藏了起来。
- 反过来，如果把原生 `correlation=75` 直接写成项目 corr，又会丢掉命名空间和生产者语义。

**决策**：
1. **两种关联分立。**
   - `kernel.link` 及其 `corr` 只表达项目身份，[附录 A](#附录-al-核心冻结清单p0-开工即冻结) #9–#14 不变。
   - 原生关系（设备记录 → launch → 原生调用 → 作用域）是导入时生成的**派生证据**。节点只以 `(trace_uid, loc)` 引用，不分配、不改写、不冒充 corr。
   - 规则见 [04 §3.7](04-correlation.md#37-原生归属原生调用关系)。
2. **原生关系不进入事件。**
   - 不新增事件类型，也不在设备事件上加顶层字段（schema 会剥离未知字段）。
   - 它以导入器写出的旁路派生文件存在，性质与 compact 相同（[03 §7](03-event-schema.md#7-保留与压缩策略)）。
3. **覆盖率分立。** 原生关联指标与 [04 §2](04-correlation.md#2-关联状态) 的项目指标分开报告，不复用 #12 的指标名，也不合并成一个比率。
4. **store 提供公共只读接口。**
   - store 对外提供的不只是事件，而是"事件 + 版本化只读元数据与派生视图"：来源身份、项目绑定、原生关系、作用域、来源账本、两套覆盖率、批量证据回查。
   - 分析器与将来的 CLI `inspect` 只经此接口读 store：不读 `ext`，不解析 `vendor_raw/`，不 import `vendors/` 或厂商 SDK。
   - 厂商格式知识只在导入时由 `vendors/` 使用。
5. **对 D18 的修订**：
   - 第 1 条：导入步骤扩为「枚举来源账本 → 规范化 → 项目关联（linker）与原生关系 → 登记 → 写出派生文件与设备事件 → 完成标记」。具体顺序与文件见 [D24](#d24--导入契约身份分层来源账本完成标记证据索引) 与 [03 §6](03-event-schema.md#6-store-布局manifest-与-seal-身份)。
   - 第 3 条：linker 的主机侧归属源仍只有项目生产者（marker、`record_function` 携带的 corr）。原生调用作为归属源，只进入原生关系，不进入 `link.corr`。
   - 第 4 条：trace 登记除 `linker` 外，还须记录原生规则版本、作用域识别配置与各派生文件的 SHA-256。
   - 第 5 条：原生关系在导入时与 `link` 同时生成。规则变更后的**重建**仍不在 P0；届时作为派生输出、以新身份写出，不覆盖旧视图。
6. **对 02 P3 与 07 §1 规则 1 的修订**：「分析器只读事件」改为「分析器只经 store 的公共只读接口读取」。

**理由**：
- 保留项目 corr 的语义，CANN / NVIDIA 上已建立的关联契约不需要推翻。
- 原生关系以引用而非复制的方式进入公共层，不产生第二套身份。
- 各分析器不必各自重解析厂商 JSON，否则就回到了 v1 的问题（[01 §2.3](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/01-diagnosis.md)）。

**影响**：附录 A 新增 #25、#28；[02 §1/§2/§5/§6](02-architecture.md)、[03 §5/§6/§7](03-event-schema.md)、[04 §2/§3.7](04-correlation.md)、[07 §1/§2](07-analyzers-and-reports.md)、[10 P0](10-roadmap.md)。

### D24 — 导入契约：身份分层、来源账本、完成标记、证据索引

**日期**：2026-10-14
**背景**：实验暴露了四处导入层缺口：
1. NVIDIA 导入器固定写 `vendor="nvidia"`。P800 / PPU 的 trace 经它导入后，在 store 中被记成 NVIDIA，只能靠外层报告补救。
2. 原始清单只枚举导入器认识的类别。PPU 设备轨上的 310 条注释不在 R 中，`import_completeness=1` 掩盖了这个缺口。
3. 导入中途失败时，trace 登记已经占用、事件只写出一部分，消费者无法判断导入是否完成。
4. 证据回查每查一条，就重读、重哈希、重解析整份原件（模型级 trace 约 50 MB）。

**决策**：
1. **身份分三层**，分别持久化，任何一层不得由另一层推出：
   - 硬件：须来自 trace 字段或采集时实测，无来源即 `unknown`；
   - 采集器：官方 profiler 名称、版本、实际配置；
   - 解析：官方导出器版本，以及本项目导入器与规则版本。

   `capture_id` 与 `trace_uid` 的关系：
   - `capture_id` 由采集会话分配，标识一次采集窗口；
   - `trace_uid` 标识一份不可变的原始文件；
   - 一个 capture 可以对应多个 `trace_uid`。

   现有 `vendor` 字段保留为"规则族"含义，不再作硬件厂商名使用。
2. **来源账本。**
   - 导入器先于规范化与关联，从原件独立枚举来源记录。Chrome 类 trace 的记录单位是 `traceEvents` 中的每个元素。
   - 每条记录恰有一个处置：
     - `imported`：导入为事件；
     - `source_only`：只留在来源，如主机侧记录、作用域注释；
     - `unrepresentable`：真实设备工作，但现行 schema 无法表达，如缺 stream；
     - `unknown`：未识别。

     后两者须带原因。
   - 设备执行记录不得处置为 `source_only`。单条记录无法表达时，不放弃整份 trace。
   - 账本不缩小 R（#12）；能缩小 A 的只有 #13 的白名单。
3. **完成标记。**
   - 导入器在其事件全部持久化（writer flush 成功）之后写出完成标记，记录写出数、丢弃数与 seq 范围。
   - 没有标记即 `partial`；有丢弃即不是 `complete`。
   - 同一 run 中同一 `trace_uid` 仍只导入一次（D18 第 4 条），重试即开新 run。
4. **证据索引与批量回查。**
   - 导入器生成从 `(trace_uid, loc)` 到原件字节区间的索引。
   - 公共只读接口按"索引 → 字节区间 → SHA 校验"回查。一次会话内，同一原件只校验一次 SHA，结果与逐条回查逐字节相同。
   - 索引只是加速结构，不是身份（#24）。
5. **表示形式属 L-字段。**
   - 以下内容由 [T8](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-24a77204cd82) 的 Gate 1 定稿：旁路文件的目录、文件名、格式，descriptor 新字段名，处置原因枚举。
   - 定稿后标为 L-字段 `1.0-rc`，随 P0 退出转为 `1.0`。
   - 旁路文件不得匹配 `traces/*.json`，因为 finalizer 按这个模式读取 trace 登记。

**理由**：
- 身份混层时，单独读取一个 store 的消费者会认错厂商。
- R 不独立于导入集合时，完整率会被导入器自己的盲区抬高。
- 没有完成标记，消费者无法区分"导入完成"与"导入中途崩溃"。这与 #17「不得报告零丢失」是同一个问题。
- 证据回查是原生优先路径的主路径，必须成为公共能力。

**影响**：附录 A 新增 #26、#27、#28；[03 §5.1/§6.1/§6.2/§6.5](03-event-schema.md)、[04 §2](04-correlation.md#2-关联状态)、[05 §4](05-probes-and-vendors.md#4-厂商契约)、[10 P0](10-roadmap.md)。

### D25 — 冻结语义与输出，不冻结厂商分类表

**日期**：2026-10-15
**背景**：T8 用当前官方 profiler 在腾昇上采集了新样本，导入结果如下：
- 每个有效窗口 154,163 条来源记录中，9,980 条设备记录处置为 `unknown`，项目侧 compute 的 R 为 0，只有 140 条搬运被导入（[capture-format-coverage](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-d29bc2e5e896)）。
- 原因是 Task Type 改名。当前 SDK 写的是 `KERNEL_AIVEC`（8,150 条）、`KERNEL_AICORE`（1,260）、`KERNEL_MIX_AIV`（565）、`KERNEL_AICPU`（5）；历史样本中是 `AI_VECTOR_CORE` / `AI_CORE` / `MIX_AIC` / `AI_CPU`。
- 公共模块 `vendors/inventory.py:25` 与 `vendors/chrome.py:44` 把旧名写成了白名单。这两个文件又被 T4 门禁按源码锁定（`tests/correlate/test_linker_gate.py:47-53`：前者逐字节，后者除 import 外 AST 一致），T8 不得修改。
- 结果是：主线设备刚采到的数据，事务 `complete`、账本守恒，但计算轨整体不可分析。系统没有报错，问题要人工复核才能发现。

**这是设计者的错误。** [T4–T7 review](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-bbf196da3f4f) 的 R4 已经指出："生产代码与历史实验代码逐字节相同"适合作为一次性提升证明，不适合作为长期门禁，否则今后任何修复都会让 CI 失败。当时没有裁决采纳，T8 又沿用了这把锁。

同一轮还暴露了两处同类问题：
- **实验命名进入了生产默认值。**
  - `vendors/native_common.py` 中 `ScopeConfig` 的默认前缀是 `reuse/module/`、`cross_vendor/module/`、`spike/`；
  - `vendors/prepare.py` 的 `marker_prefix` 默认是 `spike/op/`。

  历史样本 98.6% 的模块作用域覆盖完全来自实验脚本注入的注释。A100 新采集没有这些注释，原生 owner 为 100%，作用域为 0%。
- **验收矩阵缺一条贯通线。**
  - T8 Stage A 只验证"采集产物有效"，判据是设备轨非空；
  - Stage C/D 只用历史样本验证导入；
  - 两段各自通过，"当前采集器的产物 → 当前导入器"却没有人验。

**决策**：
1. **厂商分类表属 L-厂商（[D11](#d11--schema-分三层冻结不是一次性整体冻结)），版本化，放在 `vendors/<v>/`。**
   - 分类表包括：来源记录类型到类别（compute/comm/memcpy/unknown）的映射，以及"是否设备执行记录"的判定。
   - 分类表带版本号，版本号写进 trace 登记的解析身份（#27 ③）。
   - 新版本须附新旧分类在全部样本上的差异预期。旧样本经新版本导入后，项目 link 与原生关系逐字节不变；有变化必须逐条登记并经设计者审核。
2. **长期门禁锁输出，不锁源码。**
   - T4/T7 对 `inventory.py`、`chrome.py`、`rules_common.py`、`{ascend,nvidia}/rules.py` 的源码锁（逐字节或 AST），转为一次性的**提升证明**：封存在 T4/T7 的执行记录中，不再作为 CI 条件。
   - 长期门禁改为**输出锁**：T4 门禁 417 用例的结果、T8 的 55 份 link 基线与 4 份 reviewed 通信结果、原生关系预期、来源账本守恒，全部逐字节相同。
   - `correlate/linker.py` 的逐字节锁**保留**：它承载候选并集等 L-核心语义，目前也没有修改需求。若要改，按 L-核心流程走。
3. **公共模块不得出现厂商名或厂商类型字符串。**
   - 落实 [02 P6](02-architecture.md#1-设计原则)。`chrome.py:44` 的 `"Ascend Hardware"` 与 Task Type 白名单都属于厂商知识，由 `vendors/<v>/` 注入。
   - CI 以检索断言保证。
4. **生产默认值不得带实验命名。**
   - 作用域前缀、项目 marker 前缀等的默认值，只能是官方 profiler 自带的类别或名称（如 `user_annotation`、`ProfilerStep#`），或者本项目正式命名空间下的名称。
   - 历史样本须显式传入当时的配置，配置已随 trace 登记落盘（D23 第 5 条）。
   - 没有项目生产者时，项目 marker 不匹配任何记录；不得用实验前缀兜底。
5. **永久验收：当前采集器 → 当前导入器。**
   - 每当采集器或厂商 SDK 版本变化、或接入新厂商时，都要用新采集产物走一遍当前导入器，compute 的 R 与 E 须大于 0。达不到时须登记为能力缺口，不得只报"采集有效"。
   - 从新采集中抽取的小片段进入 CI，抽取方法与源 SHA 入账。
   - 写入 [05 §4.2](05-probes-and-vendors.md#42-接入一家新厂商的验收清单) 第 10、11 条。

**理由**：
- D11 本来就把厂商规则放在 L-厂商。用源码锁冻住厂商字典，越过了 D11 的分层：保护了历史输出，也挡住了厂商版本演进。
- 输出锁保护的东西不少于源码锁：历史样本的每一条 link、每一条原生关系、每一个处置都逐字节不变。它允许的是**新输入**得到新结果，这正是厂商版本演进需要的。
- 实验命名充当生产默认值时，实验样本上的数字会被误读为产品能力（98.6% 即是一例）。
- "采集有效"与"能够分析"是两件事（02-status 的状态分层），必须有一条验收把两者接起来。

**代价**：输出锁依赖样本覆盖面。对没有样本覆盖的代码路径，源码锁能挡住"无意修改"，输出锁挡不住。所以历史样本集（T8 的 55 份、T4 的 417 用例）不得缩减，只能追加。

**影响**：附录 A.6 新增一条（L-核心 28 条不变，不构成 major）；[02 §1](02-architecture.md#1-设计原则)、[05 §4](05-probes-and-vendors.md#4-厂商契约)、[12 §8](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/12-codex-handoff.md#8-当前待办)、任务单 [T8.1](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-5fcd4691137d)。

### D26 — 采集成本的验收口径

**日期**：2026-10-15
**背景**：T8 A6 按预登记协议，比较"会话包装"相对"裸官方 profiler"的同步前向耗时（[开销协议](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-436337a69d27)）：

| 条件 | 区组 | session/bare 中位数 | 95% CI 半宽 | bare/none 中位数 | 结论 |
|---|---:|---:|---:|---:|---|
| A100 | 8 | 1.013848 | 0.074665 | 1.985985 | 通过 |
| 腾昇首轮 | 8 | 0.999034 | 0.143249 | 1.676415 | 不可判定 |
| 腾昇唯一复测 | 16 | 0.983341 | 0.121318 | 1.857909 | 不可判定，按协议停止 |

另外两个事实：
- **包装层在每一步几乎不做事。** `vendors/session.py:186-202` 的 `step()` 只做一次计数、调用一次官方 `step()`，再检查回调错误；窗口边界之外，没有 I/O，也没有同步。
- **用户真正感知的成本在别处。**
  - 官方 profiler 本身：bare/none 为 1.7–2.0 倍。
  - 窗口导出与校验：发生在 `on_trace_ready` 回调内，会阻塞被测进程（[collection-costs](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-1144b6d12790)）。
    - 腾昇复测：导出中位数约 5.55 s，校验约 0.92 s；
    - A100：导出约 0.29 s，校验约 0.79 s；
    - 导出时长主要是官方导出本身的成本，裸 profiler 的导出同样约 5.59 s / 0.29 s；会话额外增加的是校验时间。
  - 当前任一窗口无效，整个会话就失败并关闭（`_ready` 抛错后，`step()` 中 `_fail` + `close`）。

**决策**：
1. **腾昇 A6 保留原结论"不可判定（未通过）"，不追加测量。** 不改写原记录，也不在任何汇总中写成"通过"。
2. **P0 ⑩ 的"会话包装开销在预登记门槛内"一项，对腾昇以结构论证显式豁免。**
   - 依据是上述 `step()` 的代码事实，以及 A100 在同一协议下的通过结果。
   - 豁免只针对包装增量，不针对官方 profiler 的固有开销。后者按 D22 的代价条款，作为该采集配置下的观测值报告。
   - 若 `step()` 今后增加了每步工作，豁免自动失效，须重测。
3. **采集成本分三层报告，不合并成一个数**：
   - 包装增量（session/bare）；
   - 官方 profiler 相对关闭的扰动（bare/none）；
   - 窗口导出与校验造成的停顿（单独计时，不计入前向）。
4. **T9 必测、必做**：
   - 窗口停顿：测量并报告每个窗口阻塞被测进程的时长；
   - 无效窗口策略：可配置为"标 invalid 后继续下一个窗口"或"立即停止"。短实验默认停止；attach 长时间运行时，策略由调用方选择并记入 capture 清单。

**理由**：
- 包装增量在结构上接近零。继续花硬件时间缩窄 session/bare 的置信区间，不会改变任何设计选择。
- 窗口停顿才影响在线 attach 的可用性，却不在原协议的计时范围内。
- "保留未通过 + 显式豁免"比"改写为通过"更诚实：读者能同时看到原始结论和豁免理由。

**影响**：[10 P0 ⑩](10-roadmap.md#2-p0--store-与-schema)、[12 §8](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/12-codex-handoff.md#8-当前待办)（T9 编写备忘）。

> **适用范围说明（2026-10-18，T9.0–T9.3 设计者审核）**：本条的腾昇豁免只覆盖当时原 Session 的普通 step，属历史适用，不延伸到后来新增的 attach 路径。当前 attach 的包装开销以 T9.3 实测为准（[p0-exit ⑩](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-e0872549b0c8)）：腾昇首 8 block 半宽 0.138902 保留为不可判定，唯一 16 block 复测 attach/bare 中位数 0.974147、95% CI [0.88791, 1.03694]、半宽 0.074512，按预登记判据（中位数 ≤ 1.03 且半宽 ≤ 0.10）通过，**不沿用本条豁免**。该判据能排除的是约 10% 以上的包装增量，不是 3%（审核 §1.4，【复核】）。原 A6 的"不可判定"记录仍保留，不改写。

### D27 — 格式解释的身份覆盖全部钩子，兼容验收到连接键

**日期**：2026-10-15
**背景**：
- T8.1 用分类表 v2 导入腾昇当前 capture 后，每个有效窗口 compute R = E = 9,980，但 10,120 条原生关系全部为 unowned / `no_bridge`（[Gate 输入](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-9c18be5c00da) §3）。
- 原因（[codex 复盘](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-c29eb5d75a76) §4，[设计者审核](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-573c75ba342e) §0.1、§2.1）：HostToDevice flow 起点的 pid 是编码值（1279 = (1 << 10) | 255），厂商层只在进程名为 `CANN` 时还原；当前格式不再写出这条进程名。flow 起点于是留在编码后的进程组里，同线程嵌套找不到对应的 Dequeue。
- 这与 [D25](#d25--冻结语义与输出不冻结厂商分类表) 的起因同类：厂商格式中的一个标签被当成连接条件，标签变化后连接静默归零，导入事务仍是 `complete`。D25 规定了厂商知识放在哪里、带版本，没有规定它变化时怎样被看见。
- 另外，`SourceFormat.identity()` 的指纹只覆盖分类表，不覆盖 `host_pid` 与 `is_launch`。只改这两个钩子时，解析身份不变，原生结果却会改变。

> **更正（2026-10-15 第四轮，T8.2 审核）**：上面第二条把原因写成"当前格式不再写出这条进程名"，不准确。T8.2 查到：三窗 `profiler_info.json` 均为 Level0 + 数据精简，torch_npu 2.10.0 在 Level0 下按前缀与 `args.name` 裁掉 `CANN` 等记录，而我们的采集会话没有声明 profiler level，用的是默认值。断点的成因是**采集配置**，不是 SDK 版本。决策内容不受影响；配置显式化见 [D28](#d28--格式适用范围显式化采集配置入身份导入判定适用性静默失败转显式) 第 1 条。

**决策**：
1. **格式指纹覆盖全部注入钩子。**
   - 厂商格式对象的 `identity()` 覆盖它注入公共层的每一项解释：设备判定、类别、能否规范化、类型字段、主机进程身份、launch 判定，以及它们依赖的上下文构造。
   - 任一钩子的行为变化都必须改变指纹，以变异测试保证。原生规则与项目规则的版本照常各自登记。
   - 这是附录 A #27 ③ 的落实，不改 L-核心。
2. **主机身份还原属于厂商格式解释，必须有格式依据。**
   - 依据来自官方导出器的代码或文档，加上新旧样本上的结构一致性。"还原后 owned 比例上升"不是依据。
   - 只对证据充分的记录还原。编码值可能与真实进程号冲突、所需元数据缺失、或还原目标不是已登记的主机进程时，保留原值，结果保持 unowned 或 conflicted。
   - 原始 pid 保留在来源与规范记录中，还原值作为派生字段，不改写原件。
   - [03 §5.1](03-event-schema.md#51-厂商原生-id-的命名空间) 的"同一 trace、同一主机进程"以还原后的主机进程为准。
3. **格式兼容验收到连接键（扩展 D25 第 5 条）。**
   - 新采集器或新 SDK 版本的预登记，除了记录类型是否存在，还要列出每条关联规则用到的连接键（字段、命名空间、编码方式），以及它们在新格式中的形态。
   - 验收报告逐跳命中数：设备 → launch、launch → 主机线程组、组内嵌套、桥接（如 Enqueue/Dequeue）、原生调用。主线厂商任一跳为 0 时，须指出断在哪一跳、哪个键、为什么。允许真实的 0，不允许没有解释的 0。
   - 逐跳统计由验收脚本给出，不进入生产输出，不改 reason 枚举。是否作为正式诊断输出，在 P0 退出、L-字段定为 1.0 时决定。

**理由**：
- 第 1 条：解析身份的用途是"身份相同 ⇒ 解释相同"。指纹覆盖不全时，这条推论不成立，跨 run 比较与证据回查都失去依据。
- 第 2 条：owned 比例是结果，不是依据。用结果反推规则，错误的归属也会被算作成功。
- 第 3 条：T8 与 T8.1 两次都是"数据进来了，某个结论静默为 0"。只对最终比例设下限，看不出断在哪；逐跳计数让每个 0 自带位置。

**代价**：每次格式变化多一份连接键清单与逐跳统计。指纹范围扩大后，历史 trace 的解析身份会变化一次，登记为允许变化的字段；其余输出仍逐字节锁定。

**影响**：[04 §3.7](04-correlation.md#37-原生归属原生调用关系)、[05 §4.2](05-probes-and-vendors.md#42-接入一家新厂商的验收清单) 第 10、11 条、任务单 [T8.2](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-3d910d3fb495)、[12 §8](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/12-codex-handoff.md#8-当前待办)。

> **更正（2026-10-16，T8.3 返工复审）**：第 1 条"格式指纹覆盖全部注入钩子"的范围，实际只定义到 `SourceFormat` 协议的 9 个方法。账本处置（`disposition.classifier`，由 `prepare.py` 单独加载）、规则、原生规则，以及共享的 chrome、inventory、prepare 判定代码，不在任何代码哈希身份内：给这些文件加注释或改判断常量，持久化的身份都不变（复核实测，唯一例外是手工改版本字符串）。这是本决策的范围缺口，属设计者错误：只列了注入协议的钩子，没有要求"导入路径上所有做判定的代码都进某个身份闭包"。它不影响 T8.3 返工的输出，不阻塞 Gate，转 T9.0 §0.5（[复审 §3.5](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-5067078b07e5)）。

---

### D28 — 格式适用范围显式化：采集配置入身份，导入判定适用性，静默失败转显式

**日期**：2026-10-15（第四轮）
**状态**：已定。第 1–3 条由设计者裁决；第 4 条改变 E 的含义，2026-10-15 由用户确认采纳。承接任务 [T8.3](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-18cd774a5eb9) 同日由用户批准下发，排在 T9 之前。
**背景**：
- T8.2 Gate 通过，但根因与 D27 背景所写不同：`CANN` 进程名消失是我们的腾昇采集会话未声明 profiler level、torch_npu 默认 Level0 裁剪所致（[T8.2 设计者审核](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-dc425489f08c) §2.1）。05 §4.1 早已把"采集配置"列为能力取值的绑定条件，但会话不声明、验收不比较。
- 格式指纹（D27 第 1 条）回答"本次用了哪套解释"；没有任何机制回答"这份输入在不在这套解释的适用范围内"。`prepare_import()` 只按 vendor 和可选版本选解释器（[codex 格式兼容评审](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-6da71915530e) §2.2）。
- 腾昇设备轨改名或其元数据缺失时，R = 0、unknown = 0、账本仍守恒、导入状态 `complete`（同上 §2.3，变异实测）。这是已知唯一可能给出错误肯定结论的路径。
- 标签依赖清单此前按任务写（T8.2 `join-keys.json` 的"同类风险"），任务结束即不再维护；T8.2 的 v3 又引入了一处新依赖（还原目标进程名须为 `Python`）。
- 两份格式评审（[设计者](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-00e0b6f3ed11)、[codex](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-6da71915530e)）的综合裁决见 T8.2 设计者审核 §4。

**决策**：
1. **影响导出结构的采集配置必须显式声明，并进入采集身份。**
   - 腾昇至少包括 profiler level 与数据精简开关；NVIDIA 包括影响导出结构的 profiler 选项。会话不得依赖未记录的默认值。
   - 默认值暂保持与 T8 封存一致（腾昇 Level0），不改变已验证路径。是否提升 level 在 P2（通信）进入前按收益与开销评估：Level0 同时裁剪 `Node`、`Hccl`、`Communication@` 前缀，可能影响主机侧通信记录。
   - 能力取值（05 §4.1）按配置分行；根因分析先比较配置，再归因于版本。
2. **每个厂商格式版本带一份格式契约，导入时据此判定适用性。**
   - 契约随格式版本放在 `vendors/<v>/` 旁，至少写明：适用条件（硬件、SDK / collector / exporter 版本、采集配置、执行模式、必需的结构特征）；依赖的厂商标签及其失效类型（显式 / 原因误导 / 静默）；每项解释的依据等级（官方定义 > 结构规则 > 新旧对照；名称类推不接受）与字段来源分支；分类表条目区分"官方定义已实现 / 真实采集已验证 / 未观测"。
   - 导入时对照契约，给出"契约内 / 契约外 / 无法判定"及不满足的条件，写进导入摘要并经 `StoreView` 可读。**契约外照常导入、不丢数据**，只是不被当作已验证；下游能力判断据此降级。
   - 契约取代每个任务各写一份的连接键 / 同类风险清单。D27 第 3 条的逐跳计数照常，作为契约验收的一部分。
3. **静默失败必须转为显式状态。**
   - 轨道角色审计：每条轨道 / 进程得到一个角色（设备 / 主机 / 元数据 / 未识别）。未识别轨道上出现完整事件（如 `ph=X`）时计数并告警，同时使适用性判定为契约外。不因有 `dur` 就把未识别轨道当设备。
   - unknown 与未识别项按"格式身份 + 原生标签或结构特征 + 原因"归并，报告条数、已知时长、缺时长数与代表性来源，不逐条告警。
   - 多信号设备判定（并集）保留为可选，找到有证据的独立信号后再做。
4. **已证实是设备活动、必需字段齐全的 unknown 记录进入 E**（用户 2026-10-15 确认）。
   - 以 `kernel` 进入，`ktype = unknown`，原生类型字段原样保留；已有 `kernel.ktype=unknown` 的 schema 取值，不新增事件类型。
   - 依赖类别的结论（compute / comm 总量、搬运占比、利用率）不把 unknown 计入或排除出分母，而是报告 unknown 占比并按 07 §2 降级；不依赖类别的结论（设备总时长、原生归属、按名称聚合）可直接使用。
   - 历史 55 份样本中 14 条 unknown 的处置与事件登记为允许变化，其余逐字节不变。
   - 不改变已有类别规则：历史 `allreduceAicpuKernel`（comm 类别，因重复表示风险处置为 unknown）不在本条范围内；契约登记为"可能重复表示"的记录不进入。
   - 曾考虑的替代方案：不采纳第 4 条，接受"补表之前该部分不可分析"。未采纳。

**理由**：
- 第 1 条：T8.1 的断点是我们自己的默认值造成的，却被当成厂商格式漂移追查了两轮。不声明的配置无法比较，也无法复现。
- 第 2 条：指纹与适用性是两个问题。只有指纹时，同一套解释被套在范围外的输入上，结果看起来仍然是"已知"。
- 第 3 条：显式失败（unknown、unowned）至少留下痕迹；静默失败让分母自己变小，所有比例照样好看。
- 第 4 条："谁发起"与"属于哪类"可以分别建立证据（上游 torch_npu 的 flow 关联也不先过分类白名单）；类别未知不应让不需要类别的结论一起不可用。

**代价**：每个格式版本多维护一份契约；导入摘要新增适用性判定与归并计数（L-字段，1.0-rc 期内可加）；第 4 条改变 E 的实际内容与 14 条历史记录的输出，测试预期随之更新（T8.1 负控制 `KERNEL_FUTURE` 从"在 R、不在 E"改为"在 R、在 E、类别 unknown"）。

**影响**：[05 §4 / §4.1 / §4.2](05-probes-and-vendors.md#4-厂商契约) 第 12 条、[07 §1](07-analyzers-and-reports.md)、[10 P0](10-roadmap.md)、[12 §8](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/12-codex-handoff.md#8-当前待办)、任务单 [T8.3](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-18cd774a5eb9)。不改 L-核心，不改 `linker.py`、原生关联算法与 reason 枚举。

> **执行进展（2026-10-16，T8.3 审核）**：第 1–4 条已在 T8.3 实现，Gate 未通过（[设计者审核](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-ed6a5f5f7031)）。背景第三条说设备轨改名是"已知唯一"可能给出错误肯定结论的路径；T8.3 又证实了两条：C7 的同值异域字段连接（已修复），以及设备轨整条缺失时判 within（B3，交返工）。本条决策内容不变，补充规则见 [D29](#d29--判定一致性结构证据优先于名称契约条目须被执行或被测试)。

---

### D29 — 判定一致性：结构证据优先于名称，契约条目须被执行或被测试

**日期**：2026-10-16
**状态**：已定（设计者裁决）。不改 L-核心，不改 E 的含义；承接 [T8.3 返工轮](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-eeed26a375af)。
**背景**（[T8.3 设计者审核](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-ed6a5f5f7031) §0、§2）：
- **B1**：轨道角色表先比主机进程名，后看设备结构。Kineto 的设备 pid 与主机 pid 进程名都是 `python`，于是 NVIDIA 设备执行轨全部被判为 host：21 份 Kineto 规则历史来源中有 20 份，加上 A100 两个当前窗口。codex 在自己的 Gate 审查中发现，设计者复核扩大了范围。这是"厂商标签被当作判别依据"第四次出现（前三次见 D25、D27、T8.2 的 `Python` 目标名）。
- **B2**：D28 第 4 条要求 unknown 入选的前提是"轨道角色是设备执行轨"，但入选判断与角色判断是两套独立代码，没有一致性约束。角色审计只报告、无下游消费，出错时没有任何反馈。
- **B3**：设备轨整条缺失、身份齐全时判 within，R = E = 0，无告警；条件列表为空也判 within。D28 第 2 条列了"必需的结构特征"，契约中没有。
- **B4**：契约约一半字段没有代码读取，真正执行的依赖检查在格式模块里另写一份。
- 共同点：验收只断言计数与"无告警"。把角色判定改成全部 host 或全部 metadata，相关测试零失败。

**决策**：
1. **同一事实的多个判断，须同源或有一致性门禁。**
   - "这条记录是不是设备活动"由入选路径与轨道角色共同回答。unknown 入选（D28 第 4 条）调用与轨道审计同一份角色判定。
   - 门禁（CI + 验收，全部真实样本）：每条规范设备事件所在轨道的角色为设备执行轨；设备执行轨上的每条完整事件，要么进入 R，要么由契约登记为结构记录、重复表示或已知非设备类别，并计数。
2. **结构证据优先于显示名称；冲突必须显式。**
   - 角色判定先用有依据的结构信号（官方定义或在全部已登记样本上零重叠的结构规则），名称只在没有结构证据时单独作依据，且登记为依赖。
   - 名称与结构冲突时，按结构判定，并以告警上报冲突，该 trace 判为契约外。不得由名称静默覆盖结构。
   - 某格式的名称不区分角色时（如 Kineto 的进程名），契约不把它声明为角色依据。
3. **每份契约至少有一条必需结构条件**：存在至少一条设备执行轨，且其上有完整事件。不满足时判契约外并告警；确无设备负载的窗口由采集侧显式声明，不由导入器猜测。条件列表为空的契约无效，加载时校验结构。
4. **契约条目须被执行或被测试绑定。** 每个条目要么由判定代码读取，要么有一致性测试把它与执行代码绑定（如每条声明的标签依赖对应一个审计钩子和一个变异用例）。两者都不满足的内容移到契约外的说明部分。厂商格式模块中不另写契约已声明的名称常量。
5. **新增判定的验收写法**（同时写进 [12 §5](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/12-codex-handoff.md#5-测试要求) 与 [codex-tasks README §3](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-88ac2cdff8ad)）：
   - 写出必须成立的性质，在全部真实样本上以门禁检查，不只断言计数；
   - "预期无告警"必须配同类输入上的阳性对照；
   - 把新增判定改为常值或交换分支时，至少一项测试失败（变异杀伤），Gate 输入附变异结果。

**理由**：
- 第 1 条：只报告、无人消费的判断得不到任何反馈，必须用不变量把它与被消费的路径连起来。
- 第 2 条：D28 规定了依据等级，没有规定依据冲突时谁让位；本轮让最弱的证据覆盖了较强的证据。冲突转显式，与 D28 第 3 条"静默失败转显式"同理。
- 第 3 条：R = 0 而判 within，是 D28 想消除的那类错误肯定结论。
- 第 4 条：声明与执行各写一份，会各自漂移。
- 第 5 条：检测器坏掉时，"零告警"预期照样成立；计数相等也证明不了分类正确。

**代价**：修改公共角色判定会改变全部六份格式契约的解析身份（判定模块在每个版本的指纹闭包中），格式评估摘要随之变化，须预登记；R、E、原生关系、已知类别覆盖与证据索引预期不变。每个新判定多写性质门禁与变异用例。

**影响**：[05 §4 / §4.2](05-probes-and-vendors.md#4-厂商契约) 第 12 条、[12 §5 / §8](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/12-codex-handoff.md#8-当前待办)、[codex-tasks README §3](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-88ac2cdff8ad)、[T8.3 §9](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-eeed26a375af)。

> **执行进展（2026-10-16，T8.3 返工复审）**：第 1–5 条已在 T8.3 返工轮落地，返工轮 Gate 通过，附遗留 L1–L6 转 T9 §0（[复审](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-81d74b957ee6)）。复审对本决策的补充：
> - 第二信号（Kineto `pid == args.device`）原定只放在验收与 CI，生产对 `pid ≠ args.device` 仍静默判 within。**补充裁决**：把它做成**支持范围条件**（`pid ≠ args.device` → 范围失败），**不做**角色判据。这样它不改变 R/E（避免"共同失效使 E 归零"），只让状态显式变为 outside。转 T9.0 §0.4（复审 §3.4）。
> - 第 1 条的"同一事实的多个判断须同源"，经谓词清点仍有不同源位置（复审 §3.1）；第 4 条在契约条件行的集合上没有被钉住（契约数据变异，复审 §3.2），字段绑定粒度也只到顶层键（复审 §3.3）。均转 T9.0。

---

### D30 — 契约条件的证据先查产物自述；每个必需条件登记生产者

**日期**：2026-10-16
**状态**：已确认（用户 2026-10-16）（此前为设计者提议）。不改 L-核心，不改 E 的含义，不改 D28、D29 的条目；承接 T9（T9.0–T9.3 拆分已确认（用户 2026-10-16），见[复审 §6.4](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-a2621015cf7c)；T9.0 任务单已编写，待下发：[T9.0](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-3e7f0f466f04)）。
**背景**（[T8.3 返工复审](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-81d74b957ee6) §2、§5）：
- 当前五窗均为 `indeterminate`。codex 返工复盘 §5.3 与设计者都接受了"NVIDIA 会话没有独立实际配置来源"，12 §8 上一版据此写入了 T9 备忘。
- 复核实测推翻了这个前提的宽义：Kineto 导出顶层有 `schemaVersion`、`cupti_version`、`cuda_runtime_version`、`cuda_driver_version` 与为真的采集开关等，生产代码不读这些键，`nvidia/session.py` 把实际配置写死为 unknown。腾昇封存的 `profiler_info.json` 经 `AscendProfiler().validate()` 得到实际配置，连同 collector.version、exporter.version 喂给 index 55，结果 within（16/16 条件 pass）；现在的 indeterminate 是因为验收喂入的是 T8.2 时期的旧身份。
- "没读到"被当成"没有"，与 D25、D27、D29 记录的"名称当判别依据"同族：用方便的假设代替查看生产者产物。

**决策**：
1. **契约的每个必需条件登记五项**：证据生产者、产生时机、来源引用、缺失策略、影响的结论。
2. **判定某条件"不可观察"之前，先清点产物自述**：导出文件头与元数据键、封存的配置文件、完成标记。清点结果入预登记。"只在为真时写入"的开关，缺键结合 collector 版本解释（缺键可能是"false"，也可能是"未记录"）。
3. **已封存采集的派生事实写进新 run，不就地改旧 store。** 例如从封存 `profiler_info.json` 读出的实际配置。不复制请求值充当实际值。
4. **完整性的认证只来自采集端**（丢弃计数、序号）。导入端只允许精确 ID 的单向检测（关联闭包孤儿、收尾标记缺失），作为"发现丢失"的负证据；没有发现不等于完整。

**理由**：
- 第 1 条：缺证据有两种原因：没有生产者，或有来源但没被读出来。只有登记了生产者，两者才分得开。返工轮五窗的 indeterminate 主要属于后者。
- 第 2 条：本轮实例见背景。判定"不可观察"前先看产物，才不会把代码没读的东西登记成不存在。
- 第 3 条：`StoreView` 读取的是当时持久化的评估；旧 store 不会自动获得修复，应对原件导入新 run，并比较完整解析身份（codex 返工复盘 §4.3）。就地改写会抹掉"当时用了哪套解释"。
- 第 4 条：Kineto 只在 VLOG(1) 时查 dropped 且只写日志，JSON 不含丢数据计数；CUPTI 与 nsys 的完整性信号都来自采集端【调研】。导入端能做的只有"发现丢失"的负证据。

**代价**：每个必需条件多一行登记；派生事实写新 run 后，旧 store 与新 run 并存，须按完整解析身份区分。NVIDIA 的 `exporter.version`、`execution.mode` 仍无导出来源，由设计者逐条裁决：保留 required 并接受 indeterminate，或改为 conditional 并写明理由；不得为了 within 下调要求。

**影响**：[05 §4](05-probes-and-vendors.md#4-厂商契约)、[12 §8](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/12-codex-handoff.md#8-当前待办)（证据生产者表、完整性证据）、[10 P0](10-roadmap.md)、[T8.3 §9.9](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-4c7c9713f7d1)、T9 任务单（[T9.0](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-3e7f0f466f04) 已编写，待下发；T9.1–T9.3 待编写，各在前一段 Gate 后编写）。


**2026-10-18 执行补充（不改决策）**：T9.0–T9.2 已通过独立Gate。T9.1从封存产物读取配置/schema/版本并写新run；完整五窗重放证明旧窗仍缺有来源的execution.mode，NVIDIA另缺独立exporter.version，因此不将背景中的单窗16/16复现推广为五窗within。T9.3新Ascend模型窗口具有工作负载源码声明的eager来源，正常两窗within；官方modules档超出perf配置范围则outside。旧store、必需条件和历史未知均不回写。详见[T9.1执行](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-bb2b957b04aa)与[T9.3执行](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-61e29505d51c)。

**2026-10-18 设计者裁决（补充）**（[设计者审核](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-79d0492278f2) §6、§1.5）：本条代价条款把 NVIDIA `exporter.version`、`execution.mode` 的取舍留给设计者逐条裁决，[T9.1 任务单](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-6bda9d9f5ed8)却已先行写定。本轮由设计者裁决并追认其写法：
- 两项**保留 required，接受 indeterminate**。理由：NVIDIA 导出里没有这两项的来源，不得为了 within 下调要求。
- 腾昇新窗靠 workload 源码声明的 eager 来源达到 within 的做法保留；通用 record 没有这类来源，不得套用。
- 流程更正：此类保留给设计者的裁决，今后须先在本文件提议（见 [12 §7](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/12-codex-handoff.md#7-提交与汇报) 2026-10-18 新增规则）。

---

### D31 — P0 吞吐验收改为三项并报，退役单一 accepted 速率

**日期**：2026-10-18
**状态**：**已确认（用户 2026-10-19）**（此前为设计者提议，2026-10-18）。2026-10-19 用户采纳：[P0 ③](10-roadmap.md#2-p0--store-与-schema) 改为 ③a/③b/③c 三项并报，500k accepted/s 退役为历史基准（T7 18.0 万/s、T9.3 20.5–21.3 万/s 的 failed 记录保留不改）；据此编写 [T9.5 任务单](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-06e993298ce0)。历史：裁决前 ③ 的现行文字与门槛未改、③ 维持 failed、P0 不退出。承接 [Q9](#q9--p0-吞吐门槛在原生优先路径下如何推导)（Q9 随本条关闭，2026-10-19）。
**背景**（[设计者审核](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-79d0492278f2) §1.3。可信度沿用审核标注：【已核实】= 设计者亲自重跑或 grep；【复核】= 复核代理实测，设计者未逐条重跑；【推断】= 未实测）：
- 现行 ③ 为"单 writer ≥ 50 万事件/秒入队，同时报告持续落盘速率、积压与丢弃"。T7 实测 18.0 万/s，T9.3 实测 accepted 20.5–21.3 万/s，均为 failed。
- **该指标测到的是"填满队列的速度"**【复核】：accepted/s ≈ 队列容量 ÷ 循环耗时。100k heartbeat 中 accepted ≈ 65,595 ≈ 65,536 + 填满期间排空；同一循环 10 万次 14.9 万/s、100 万次 1.5 万/s、300 万次 7.4 千/s，随测试长度漂移，对"长时间采集不丢数据"几乎无信息量。
- **budget.json 的"持续排空 2.32–2.38 万/s"不是并发速率**【复核】：它是生产者停止后的独占尾部排空（尾部 flush 约 2.4 s 排 65.5k 条）。dispatch 画像生产期 10 s 内只落盘 1,918–1,928 条（约 192/s）。
- **并发时排空被 GIL 交接压垮**：【已核实】Writer 生产者线程与磁盘线程在同一 CPython 解释器（`threading.Thread`，`writer.py:139`），压缩也是线程。【复核】磁盘线程每事件 1 次 write + 1 次 lseek（strace：5 万条 50,013 write / 50,222 lseek），每次系统调用后重新抢 GIL，有 CPU 密集线程时每次最多等 5 ms 切换间隔。【已核实】设计者重跑 a3b2_contention：无竞争 3.25–3.28 万/s；纯 Python 忙线程（不碰队列锁）switchinterval = 5 ms 时 0.36–0.45 万/s；0.1 ms 时回到 2.6 万/s（复核方首跑同条件为 331–957/s）。不碰锁也塌缩，主因是 GIL，不是队列锁。
- **稳态节拍扫描**【复核】（op 事件，6 s）：供给 ≤ 2 万/s 无丢；3 万/s 丢 1.7k；5 万/s 排空 1.5 万；10 万/s 排空 4.1k；20 万/s 排空 1.3k，供给越高排空越低。本机无损持续上限约 2–2.5 万/s（生产者节拍休眠让出 GIL 时）。本机为 py3.9、鲲鹏 640 核、tmpfs，预算原环境为 py3.11 容器 `--cpus 4`、ext4；t93_budget 三画像在主机复测与 budget.json 同量级。
- **入队本身到不了 50 万/s**【复核】：emit 接受路径 3.8–4.0 µs（py3.9），alloc_corr 另约 1.0 µs；队列满时拒绝 4.6 µs，比接受更贵。突发可撑时间 T = C/(λ−μ)：λ = 50 万、μ = 3.3 万时约 0.14 s。
- **默认 perf 画像通过不代表真实模型可承载**【推断】：3013/s 通过，是因为预算工具的生产者按节拍休眠、让出 GIL；真实模型前向线程持续持 GIL 时，排空可能塌缩到数百/s，届时 3013/s 也可能丢。须用真实或 GIL 繁忙的生产者复测。
- 500k 的来源画像是"每个 aten 调用在线写 op"，已被 [D22](#d22--采集层复用官方-profiler不做源码级融合) 移走。Q9 在 2026-10-15 已定"不再用一个入队速率代表 store 能力"，却没有改 ③ 本身：同一事实两处表述不一致（审核 §4.1 ①，设计者自身错误，D29 第 1 条在设计文本上的再犯）。

**决策**（设计者提议，用户 2026-10-19 采纳；采纳后的 ③ 定稿文字见 [10 P0 验收 ③](10-roadmap.md#2-p0--store-与-schema)）：
1. **P0 ③ 改为三项并报，退役单一 accepted 速率。**
   - **③a 热路径成本**：emit µs/事件（中位 + p99），按登记环境测。门槛由 P1 探针开销预算（N1）反推；P1 前先报告，不设数值门槛。
   - **③b 并发无损持续速率**：生产者与排空并发，生产者持 GIL 繁忙（预登记一个 GIL 繁忙画像）；节拍扫描 ≥ 60 s，取 drop = 0 的最大供给。对每个登记的在线画像（默认 perf；dispatch(each) 按窗口）要求 drop = 0 且 flush 完成。
   - **③c 突发吸收**：报告 C/(λ−μ) 与队列容量；窗口画像的峰值事件数须 ≤ 可吸收量。
2. **500k accepted/s 作为历史基准保留**：T7（18.0 万/s）与 T9.3（20.5–21.3 万/s）的 failed 记录不改，不再作为门槛。
3. **裁决前 ③ 维持 failed，P0 不退出。**（历史，至 2026-10-19。采纳后 ③ 按上述三项并报判定，P0 仍未退出，待 [T9.4](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-e525188761b6)、T9.5 与 P0 退出复审。）

**理由**：
- 单一 accepted 速率随循环长度漂移，也不反映丢失（背景第 2、3 条）：通过与否取决于测试写多长，而不是 store 能否无损承载。
- ③a 保留了入队速率里仍有意义的部分，即每事件热路径成本；入队 3.8–4.0 µs 已决定 50 万不可达，该成本的合理门槛应来自探针开销预算（N1），而不是一个孤立的速率。
- ③b 测的是真正要回答的问题：在线画像在生产者持 GIL 时是否无丢。并发排空在 GIL 竞争下塌缩到数百至数千/s（独占尾部排空为 2.32–2.38 万/s），单一入队速率看不到这一点。
- ③c 给出可核验的突发上界：λ = 50 万、μ = 3.3 万时只能撑约 0.14 s，窗口画像的峰值事件数必须落在可吸收量内。
- 500k 的来源画像已被 D22 移走，保留它作为门槛，会让 Q9 与 ③ 继续各说各话。

**这不是降门槛**：新 ③b 在 GIL 繁忙画像下预计当前实现不通过（背景【推断】），仍需 Writer 消费端重构（T9.5）才能通过。被退役的是已证明测错对象的单一速率，不是把 50 万换成一个更容易达到的数。

**代价**：
- ③ 的验收由一个数变为三项，需新增预登记一个 GIL 繁忙画像并做 ≥ 60 s 的节拍扫描；③a 在 P1 前只有"已报告"，没有通过线。
- 并发无损要求预计推动 Writer 消费端重构（T9.5：消费者移出 GIL、校验后移或每签名一次、导入器改为 Writer 端阻塞背压等，见[设计者审核](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-79d0492278f2) §7 第 3 步）。

**影响**：[10 P0 验收 ③](10-roadmap.md#2-p0--store-与-schema)（2026-10-19 已改写，旧文字保留为历史）、[12 §8](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/12-codex-handoff.md#8-当前待办)、任务单 [T9.5](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-06e993298ce0)（2026-10-19 设计者编写，待下发；按 ③a/③b/③c 预登记）、[Q9](#q9--p0-吞吐门槛在原生优先路径下如何推导)（由本条承接，已关闭）。

**补充（设计者提议，用户 2026-10-19 采纳）**（来源：[T9.4/T9.5 下发前审核](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-47315ffad958)；不改 D31 的三项结构与"P1 前 ③a 不设门槛"）：
1. **③a 报告两部分**：emit 调用成本（受控协议）与被测线程进度比 R(r)。理由：D31 原文“含为把事件交给消费端所做的全部工作”应包含同进程消费端占用 GIL 的时间，只测 emit 调用会漏掉约 90%（主机实测 3013/s 下 13.1% 进度损失）。P1 前仍只报告，不设门槛。Stage 1 回归门由“emit ×1.10”改为“R(3013/s) 成对比值中位数 ≥ 1 − δ/R_baseline”（R_baseline = 基线 ≥ 5 次 R 的中位数，δ = 同组极差；见 T9.5 §4.4）。
2. **③c 的“可吸收量”以实测倍数扫描确定**，公式只作交叉检查，冲突以实测为准（[D29](#d29--判定一致性结构证据优先于名称契约条目须被执行或被测试) 第 1 条）。
3. **T9.5 P-dispatch-window 重定义**：由“×4、同一窗口时长内发出”（不可达：50–72 万/s）改为“计数框、`aten::` 计数较大一家的真实算子序列回放、实测窗口间隔、≥ 10 窗”，原 ×4 余量改为倍数扫描报告。这是在下发前修正一个不可达参数，不是看到结果后调低画像。同步第二、三轮修订：窗间隔内被测线程保持忙（持 GIL，不 sleep）；窗口间隔取与 N 同负载的 `nvidia-v5-restored/data/b00–b07-attach` 中窗口边界停顿的最小值（1.2496 s）；加积压条件（每窗起点 `pending()` 不随窗序上升，且任一窗起点 ≤ 0.5 C）；③b 对全部登记画像每个 3 次全过（比 D31 原文“预登记一个 GIL 繁忙画像”更严）。
4. **[10 P0 验收 ③](10-roadmap.md#2-p0--store-与-schema) 的文字已于 2026-10-19 用户采纳本补充后按本补充改写**（此前约定"确认前不改"）。

---

### D32 — record 自动注入范围：只注入 wrapper 直接启动的 Python 目标

**日期**：2026-10-18
**状态**：**已确认（用户 2026-10-27，见 [D45](#d45) 第 6 条）。** 原状态：设计者追认，待用户确认。范围收窄由实现方在 T9.3 中完成（最终生产提交 `92de361d`），事先未进本文件。
**背景**（[设计者审核](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-79d0492278f2) §1.5、§4.2 第 4 条）：
- T9.3 真机暴露：腾昇 SDK 的分析 Python 子进程继承了注入环境，造成额外的失败附件（fake 后端测不到）。
- 实现方据此把自动注入收窄到 wrapper 直接启动的 Python 目标。时序：首见 `preregistration-sdk-rework.json`（16:30），16:31 codex 内部设计复核（[design-review.md](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-138275b467e3)），代码 `92de361d`（16:35）。
- 该变更未进 DECISIONS，审核时 [02 §3](02-architecture.md#3-目标接入attach--wrap--launch) 仍写"子进程继承"，违反 [12 §7](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/12-codex-handoff.md#7-提交与汇报) "不要自行改设计，先在 DECISIONS 提出并等待确认"。依据只有 T9.0 头部"用户授权修订任务单、顺序完成 T9.0–T9.3"的概括授权；授权顺序执行不等于授权改设计。

**决策**：
1. record 只自动注入 wrapper **直接启动**的 Python 目标，以**完整 proc_key**（不是进程名）匹配父身份。
2. 后代进程与 worker 须显式 attach；fork / worker 不继承 writer。
3. 撤回 02 §3 "子进程继承"的自动支持声明。
4. 对 P5 多进程（vLLM TP、torchrun）记为**当前限制**；后续方案（显式 rank attach 或 launch 外壳）在 P5 设计。

**理由**：修复真机缺陷（SDK 分析子进程继承注入）；判据是结构身份（完整 proc_key），不是名称，符合 [D29](#d29--判定一致性结构证据优先于名称契约条目须被执行或被测试)。

**代价**：vLLM / torchrun 的 worker 不再自动采集，须显式 attach；`bash -c` 包装的目标不注入，record 退出 2。

**流程更正**：此类范围变更应先进 DECISIONS（可先由实现方提议），再改代码。新规则见 12 §7（2026-10-18）。

**影响**：[02 §3](02-architecture.md#3-目标接入attach--wrap--launch)（attach / wrap / launch 行与子进程继承声明）、P5 多进程设计、任务单 T9.4（不改注入范围）。

### D33 — 恢复“attach 不改被测代码”

**日期**：2026-10-20
**状态**：**用户主动提出**
**决策**：
- 用户接受官方 profiler 固有扰动作为采集代价。显式调用 `handle.step()` 推进窗口的方案只作为一种可选项，不作为默认模式。 默认情况下还是保持“attach 不改被测代码”的设计。
- 不过路线细化必须正视两个与性能无关的**数据完整性边界**，它们的处置不属于“用户接受扰动”的范围：单个 trace 超约 65,536 设备事件导入为 partial（丢按位置排序的连续尾部，[T9.3 设计者审核发现 5](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-79d0492278f2)）；导入耗时与内存随事件量线性增长（6 万设备事件约 110 s / 2.5 GiB，合成 trace）。所选路线须给出超限行为或窗口上限的显式设计.

<a id="d33-performance-acceptance-20261026"></a>

#### D33 补充 — 初期使用范围的离线性能成本验收通过

**日期**：2026-10-26。**状态**：用户明确接受并要求记录。

**用户意见原文**：

> 本项目的初期用户不会进行过大规模的profiling，因此我认为当前“4,000 条设备事件、5—7 万条来源记录的短 trace，在已验证的 ext4 环境中，当前导入成本约半分钟” 这个性能在当前阶段可以接受，当前优化后的D33方案B在性能成本上可以通过验收，不阻碍后续的生产推进。  等未来需要拓展到大规模profiling时再回头考虑导入器的成本优化。

**处置**：当前优化后的 D33 方案 B，在初期短 trace 使用范围内的**性能成本验收通过，不阻碍后续生产推进**。适用画像为约4,000条设备事件、5—7万条来源记录，采用已验证的全程ext4工作区。NVIDIA/昇腾Qwen原件冷导入分别28.46/31.97秒；这是既有实测与用户接受的阶段性成本，不新增严格30秒SLO，也不以模型名称或参数量代替trace规模。

**后续优先级**：进一步的大规模profiling导入成本优化后置，待实际扩规模需求出现时重新评估；不要求先完成这类性能优化再推进生产整合。采集完整性、身份、关联、资源、持久化与Reader正确性仍按各自合同验收。

**历史与并行任务**：原S4超时及其他失败记录、冻结候选、机器核验结论保持原样；本决定记录用户的性能验收处置，不改写历史实验为成功。单独登记的04续验按其原登记管理，本次文档变更不启动、停止或修改任何任务。不替代Writer Gate、Stage 1、P0等独立裁决，也不执行默认切换或自动发布。

**依据与记录**：[独立验收意见](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-192b849c99ce)、[性能处置JSON](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-d4ffaf4ba943)、[原分段实测](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-b6ebe951d920)。

<a id="d33-default-integration-20261026"></a>

#### D33 补充 — 完整 B 链路生产默认

**日期**：2026-10-26。**状态**：用户明确要求实施；整合检查通过，提交与复核见[生产交付](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-dbcab1a14471)。

**决定**：以 04 轮冻结候选逐项整合当前 dev-zkm。CLI/Python record/attach 默认 final；windowed 显式保留。Plan B 的 inspect/finalize/StoreView 分页迭代默认有界，旧全量 API 维持返回语义。正常退出、封存、身份绑定、原件守恒与失败后新 run 恢复均保留。

**当次验收环境**使用 ext4 保存采集、导入结果和分析工作副本。当时的实现检查挂载类型。现行版本按使用者选择的目录安排存储，见[使用指南](usage.md)。

**授权与历史**：本次用户授权生产整合及默认切换，使用新的登记与验证目录；旧 STOP、失败现场、冻结候选及原结论保留，不调用旧自动发布脚本。性能接受沿用初期短 trace 决定，不新设 30 秒 SLO，不补写历史吞吐失败为通过。

**交接**：保持已验收 Writer 和现有 T9.7 共享组件，先完成 D33 提交，再由 T9.7 接入其 Writer 工厂。此次默认切换不代替 Writer Gate、Stage 1、P0 或 SDK 无损裁决。

---

### D34 — T9.4/T9.5 读取、批次与测量边界补充

**日期**：2026-10-20。**状态**：用户在本会话明确采纳审查建议，授权先修订任务单、再实现。

- T9.4 扩展 M8 公共读取校验/错误传播与 M9 质量、身份/lineage、分阶段风险关闭；M7 明确首次屏障及空队列前提。导入 completion 与当前 read_integrity 分开；旧原件/派生/事件语义不改。
- T9.5 按 §4.7 补窗口减速门、完整 A/B 比较、噪声上限、供给/节流分因、字节预算与退出有界；候选不能用自报时间上界放大 kill 允许损失。D31 三项结构与 P1 前无绝对热路径门槛保持。
- P0 退出须关闭 M9 中的 P0 项，不能由两项任务测试通过替代；P1/P2/P4/P3 的成熟度各自验收。代理写者裁决与设计者选型 Gate 保留。本轮不实施 D33 默认步进改造，不改变 D32 注入范围。
- 具体生产入口、反例及预登记以 [T9.4](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-e525188761b6) 与 [T9.5](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-06e993298ce0) 2026-10-20 补充为准。

---

### D35 — T9.5 校准噪声的受控诊断提议

**日期**：2026-10-20。**状态**：实现方提议；仅执行诊断，不作为已批准的正式环境变更。

首轮登记环境中，单窗 slowdown 与 R(3013/s) 的相对极差超过任务单 5% 上限，不能冻结候选阈值。保留全部样本，不剔除高耗时样本、不提高容差。宿主可见 640 个逻辑 CPU，跨 8 个 NUMA 节点；当前容器只有 4 CPU 配额，但未限制亲和性。调度迁移是待检验的解释，不是已证实原因。

提议在同一镜像、4 CPU/16 GiB、同一 ext4 存储和未改的解释器设置下，做最多两组诊断复测：限定 CPU 0、2、4、6（同 NUMA 节点、不同物理核，实际拓扑入证据），每组对 G1/G2 单窗和 R(3013/s) 各测 5 对；其他高频点不混用首轮数据。该复测只回答亲和性是否降低波动；即使通过，也须经设计者确认该环境并完整重跑 Stage 0，不能直接放行候选/Stage 1。若仍超限，停止自动重跑，提交测量协议裁决；不以任务完成要求代替有效证据。

---

### D36 — T9.5 分组校准与独立复核授权

**日期**：2026-10-20。**状态**：用户明确采纳，先修订任务单并预登记，再继续。

单窗时间改为每组 32 个独立新 Writer 窗口、5 组，组内总 Writer 时间 / 总 empty 时间；保留全部原始样本。R 每次 60 s；5% 噪声上限保持；先同版本 A/A 对照再 A/B。两臂各自独立 empty，顺序平衡且固定；正式环境沿用原亲和性，D35 不转为正式环境。详见 [新协议](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-7b84ef188a50)。统计无效即停止，不自动追加样本或容差；旧失败证据不覆盖。

用户同时授权组织独立代理复核并提交裁决依据，覆盖 T9.4 A7 与 T9.5 协议/选型审查安排；不预先批准 Gate、不取消 B 代理写者裁决、真机验收或 P0 退出条件。

---

### D37 — T9.5 Gate 裁决：在线 emit 按模式分契约，弃用以现行 Writer 为参照的时间比较（设计者提议，待用户确认）

**日期**：2026-10-21。**状态**：设计者提议，**待用户确认**。**2026-10-22**：第 1、2 条撤回，第 4 条按 [D39](#d39--t95b-gate-裁决选-b2x-类不保留-astage-1-前插-t95creader-流式化t96为-p0-退出前置) 第 4 条处置。**2026-10-21 晚修订**：第 1 条（背压）**暂缓**。设计者重做的 B 类原型 B2X 在不阻塞的前提下，P-dispatch-window G1/G2 的 k=1/2 都零丢（smoke，见[审核 §8](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-fe14eae2f1ea)），选型重新打开；第 4 条仍然成立。依据：[T9.5 Stage 0 Gate 设计者审核](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-44739a19cd50)。Gate 已选定同进程候选 A、淘汰候选 B（原型形态）；Stage 1 待本决策确认后放行。

1. **在线 emit 按模式分契约**：常驻语义事件（module / route / compile / health / counter，P-perf）保持“永不阻塞”。按需开启的 `dispatch(each)` 改为**完整性优先的有界背压**：积压达高水位时 emit 有界等待排空；等待时间累计并作为事件落盘，使扰动可见；超时（消费者死亡或挂死）则按类型计 drop 并记 `writer_failure`，不无限阻塞（T9.5 不变量 9a）。理由：在“永不阻塞 + 同进程纯 Python 消费 + G1/G2”下，P-dispatch-window 结构上过不了（A 实测排空约 1.25 万/s，需求约 2.4 万/s）；而 dispatch(each) 按 [D22](#d22--采集层复用官方-profiler不做源码级融合) 只用于精度采集或指定缺口，其扰动（+34% 到 +263%）本就不产出性能数字，在这个模式下丢数据的代价大于阻塞的代价。
2. **③b 的 P-dispatch-window 判定**：N = 37,850、间隔 1.2496 s、G1/G2、≥10 窗 ×3 均不变（不调低画像）。在背压模式下要求 drop = 0、flush 完成、Reader 内容一致；另报背压等待总时长 / 周期与周期级进度比 R_cycle。倍数扫描 k = 1/2/4/8 照旧只报告。背压下 ③c 的可吸收量记为“背压，不适用”，只报余量。
3. **D31 结构不变**：③a 两部分在 P1 前只报告，不设门槛；P-perf G0/G1/G2 ×3 在不阻塞语义下无损的要求不变。
4. **时间与进度的比较不再以现行 Writer 为参照**：现行 Writer 在 G1 下只能排空约 280 条/s，丢弃一半以上的事件，它的耗时与 R 是“不干活”的下界。因此：
   - 撤下 T9.5 §4.7 第 1 条的单窗耗时门及其 A/A 前置条件（[D36](#d36--t95-分组校准与独立复核授权) 协议中“A/A 不过则停止”的作用随之失效）；A/A 失败数据与原裁决保留，不重跑；
   - “不能靠减速过关”改由周期级进度 R_cycle 承担，并与 drop、等待时间一起报告；
   - A1 的 R 回归门参照改为 **Stage 0 原型 A**：G1、3013/s，同会话 ABAB ≥ 5 对，容差为原型 A 的 δ/R = 2.0%；
   - G2 改报全线程进度比（被测线程 + 背景线程）。被测线程 R 只作附表，因为可被“饿死邻居线程”操纵：原型 B 在 G2 下 R = 1.80，背景线程进度掉了 95%。G2 不进任何回归门；
   - 流程上，下发前自检新增 **Q14**：任何“候选 vs 基线”的时间或进度比较，先核对两边持久化的工作量是否相等；不等则只能并报，不能作为门。

**否决第 1 条的后果**：Stage 1 不放行，另开 Stage 0′ 研究 B′（无锁或成批交接、廉价序列化）或原生编码扩展，并先提附录 A #19 的代理写者澄清；P0 退出相应推迟。设计者不推荐。

**影响**：T9.5 任务单（§1 判据、§3 不变量 8、§4.3、§4.7 第 1/3 条、A1；确认后由设计者按下发前自检修订）、[10 P0 ③](10-roadmap.md#2-p0--store-与-schema)（确认后改写）、codex-tasks/README §5（加 Q14）。

---

<a id="d38--附录-a-19-澄清写者--writer-实例的唯一物理写盘进程允许登记代理设计者提议待用户确认"></a>

### D38 — 附录 A #19 澄清：写者 = writer 实例的唯一物理写盘进程，允许登记代理（设计者提议，用户已确认）

**日期**：2026-10-21。**状态**：设计者提议，用户确认同意。用户同日要求起草。只在 T9.5 选定进程外候选（B 类，如 B2X）时生效；若选 A，本条不需要。

**问题**：附录 A #19 规定每个文件只有一个写者，`writers/w-<id>.json` 归该 writer；03 §6.3 规定其他进程不得代为改写该 writer 的片段。进程外方案中，事件由被测进程产生，分片与片段却由消费进程写出，字面上属于代写。#19 防的是"多个进程同时读旧版、改完写回、互相覆盖"，也就是并发写；它并不要求写盘的就是事件产生的那个进程。

**澄清（不改落盘格式、不改 L-字段）**：

1. **写者的定义**：#19 中的"写者"指一个 writer 实例（`writer_id`）在任一时刻**唯一的物理写盘进程**。它要么是该 writer 的属主进程本身（进程内模式），要么是属主为其登记的**唯一代理**（进程外模式），二者必居其一。`writer_id`、`proc_key`、`corr` 前缀、seq 与丢弃计数的权威仍是属主进程；代理只负责编码与写盘。
2. **身份与登记**：
   - 代理的 `proc_key` 在开始消费**之前**由属主写入 `attachments/<id>/state.json`（该文件的单写者仍是属主）。
   - 代理只接受属主发出、带 instance 标识的数据通道。
   - fragment 的 `proc_key` 仍是属主的；`lost` 判定仍按属主进程是否存活。
3. **唯一性与交接**：
   - 交接只发生一次，在 attach 时、任何分片打开之前：属主分配 `writer_id` 并写出初始片段，此后不再写片段与分片；代理收到 start 后才打开分片。
   - 同一 `writer_id` 至多一个代理。代理启动时须以独占方式取得该 writer 的代理锁（实现可选 `writers/w-<id>.proxy` 加 `O_EXCL`，或 flock），取不到则拒绝启动。
   - **运行中不更换代理，也不回退给属主写**；回退只允许在交接之前，即启动失败、继续进程内模式，并在附件状态写 `writer_mode` 与原因。
4. **失败语义**：
   - **属主死亡**：代理排空数据通道、封口当前分片，但片段 `state` 保持 `active`，不得写 `closed`；由 finalizer 按属主存活判定标 `lost`，`tail_unknown` 保持 True（#17）。
   - **代理死亡**：属主在附件状态写 `writer_failure {reason: consumer_lost, ts}`；此后 emit 返回 False，丢弃按类型计数（只在属主内存中，可写入附件状态作可见性参考，**不**代替 `drop_report`）；flush 返回 False；任何其他进程不得接手写该 writer 的片段或分片；store 报下界加 `tail_unknown`。
   - **代理挂死**：属主的 flush 与 close 在期限内返回失败（T9.5 不变量 9a）；record 等待代理超时后终止代理，run 记为 `incomplete`。
   - **finalizer 时序**：只要附件状态登记的代理仍存活，finalizer 不得据属主已死判定 `lost`；须先等代理退出或超时。
5. **03 §6.3 措辞**："其他进程不得代为压缩并改写该 writer 的片段"中的"其他进程"，指该 writer 的唯一物理写盘进程（属主或其登记代理）以外的任何进程。
6. **不变的部分**：分片与片段格式、`state` 取值、`drop_report` 语义、导入器的 writer（始终进程内）、counter 进程（自己就是独立 writer），均不变。

**落地方式**：附录 A #19 末尾追加一句"写者指 writer 实例的唯一物理写盘进程：属主或其登记的唯一代理（D38）"；03 §6.2 表格的 `writers/w-<id>.json` 行、03 §6.3 对应句加注。附录 A 条目数与 L-核心不变，不构成 major。

**验收要求（若选 B 类，进入 T9.5 Stage 1）**：反例覆盖代理锁冲突（第二个代理被拒）、交接前属主死亡（代理不开始消费）、属主死亡后片段保持 `active`、代理死亡后无人接手写、代理存活时 finalizer 不判 `lost`、运行中不回退。

---

### D39 — T9.5b Gate 裁决：选 B2X 类、不保留 A；Stage 1 前插 T9.5c；Reader 流式化（T9.6）为 P0 退出前置

**日期**：2026-10-22。**状态**：第 1–3 条由用户 2026-10-22 裁决；第 4–10 条为设计者配套修订，用户已于 2026-10-23 按 D41 批准实施；当前定义按 D41 修订，旧核查记录保持历史含义。依据：[T9.5b 设计者审核](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-2a47357d5a94)、T9.5c / T9.6 下发前核查（同审核证据目录）。

1. **选型**：进程外候选 B2X 类（无锁 SPSC mmap 环、生产端成批 marshal、独立消费进程校验编码写盘）是唯一 Writer 方向。**不保留 A**：同进程成批候选不做启动回退，也不再作为任何比较的参照。
2. **Stage 1 前插入 T9.5c**（[任务单](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-cdbf854eab27)）：修复复核发现的 B2X 语义缺陷，收紧契约，CI 活跑，并做缩减的确认测量。Stage 1 依赖 B2X，在 T9.5c Gate 通过、T9.6 合入后开工。
3. **Reader 流式化 T9.6**（[任务单](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-6d7e83e32eee)）是 P0 退出前的独立任务，验收从简：一个 500 万事件的 store、绝对内存门加阳性对照。生产 record 路径中的三处整读（finalize、finalize 内与导入子进程中的 `StoreView.traces()`）都要在登记画像下消除普通在线事件对象全量常驻并满足内存预算；签名、控制记录、分片、缺口、错误、设备及导入数据仍可增长（D41）。
4. **D37 处置**：
   - 第 1 条（dispatch(each) 有界背压）与第 2 条（背压下的 P-dispatch-window 判定）**撤回**：B2X 在永不阻塞下已过 ③b；
   - 第 3 条不变；
   - 第 4 条中，撤下单窗耗时门、G2 改报全线程进度、Q14 三项**采纳**；"R 回归门参照改为原型 A"一项改为参照 **T9.5c 冻结的 B2X**。参照臂为 T9.5c 证据提交 SHA 下的完整树，R_ref 与 δ 由 T9.5c S5 的 G1×3013 五对登记。按 D41，仅在有效且 δ ≤ 0.030 时取 δ_eff=max(δ,0.010)；超限为 reference_unqualified、等待 Gate，不截断取得资格、不自动扩样。G2 只报告。
5. **死亡检测契约改为结构性**，取代 T9.5 / T9.5b 的"≤100 ms 置 writer_failure"：
   - emit 路径每接受 64 条做一次无节流检查，且不依赖发布锁；发布前也检查；flusher 在 pidfd 或死亡管道上事件驱动唤醒；
   - 判据：死后被接受的事件数 ≤ 512，结构用例 ≤ 64；空闲与 G1 下时间 ≤ 100 ms；G2 下时间只报告。
   - 原条款是设计者失误：它与 100 ms 轮询周期是同一个数。2026-10-22 预演显示，多个忙线程时任何 Python 线程检测器的延迟都受 GIL 调度影响（最长 253–340 ms），无法保证时间上界。
6. **C 的语义**：C 约束 `enqueued − consumed`，该差额覆盖生产端批、环、消费端尚待逐条处理的帧。按 D41，I5b 指每条事件处理及必要批写后，写盘批缓冲的剩余带 seq 记录 ≤ 511，以消费端同点高水位作为硬判据；已反序列化未处理的帧另列。跨字段计数差及 `enqueued − written` 只作诊断。
7. **语义不变量补充**：
   - close 先停接受，再发屏障；
   - emit 返回 True 的事件，必须在 closed run 中可读，或以 seq 缺口计入 drop；
   - 帧按字节切分；单条事件超限时按类型 drop（`frame_too_large`）；后台线程的任何未捕获异常都置 `writer_internal_error`，公共方法不把内部异常抛给调用方；
   - 共享状态与帧头采用对齐 u64 格式，帧号作提交字最后写，不得使用整块清零的写法；
   - 纯 Python 无 acquire/release 屏障的残余风险继续登记。
8. **验收纪律**：
   - 语义测试在 CI 中活跑被测代码；证据回放只用于性能数字，且须绑定源码 SHA；
   - 行为断言只经公共观测面，故障注入集中在 `inject_*` 钩子；
   - 同一事实在复算工具与 CI 中用同一函数判断（D29），例如 kill 损失；
   - 工具强制"配置等于生产 Context 写者的配置"（以 ast 解析 `runtime.py` 中的 `WriterConfig(...)` 调用现场构造比对对象，不得手写字面量）。
9. **登记镜像可恢复**：原镜像 b4a5b2c8 已缺失且无存档。新登记镜像为基础镜像 `quay.io/ascend/vllm-ascend@sha256:5cf8a2b6…`（用户 2026-10-22 选定 T9.5c 第 0 步方案 (b)，不联网），必须 `docker save` 归档并登记 SHA。T9.5c 与 T9.6 共用它，CI workflow 的 digest 随之更新。
10. **流程**：README §5 正式加入 Q14，并新增 Q15：设计者交付的原型或参考实现，按候选代码要求，先经公共入口走一遍不变量并做最小变异，再交实现方。另外 Q1 补"反例是否经公共入口"，Q11 补"CI 是否执行被测代码，而不是回放证据"。

**仍待用户确认**：D38 状态行已写"用户确认同意"、标题仍为"待用户确认"，按状态行视为已确认，标题同步更正。D38 第 3 条"启动失败可继续进程内模式（现行 Writer）"与本条第 1 条如何取舍，留到 Stage 1 任务单由设计者提案、用户确认。

**影响**：
- T9.5 任务单：头部注记、Stage 1 前置、A1 的 R 回归参照（Stage 1 修订时落实）；
- T9.5b 任务单：状态改为 Gate 已裁决；
- 新增 T9.5c、T9.6；
- 12 的 P0 退出条件加入 T9.5c、T9.6；
- 10-roadmap 的 ③ 去掉背压表述；
- codex-tasks/README 的 §2 索引与 §5（Q14、Q15）。

---

<a id="d40"></a>

### D40 — 共享目录迁移后的执行环境与存储性能处置

**日期**：2026-10-23。**状态**：已确认，用户审核七处文档修改稿后授权落盘。适用于后续实验；历史环境、证据与判定按原日期保留。

1. **默认执行环境**：后续实验默认使用新工作区 `<私有开发工作区>` 下的 dtfs 共享目录。每轮记录实际输出路径、文件系统、挂载及资源配置；工作目录和输出目录分别登记，不能只根据代码所在位置推断输出盘。
2. **历史与比较边界**：历史 ext4 数值、环境身份、原始证据及通过／失败结论保持不变。后续代码性能比较在同一登记环境内进行，跨环境数值只作并列观察。
3. **本次归因**：小规模对照中，生产 Writer 在 ext4 与 dtfs 上分别约为 27,683 与 5,516 op/s。主要原因是逐条文件 flush 触发大量小块 write，放大了 dtfs 路径的小写成本；tell、fsync 和元数据发布不是主要因素。实验没有分离底层硬件、文件系统及服务各自的贡献，不能据此认定为物理硬件固有上限。依据见工作区内的[存储对照报告](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-8ab56ac39cf9)与[归因报告](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-fe8a6411ea16)。
4. **当前处置**：接受这项环境相关性能差异，暂不修改生产 Writer 的 flush 策略，也不增加 dtfs 专项优化任务。已有 B2X 语义修复、生产集成及 Reader 有界内存任务继续按各自范围推进。
5. **产品底线**：优先保证约定在线负载下的数据完整性、错误可观测性、资源边界与被测进程扰动要求。目标退出后的离线导入、导出和整理耗时允许增加，继续记录耗时并验证完成性；运行期间的采集、导出或同步等待仍计入扰动评估。异常退出沿用持久化及尾部损失契约。允许离线变慢不放宽已有在线无损、内存、故障检测、flush/close 期限与扰动回归要求。
6. **容量门槛调整**：T9.5c 原要求 `μ ≥ 70,000/s` 调整为历史容量参考，不再作为新环境的硬性通过门槛；具体测量与判定按[修订任务单](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-cdbf854eab27)执行。S3 各档原始结果与未通过事实仍须报告；S2 在线负载、I5b 等语义约束与资源预算继续验收。此次说明和 smoke 结果不构成新环境正式验收或 P0 退出。

**影响**：T9.5c 的环境登记、S3 用途与 Gate 口径；T9.6 的环境与历史预演耗时说明；T9.5、10-roadmap、12-codex-handoff 与 `personal/FlagPerf-advance.md` 的执行入口。此次只修改文档，生产代码、测试脚本和历史实验包保持不变。

**适用范围回填（2026-10-26）**：T9.5d 正式验收与 S9 收口按用户授权在登记 ext4 范围执行（[T9.5d](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-de1a85316545) §8.7、§9；[D42](#d42) 第 4 条）。据此，第 1 条的 dtfs 默认不再作为在线 Writer 验收环境的统一要求；在线 Writer 的 Store 位置由 Stage 1 任务单下发时另行决定（已由 [D43](#d43) 第 1 条决定）。第 2–6 条及此前按 dtfs 登记的历史结果、失败与环境记录保持不变。

---

<a id="d41"></a>

### D41 — T9.5c/T9.6 定向审查修订与实施授权

**日期**：2026-10-23。**状态**：用户明确批准完整实施计划。按任务单冻结、离线镜像登记、T9.6 实现验收、T9.5c 实现取证推进；不自动进入 Stage 1。D40 的 dtfs 环境及 S3 观察口径保持。

1. T9.6 的声明限于登记画像下消除普通在线事件全量常驻并满足预算；签名、控制记录、分片状态、缺口/错误、导入及设备数据仍可增长。
2. drop_report 按 writer/shard 替换，再按 next_seq 最大、身份首次出现顺序打破并列；冻结旧实现的独立差分覆盖完整 Reader 序列与 report。
3. 镜像登记和 T9.6 只允许指定 consumer_kill 子用例的 detected_within_100ms 谓词作为阶段性已知异常，保留原始退出码；其余谓词必须通过。T9.5c 最终取消例外。不以固定 243/244 总数为环境门。
4. 更正 D39 第 6 条：enqueued−consumed 才覆盖尚未消费的三阶段。I5b 定义为逐事件处理和必要批写完成后留在写盘批缓冲的带 seq 记录 ≤511，硬判据来自消费端同点高水位；跨字段差额仅诊断。计数总体、run_end 和拒收处理按修订任务单。
5. G1×3013 参照在 δ≤0.030 时取 max(δ,0.010)；δ>0.030 记 reference_unqualified，待 Gate，不扩样、不因截断获得资格；G2 只报告。
6. 管理操作与 ack 接收串行、期限含锁等待，emit 不等管理锁。死亡立即失败，有效 failed ack 可细化泛化死亡原因且不改首次失败时间；具体错误不被普通退出覆盖。正常关闭须匹配 closed ack 与正常退出，closing 不能屏蔽异常死亡。
7. Stage 1 前处置内存可见性/同步与支持平台范围、大 payload 字节预算；本轮登记环境压力观察不构成通用正确性或任意 payload 内存证明。

具体机制、反例与保留的测量矩阵以 [T9.6](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-6d7e83e32eee) 和 [T9.5c](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-cdbf854eab27) 为准。旧证据、失败与前轮自检保留历史含义。

**实施证据回填（2026-10-23，不是新增 Gate 裁决）**：T9.6 登记验收通过；T9.5c 实现与取证已交付，候选硬条件未通过。145 个登记 case 全部执行、155 个观测；V2 有 9 次 I3a 失败，S2 仅 8/15；S7 70k 有效覆盖不足，S5 参照不合格。最终 CI 292/79/21 全部通过不覆盖这些反证。Stage 1 与 P0 未放行。 T9.6 已于 `9cc96709` 先行验收，T9.5c 由 `912f7c99` 冻结后执行。S3 最高全过观察档 op50k/span70k；S1 最大 PSS 增量22,024,192 B，在预算内。原件与未通过边界见 [T9.5c Gate 输入](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-3124ca1c1b92)。

---

<a id="d42"></a>

### D42 — T9.5d S9 收口与 G1/F11 用户非阻塞处置

**日期**：2026-10-25。**状态**：用户明确要求并批准实施。用户意见优先于此前“等待 G1 资格/F11 等价裁决才可推进”的建议，不再为这两项另设审批前置。

1. **G1**：用户认为实测进度比极差 `0.035035957` 与原 `0.030` 差距不大，可以接受，不必因此挡住后续生产推进。原五对数据、`reference_unqualified`、`delta_eff=null` 与历史正式判定保留；当前推进处置为 `accepted_nonblocking`。不追加校准、扩样或删点，不将极差截断为 0.030。此决定限于本轮冻结观测，不取消未来生产回归的其他要求，也不在本轮擅自制定新的数值回归门。
2. **F11**：按用户“F11 不管，按非阻塞项处理，不阻碍推进”的意见，处置为 `waived_nonblocking`，不再等待等价裁决，不追加 F11 实验；历史记录仍是等价提案，不改写成变异已杀死或等价已证明。此处置不扩展至其他存活变异。
3. **S9**：补齐固定源码身份清单、修正 K07 的真实行为故障注入、校验历史辅助文件与 gzip 基线，独立冻结新系列，完成 store/correlate/conformance 全套各一次及最终字节比对。生产包与 B2X 候选保持原身份；发生新生产缺陷则另冻结，不拼接成原候选通过。
4. **环境与范围**：沿已授权的登记镜像、资源和 ext4 环境；不重跑正式 129 项矩阵、G1 配对或 V2/S7 死亡矩阵。S9 原有故障单测仍随全套执行。原 a01–a03 与 dtfs 失败保留。
5. **完成口径**：S9 成功后当前状态为“**S9 已收口；G1 极差与 F11 已由用户接受为非阻塞项，可继续后续生产推进。**”历史正式验收不追溯改判；生产接入实现属于后续工作，P0 不自动退出。剩余正确性、资源和平台/字节预算等要求继续适用。

执行协议及后续结果见 [S9 收口登记](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-03666bd620b7)。此条是用户推进决定，不冒称设计者已经完成新一轮技术审核。

**实施回填**：a04 的 Store/conformance 与 a05 的 correlate 构成完整通过证据；a04 证明落盘失败保留，全部冻结输入相等后仅重跑该失败套件。store 329、correlate 79、conformance 21 全过，417-case/50,040 次比较与最终字节相等完成，独立审计通过。S9 已收口；G1/F11 非阻塞，可继续后续生产推进。[交付](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-03dff9b5e6ad)。

---

<a id="d43"></a>

### D43 — Writer Stage 1 下发前的五项决定

**日期**：2026-10-26。**状态**：设计者提议；用户 2026-10-26 指示按设计者建议写成 codex 执行文档并交 codex 执行，视为批准。执行文档为 [T9.7](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-418019448c44)（Stage 1 生产接入、验收套件合并与验证预算）与 [T9.8](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-104a0f28ea18)（真实推理闭环校准）。依据：T9.5d 正式验收与 S9 收口、[D42](#d42)、[2026-10-26 进展与复盘](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-2647f73386ec)。

1. **Store 权威位置**：在线 Writer 的权威 Store 写在推理节点本地文件系统。aarch64 的 Stage 1 验收沿用 T9.5d 登记的 ext4（`/dev/sda5` 上新建目录）；x86_64 的 A100 主机登记其实际本地文件系统类型。每轮登记实际文件系统、挂载与资源身份；网络或共享文件系统拒跑。共享 dtfs 不作为在线 Writer 的验收或承诺目标，历史 dtfs 失败按原结论保留。“本地 Store → 共享存储异步归档”不在 Stage 1 范围，需要时另立任务并先定义权威副本、容量满策略、恢复与归档完成语义。[D40](#d40) 第 1 条的 dtfs 默认继续适用于不依赖在线 Writer 时延的实验（离线导入、报告等）。
2. **Stage 1 的 R 回归门**：
   - 参照臂：提交 `9a6cc661` 的完整 inference_v2 树（T9.5d 正式候选；`flagprof/` 与 `spikes/t95_gate/` 的 85 个 Python 文件与 a01–a03 冻结身份一致），git worktree 固定，同镜像、同会话运行；两棵树的 harness 文件逐字节相同，只有 writer 实现不同。
   - 数值：R_ref = 0.972481，δ = 0.035036（T9.5d G1×3013 五对，D42 已接受为非阻塞），δ_eff = δ。
   - 门：同会话 ABAB **≥ 10 对**（G1×3013，每臂 60 s），逐对比值（Stage 1 臂 ÷ 参照臂的 units/s）的中位数 ≥ 1 − δ_eff/R_ref = **0.963973**（按 `formal-ext4-20261025/summary.json` 未舍入值计算，约 0.964）。正式使用前须做 A/A 方差预演；参照对参照的中位数达不到门限时停止并提交决策备忘，不改门。另报 bootstrap 95% 区间；G2 的 R 与 R_all 只报告。
   - 工作量资格（供给 ≥ 0.98、零拒收、内容相等、节流 ≤ 1%）不成立的对记无效，按原规则最多重试 2 次；有效对不得删除。
   - 这是对 T9.5c §4 S5 回归门的数值填充，对数由 5 提高到 10 以降低离散；不改变比值定义。
3. **启动失败**：Stage 1 不实现进程内回退。代理启动失败或握手超时时，attach/record 显式失败，附件状态写明原因，不静默改用现行 Writer。[D38](#d38--附录-a-19-澄清写者--writer-实例的唯一物理写盘进程允许登记代理设计者提议用户已确认) 第 3 条的回退许可保留为将来选项，本阶段不启用。
4. **平台与内存序**：Stage 1 支持 Linux aarch64（昇腾主机）与 x86_64（A100 主机），CPython 不按小版本拒绝，实际版本随验收登记（已知：aarch64 登记镜像 3.11.15；x86_64 的 A100 主机 3.12.11）；依赖 `os.pidfd_open`（Linux ≥ 5.3），不可用时按第 3 条显式失败。共享头与帧头继续使用 T9.5c F4 的对齐 u64 单字写、提交字最后写；纯 Python 无 acquire/release 屏障的残余风险继续登记。P0 退出前须在两类平台各完成一次 A5 可见性观察（120 s，报告读取次数与回退次数）。任一平台观察到回退或内容错误即停止，并提交原生提交原语的设计评审，不扩大平台承诺。
5. **字节预算**：准入同时按事件数（C = 65,536）与在途序列化字节数限额。在途字节（生产端批 + 环 + 消费端未处理帧）上限 16 MiB，超限按类型 drop（类型名由实现提议，不改 L-字段）。计量方式须预登记；若字节计量的热路径开销使第 2 条回归门失败，提交决策备忘，不放宽任何一边。验收：单条 4 / 16 / 64 KiB 三档、消费者暂停直至拒收的画像下，PSS 增量 ≤ 64 MiB 且计数守恒；小事件画像继续沿用 23,916,544 B 预算。
6. **D38 第 4 条的落地澄清（不修订 D38）**：finalizer 仍须先等登记代理退出或超时，期限计入 record 的等待期限。超时后由 record 终止代理再 finalize。D38 所说的“run 记为 incomplete”用现有表示：该 writer 未正常关闭，按现行规则判 `lost`、`tail_unknown` 为 True，record 以非零码退出；原因只出现在 record-status / inspect 的计算结果里，不写入 manifest，不新增 `manifest.status` 取值。按属主存活判 `lost` 的位置（`manifest.py` 的 finalize 与 `status.py` 未 finalize 的分支）须共用同一个“writer 有效状态”函数，并配一致性测试。
7. **与 D33 的先后次序**：D33 的 latency-fix 候选改动了 `runtime.py`、`record.py`、`_bootstrap.py`、`_import_worker.py`、`store/view.py`、`store/manifest.py`、`cli.py`、`vendors/ascend|nvidia/session.py`，新增 `vendors/final_session.py` 与若干 `offline/*`（以其提交时的实际清单为准），与 T9.7 的落点重叠。D33 先按路径提交 latency-fix，或由其负责人明确排除，T9.7 才开始改这些共享文件；在此之前，T9.7 只做不碰共享文件的阶段 0（验收套件合并、迁移设计）。T9.7、T9.8 的正式运行一律从干净的 git worktree 冻结，不在含他人未提交改动的共享工作树中执行。D33 的 final 采集模式合入后，代理写者须在该模式下重新验证。

不变的部分：D38 的唯一代理写者、D39 的 B2X 方向与语义不变量、D41 第 7 条的 Stage 1 前置义务、D42 对 G1/F11 的处置。协作纪律（一个任务一个提交、D33 不另开分支、状态块只替换不叠加）见 [12 交接约束](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/12-codex-handoff.md) 的 2026-10-26 补充。

**影响**：新增 T9.7、T9.8；T9.5 的 Stage 1 部分由 T9.7 承接；10-roadmap、12 交接、codex-tasks 索引同步。

---

<a id="d44"></a>

### D44 — T9.8 优先反馈、六项优化与离线 Writer 通用优化复用

**日期**：2026-10-26。**状态**：用户明确批准并要求完整实施；同时授权修订任务定义、预登记和相关设计文档。

1. 次序：文档/预登记提交 → T9.8 最小真实闭环与反馈 → T9.7 共享组件/关键机制 smoke → T9.8 正式测量与 T9.7 接线 → 最终冻结验收。T9.8 基线固定 `e385f495`，后续对照另冻身份。
2. T9.8 增加跨 run 关联清单，时钟无映射只作窗口级对应；C0/C1/C2 输出差分、分层耗时、实际与潜在事件率分立。允许结论为证据不足，须交付缺失证据及反证条件。
3. B2X 的合批/编码缓存/增量 SHA/校验计划缓存提取共享生产组件并复用到离线 Writer；离线保持进程内线程、回执、batch_limit、gzip 和持久化屏障，不完整替换为 B2X 代理。默认普通 Writer 不扩大修改；两条导入入口使用同一内部工厂。旧 10% 实验筛选偏好不是本次实施门。
4. 在线精确字节计量优先编码一次并复用；补慢盘、大单条/对象膨胀。独立 finalize 超时抛错且不改 manifest/不终止代理；record 负责终止自己的登记代理并按同一绝对截止收尾；inspect 只读。
5. W7 固定十个有效配对，保留数值门，预演增加区间分辨力检查；W8 不能削掉 P0 必需报告。非关键 API 清理延后。D42/D43 其余门限、D33 共改次序不变。
6. 实验累计十二小时：T9.8 四小时、T9.7 八小时，含失败/重验/核验/归档，原单项上限继续有效；开发和资源等待另记。优先最小实验，工程小问题自主修复并定向验证，重大取舍及连续三轮不收敛才提决策。不得用削减必需覆盖、有效失败重跑或扩预算取得通过。

**执行协调补充（2026-10-26）**：用户再次明确“尚未交接，等待 D33 提交”。重叠生产文件继续冻结；仅推进独立工作，不将本次实施授权解释成 D33 负责人交接。

**接续授权（2026-10-26）**：D33 已提交 `9164e171` 并交接；用户批准继续完成 T9.8/T9.7。源码等待条件解除，T9.8 基线与原停止门保持；执行细化见 [接续预登记](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-3e69ce6238db)。

**执行检查点（2026-10-27，非新增授权）**：用户专门批准的 O2 memop 审计定向修复已完成，八格通过。T9.8 原始正式链完成；T9.7 接线、O2/O3、83+51 定向变异与两平台最小链完成。在线三轮预演未达门，按第 6 条停止；[额外一轮提案](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-9251da263900)及 [W1 40→65 分钟提案](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-69819afb641d)仍待用户决定，不视为已批准。旧 A/A 未固定／采集 mems=0，不能转作最终环境资格；已补守卫，正式前重新校准。完整矩阵、最终双解释器及整合后小闭环待完成，Gate/P0 未通过。

**用户接续处置（2026-10-27）**：用户 2026-10-27 决定：W1 分项上限批准为 65 分钟（3900 秒），T9.7 八小时／合计十二小时不变；在线回归暂不修复并作为非阻塞项继续其余验收。生产字节冻结于 76617010，不执行第四轮性能修复；原负结果、0.963973 门限、十对正式 W7、四对完整资源 A/A、其余正确性／资源要求与 Gate 边界均保留。 之前检查点的“待决定”描述只表示当时状态；不再等待这两项答复。

**W8 分项预算处置（2026-10-27）**：用户批准 W8 从 20 调整到 30 分钟；保留工具截止失败与全部费用，补齐原定 k=8／op-span 70k 观察，不改生产代码、原门限、次数或总八小时／十二小时。见 [预算备忘](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-5b67608b15ee)。

**执行回填（2026-10-27，非新裁决）**：T9.8 两种独立身份闭环已交付；T9.7 生产接线和本轮执行交付，正式 W7 十对有效失败保留非阻塞。W9 aarch64 A5 供给 94.44%＜98%，原五分钟分项余量不足重验，按既有停止规则保留 blocker；未延长预算或降低速率。P0③及退出未确认，见 [复审输入](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-a1968734253f)。

**影响**：T9.7/T9.8、T9.5 在线/离线范围、路线图/交接/任务索引及项目指南。预登记见 `docs/validation/t9.7/`、`docs/validation/t9.8/`；不追溯改写既有证据，不自动批准 P0 退出。

---

<a id="d45"></a>

### D45 — P0 收尾：③ 按登记低负载范围判定，W7/W9/③c 一次性处置，P0 退出

**日期**：2026-10-27。**状态**：设计者提议，用户 2026-10-27 明确批准（“同意分析和处置，收尾 P0”）。本条即 P0 退出复审结论，复审材料为现有 [T9.7 Gate 输入](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-a1968734253f)、[T9.7 报告](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-0ffd66d1ab4a)与 [T9.8 报告](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-e93d1c4566d0)，未追加实验。分析过程见 [2026-10-27 进展与复盘](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-e14683bf70cc)。

**背景**：项目初期的应用场景是低负载 profiling。T9.8 的真实负载（Qwen3-Embedding-0.6B，910C 单 die）给出：
- 真实轻量记录约 70 条/s，而 W5 已验证无损的速率是 3,013 条/s；
- C1/C0 吞吐比中位 0.995，95% 区间 [0.963, 1.030]，测不出扰动；
- 新旧 Writer 每步两条 emit 合计 24.3 → 35.9 μs，相对约 28 ms 的前向约为 0.04%。

用户可感知的成本在官方窗口的同步导出（每窗 step 约 4.96 s）和离线 prepare，不在 Writer。T9.7 的正确性、生命周期与资源项（W1–W6、W10、X86 A5）全部通过；没过的两项都是合成高负载下的性能项或资格项。

**决策**：

1. **W7（合成回归门）**：正式十对中位 0.946409 < 0.963973 的有效失败原样保留，处置为 `accepted_known_regression`。根因登记为 [D43](#d43) 第 5 条逐条精确字节计量的设计代价（用它换在途字节有界）。W7 从 Stage 1 工程门降为**跟踪基准**：以后改动在线 Writer 时，仍用同一 harness 报告比值，但不作为阻塞门。不执行第四轮在线性能修复。
2. **W9（aarch64 A5）**：供给 94.44% < 98% 的“测量无效”记录保留，处置为 `accepted_observation`。以该样本作为 aarch64 的 A5 可见性观察：实际约 94.4k/s、120 s，174,116,864 次读取，回退与撕裂读均为零，内容守恒。这满足 D43 第 4 条“P0 退出前两类平台各一次 A5 观察”的目的。理由：
   - A5 本身只能发现问题，不能证明没有问题（D43 第 4 条），少 5.6% 的压力不实质降低这次观察的价值；
   - aarch64 正是弱内存序平台，本次观察覆盖了它；
   - 环中每帧带 crc32（`flagprof/store/proxy.py:583`），撕裂读表现为显式失败而非静默错数；W1 已验证 CRC 损坏反例。

   不补跑，不降速重测。纯 Python 无 acquire/release 屏障的残余风险继续登记；任何平台日后观察到回退或内容错误，仍按 D43 第 4 条停止，并提交原生提交原语的设计评审。
3. **③c 余量**：名义窗口（每窗 37,850 条，G1/G2 各三次十窗）无损，即判 ③c 达标。以下只作报告：k=2/4/8 的丢弃（881 / 309,746 / 1,140,522 条）、70k/s 单点有损（接受约 4.6 万/s）。不承诺 2 倍余量或 μ_lossless。理由：这些只对“在线逐条记录 dispatch”有意义，而 T9.8 投影的 dispatch 需求约 17.8 万/s，超出任何 Python 在线写者的能力，P1 以第 7 条规避。
4. **P0 ③ 判定**：判为 `passed_registered_low_load_scope`，即在登记环境与登记画像内达标，附第 8 条已知限制。登记环境是推理节点本地文件系统，aarch64 用 ext4；登记画像是 aarch64/x86_64 上的 P-perf 与名义 P-dispatch-window。各分项：
   - ③a 已报告：受控 emit 中位 6.440 μs、p99 9.750 μs，另有 R 与 R_all；
   - ③b：W5 十五格全过；
   - ③c：按第 3 条；
   - A5：两平台各一次，X86 有效通过，aarch64 按第 2 条。
5. **P0 退出**：①②④–⑬ 沿用原证据，③ 按第 4 条，13 项全部满足，**P0 退出**。
   - L-字段由 `1.0-rc` 定为 `1.0`。代码中 `SCHEMA_VERSION` 已是 `"1.0"`，无需改代码；此后 L-字段的改动按 [03 §8](03-event-schema.md#8-版本与演进规则) 走 minor。
   - T9.7 §5 A5“设计者另设行为变异”免除：实现方内部 51 条新增与 83 条历史有效变异已全部杀死，对低负载场景的边际价值低。
6. **D32 确认**：用户一并确认 [D32](#d32--record-自动注入范围只注入-wrapper-直接启动的-python-目标)：record 只自动注入 wrapper 直接启动的 Python 目标，多进程记为当前限制。
7. **交给 P1 的设计约束**（来自 T9.8）：
   - dispatch 默认用 summary 聚合（按步或按窗口汇总）；逐条 each 只在有界窗口内使用；算子明细优先从官方 profiler 窗口取（[D22](#d22--采集层复用官方-profiler不做源码级融合)）。不为容纳逐条 dispatch 继续提升在线 Writer 容量。
   - 开销验收（N1）用真实模型的 C0/C1 配对口径（沿用 T9.8 方法），门限从需求或使用场景给出；合成画像只用于诊断。
   - 缺口归属：主机桥接（项目 linked=0、`no_bridge`）是 P1 op/corr 探针的交付内容；可信时钟属 P2；`seal` 不传播 run W 的采集器/硬件/导出器身份，在 P1 首个任务内修复，或限定只支持 record/worker 路径。
   - route/FlagGems 回退清单需要装有 FlagGems 的环境，登记镜像未装，作为 P1 前置准备。
8. **P0 `1.0` 的已知限制**（与退出矩阵一并发布）：
   - 在线 Store 只承诺推理节点本地文件系统（D43 第 1 条）；dtfs、网络或共享存储不承诺。
   - 在线容量只承诺登记画像下无损，不承诺 2 倍突发余量，也不承诺 70k/s 无损。
   - 相对 `9a6cc661` 参照，合成 G1×3013 的进度比中位为 0.946（W7）；在真实负载下测不出。
   - 同进程另有持 GIL 线程（G2）时，被测线程进度只报告。
   - Writer 启动约 112 ms、关闭约 20 ms（T9.8 小闭环），均为一次性开销。
   - 官方窗口同步停顿约 5 s/窗，属于采集代价（[D33](#d33--恢复attach-不改被测代码)）。
   - 纯 Python 内存序的残余风险，见第 2 条。
   - `capture_loss` 为 unknown，`clock_valid=false`（P2）。
   - record 自动注入只限直接启动的 Python 目标（D32）。
9. **P1 起的流程调整**：
   - 门限须能追溯到需求或用户场景；与需求无关的数值门首轮失败即上报决策，不进入多轮修复。
   - 任务单设日历时限，超时即上报。
   - 验证协议轻量化：一页预登记，smoke 与正式各一次，单一提交冻结，分钟级记账，独立复算只覆盖报告中的关键数字。
   - 保留三条底线：输出逐值相等、来源守恒、失败不改判。

**不变**：所有原始失败、无效样本和 0.963973 门限下的历史判定、T9.5c 原失败、D42 处置都保留，不改写历史证据。本决定是用户在完整证据上做的范围取舍，不是证据改判。

**影响**：[P0 退出矩阵](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-e0872549b0c8)（含 json 与 `blockers.json`）、[10 路线图](10-roadmap.md) P0 状态与 §9、PLAN README、codex-tasks README、[12 交接](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/12-codex-handoff.md) 状态块、T9.7/T9.8 任务单状态块、[03 §8](03-event-schema.md#8-版本与演进规则) L-字段行、04 指标名注、Report_for_human_reading（README、02、新进展页）、`docs/writer-stage1-status.md`、`personal/FlagPerf-advance.md` 与 `personal/guides/`。

<a id="d46"></a>

### D46 — P1 首批：预设组成、两级 dispatch、route 判定、选层折叠、主机桥接与分析集

**日期**：2026-10-27。**状态**：设计者提议；用户 2026-10-27 批准 P1 首批规划（内容即本条），随任务单 [T10.1](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-29067dfd8983)、[T10.2](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-51d0d35bc759)、[T10.3](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-d60f95337bf0) 一并下发。

> **后续修订**：[D47](#d47) 修订 summary 字段与 route 判定；[D48](#d48) 替换第 2 条以“scope 栈为空”识别根前向的定义，并补充接入时机、组件依赖、公共读取接口及验收方法。执行以两条修订和对应任务书为准。

**背景**：P0 已按 [D45](#d45) 退出。P1 的交付与验收见 [10 §3](10-roadmap.md#3-p1--python-侧关联链)。下列语义如果留给实现方，会出现两种以上互不兼容的做法（[codex-tasks README §5](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-6fe64a9751e0) Q10），因此由设计者先定。依据都是当前代码与已有数据：
- **拦截成本**：Python `TorchDispatchMode` 每次调用都付拦截费，T9.8 每步 5,079 次 `aten::` 调用；[D22](#d22--采集层复用官方-profiler不做源码级融合) 实测 each 的配对增量为 +34% 到 +263%。没有 C++ 扩展时，summary 只省写盘，不省拦截。
- **已登记的写入范围**：W5 无损速率 3,013 条/s；③c 名义单窗 37,850 条；在途上限 65,536 条或 16 MiB（[D45](#d45) 第 3、4 条）。
- **桥接现状**：导入器已能识别项目 marker，见 `flagprof/vendors/chrome.py:51` 与 `rules_common.same_thread`（`flagprof/vendors/rules_common.py:66`）。腾昇的 Enqueue/Dequeue 桥见 `vendors/ascend/rules.py:26-49`。导入管线也接受 `calls`（`flagprof/offline/service.py:92`）。T9.8 的 linked=0，是因为生产路径没有写 marker，也没有传 calls。
- **opsum.scope 的类型**：schema 校验要求 `scope` 为整数（`flagprof/store/schema.py:192`），只能填 span corr；按调用实例填 corr 时无法跨调用聚合。
- **final 模式的两个 run**：项目事件写在 capture 内的 collection run（`flagprof/offline/capture.py:39`），设备事件写在 import run，后者用 `analysis-lineage.json` 声明 `source_run_id`（`flagprof/offline/service.py:86-88`）。

**决策**：

1. **预设组成**（修订 [05 §3](05-probes-and-vendors.md#3-预设preset)）：

   | preset | 官方 profiler | dispatch | module | route | compile | 用途 |
   |---|---|---|---|---|---|---|
   | `perf`（默认） | final | 关；`--dispatch each-window` 时开有界 each 窗口并写桥接 marker | 开 | FlagGems on 时开 | 开（hook 可用时） | 单次诊断采集 |
   | `perf-lite` | 无 | summary | 开 | FlagGems on 时开 | 开 | 低开销、长时间运行 |
   | `coverage` | 无 | 全程 summary + 有界 each 窗口 | 开（给回退清单提供“涉及的层”，也给 each 窗口计数） | FlagGems on 时开 | 开 | 算子清单与回退清单扫描 |
   | `modules` | final（`with_stack`/`with_modules`） | 关 | 开 | 同 perf | 同 perf | 兼容 T9 档 |

   **2026-10-28 由 [D49](#d49) 第 2 条 c 修订（用户 2026-10-28 批准）**：`perf-lite` 的 dispatch 改为关，route 随之 unavailable，回退清单由 `coverage` 产出。

   `perf --probes none` 只保留官方 profiler 与 writer，等于 P0 档行为，用于纯采集与 N1 对照。`accuracy`、`monitor` 仍未实现（P4、P3）。FlagGems 开关是组件开关（[09 §3](09-cli-and-campaign.md#3-组件开关与对照矩阵)）：`--flaggems off|on`，`on` 时必须给 include 列表文件。默认 `off`；`off` 时不 import `flag_gems`。

2. **dispatch 两级**：
   - **each 窗口**：按“根前向”计数。根前向指 module 探针在本线程 scope 栈为空时压入的 module scope；Context 新增只读的根前向计数器，dispatch 探针读这个计数器，不 import module 探针。
     - 默认窗口：`coverage` 为第 0 次根前向，K=1，这样能覆盖首次调用时的 JIT 编译；`perf --dispatch each-window` 为第 1 次根前向，K=1，跳过预热。
     - 没有 module 探针时，窗口退化为前 N=20,000 次调用。
     - 窗口内每次调用写 `op`，并分配 corr。`sig` 的 in/out 经 `register_signature` 写入，不走队列。
     - 窗口内调用不计入 summary，两类计数互不重叠；分析器把两者相加得到总数。
   - **summary**：窗口外的调用按 (sid, route_decision) 聚合，每 1 s 写一次，关闭时补写一次。只写 `sid`、`route_decision`、`n`、`dur_sum`、`dur_min`、`dur_max`、`win`。
     - 不写 `opsum.scope`（见背景），不写 p50/p99（没有已定义的直方图 meta）。
     - 不改 L-字段。summary 模式下不为每次调用分配 corr。
     - **2026-10-27 由 [D47](#d47) 第 1 条修订**：聚合键改为 (`sid`, `dev`, `nested`, `route_decision`)，opsum 新增可选字段 `dev`、`nested`，L-字段升为 `1.1`；上面“只写”与“不改 L-字段”两句以 D47 为准。
   - **嵌套调用**：在 FlagGems 实现内部被看到的调用，写 `parent_corr`（[03 §4.3](03-event-schema.md#43-op--aten-算子调用)）；与 v1 对照时只取深度 0 的调用。

3. **route 判定**（只有下列结构证据，不解析文本）：
   - 本次深度 0 调用的 corr 内，FlagGems 包装器被调用 → `hit`，`impl` 填函数名。
   - aten 键不在 FlagGems 全量配置中 → `fallback/not_registered`。
   - 在全量配置中，但被用户 include/exclude 策略排除 → `excluded/policy_excluded`。
   - 在 FlagGems 后端的本芯片未用清单中（`get_vendor_unused_op`，FlagGems `f7ae8e6b` 的 `runtime/op_registrar.py:59-61`，与用户排除在此合并，探针必须分开记录）→ `excluded/device_unsupported`。
   - 包装器抛错 → `error/runtime_error`，异常照常向上传播。
   - 键已注册、包装器却没被调用 → 不写 route，计入 coverage 的 `route_unobserved`。
   - `unsupported_signature`、`numerical_guard`、`compile_failed` 本批没有生产者，不产出。
   - **2026-10-27 由 [D47](#d47) 第 2、3 条补充**：判定范围是深度 0 且为加速器调用；非命中原因按安装时写出的 `route_table` 判定，两个排除来源同时成立时取 `device_unsupported`。
   - route 只为深度 0 的调用写。route 与 dispatch 只通过 Context 新增的“op 帧槽位”交换判定，探针之间不互相 import。
   - route 探针负责启用 FlagGems：沿用 v1 `inference/components/flaggems.py` 的 `only_enable(..., registrar=...)` 包装注册器。卸载时 `lib._destroy()`。FlagGems 源码身份（`.py` 文件摘要）写入 attachment 状态与 `meta.env`。

4. **module 选层与折叠**（[06 §1.1](06-model-onboarding.md#11-自动选层规则)，判定只用结构，不用类名）：
   - 深度不超过 `max_depth=4`。
   - 跳过没有子 module 的叶子 module（根除外）。
   - 跳过 `nn.Sequential`/`nn.ModuleList` 容器本身，但进入其子项。
   - 同一容器下，类型相同、子树结构相同的兄弟 module 有 4 个或更多时，只对前 2 个和最后 1 个向下展开。中间的只在层本身挂 hook，span 带 `attrs.folded=true` 与 `attrs.fold_group`；分析时合并为一行。`--layers all` 关闭折叠。
   - span 一律用 `ph=x`（`ts`+`dur`），每次调用 1 条事件。折叠参数与 hook 数写入 coverage。

5. **主机桥接**（关闭 D45 第 7 条的 `no_bridge` 缺口）：
   - 只在 each 窗口内、且官方 profiler 会话活跃时，为每次深度 0 调用写 `torch.profiler.record_function("flagprof::op#<corr>")`。
   - final 导入时，从 collection run 的 `op` 事件生成 `calls`（`marker` → `corr`），并传入 `marker_prefix="flagprof::op#"`。
   - module span 不写 marker：嵌套 marker 会让 `same_thread` 对同一 launch 返回多个 owner，结果被判为 conflict。
   - 设备时间归到层，走 kernel.link → op.scope → span 树。
   - 不修改 `correlate/linker.py`（T4 逐字节锁），不修改任何厂商 `rules.py`。

6. **分析集**：
   - import run 要和 collection run 组成分析集，只能按两样声明的信息组合：import run 的 lineage（`source_run_id`），以及 capture 元数据中的 `collection_run`。组合时校验 run_id。
   - 不按路径或时间推断。不一致或缺失时，相关结论输出 `partial`/`unavailable`，并在 notes 中写明原因。
   - kernel.link 的 corr 按 (source_run_id, corr) 与 op 连接。

7. **seal 身份传播**（D45 第 7 条）：
   - 新增 `flagprof seal --identity-from <path>`。path 是同一次采集的 attachment `state.json`（windowed）或 final capture 目录。
   - 复用现有身份来源（`offline/final_evidence.identities` 或窗口会话已有字段），不新造身份。bundle 记录来源文件的 SHA。
   - 不带该参数时，collector/hardware/exporter 身份显式记为 `unavailable`（`reason=external_export`），inspect 中可见。
   - record/worker 路径不变。

8. **开销 N1**：只报告，不设数值门。依据是 [00 N1](00-requirements.md) 为报告型要求，[10 §3](10-roadmap.md#3-p1--python-侧关联链) 验收 ③ 也是“写入报告”。
   - 方法沿用 T9.8 的配对 block，报告中位比值与 95% 区间。
   - 两组对照：C0（无 flagprof）对 `perf-lite`；`perf --probes none`（P0 档）对 P1 档 `perf`。两组都在 FlagGems off 下做；route 探针自身的开销不单独测量，作为已知限制写入报告。
   - 区间半宽超过 5% 时，该组记为“不可判定”，不补跑。
   - `coverage` 是扫描档，只报告单次扫描的墙钟时间。

9. **P1 首批的门与底线**：
   - 输出逐值相等：同一 FlagGems 设置下，探针开/关的模型输出相等。
   - 来源守恒；失败不改判（D45 第 9 条）。
   - op→route→compile 关联：each 窗口内每条 route、每条 corr≠0 的 compile 都能在同一 run 找到 op，要求 100%，即验收 ②。
   - 选层折叠生效，coverage 字段齐全，即验收 ④。
   - 算子清单与 v1 基准一致：按 v1 的过滤与命名规则（只取加速器、深度 0；`aten.` 前缀与 `.default` 去掉），差异逐条解释，即验收 ①。v1 基准见 T10.3 §2。
   - 设备时间整体平移后，项目 link 逐条不变（T1 X8 的同一性质）。
   - 只报告：事件率与 drop、项目 linked 比例、与原生 owner 的一致性样本、时钟与格式适用性现状。

10. **不在 P1 首批**（转 P2 或以后，04 §3.8 中未在本条定稿的各点同此）：
    - 连接键带域（§3.8 第 5 点）；
    - torch_npu db 作为导入源（第 6 点，X17）；
    - graph replay 的不可归属状态（第 2 点）；
    - 原生 module 的两跳设备归属（第 1 点的原生路径，以及第 3 点“消费官方 profiler 的模块作用域”；本批只做项目路径）；
    - health 探针本体（P3）；
    - 多进程注入（D32）；
    - `rerank`/`generate` 等其余 task（runner 先只做 `embedding`）；
    - A100 对照。

11. **流程**（沿用 D45 第 9 条）：
    - 三张任务单一次下发，顺序为 T10.1 → T10.2 → T10.3；T10.2 可在 T10.1 产出 CPU fixture store 后并行。
    - 中途不设 Gate，终点做一次设计者 Gate（P1 退出复审）。
    - 各单的升级条件一旦触发即停下上报，不进入多轮修复。
    - 日历时限：T10.1 为 2026-11-03，T10.2 为 2026-11-05，T10.3 为 2026-11-07；超时即上报。

12. **探针降级与无 scope 调用的记录位置**：
    - [05 §1](05-probes-and-vendors.md#1-探针的定义与硬约束) 第 6 条、[12 §3](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/12-codex-handoff.md#3-不可违反的设计约束) 第 6 条要求安装失败“写 `health(sev=warn)`”，[04 §3.1](04-correlation.md#31-h0op--scopetls-scope-栈) 要求无 scope 线程写 `health(kind=info)`。但 `health.kind` 的枚举里没有对应值（`flagprof/store/schema.py:63`，只有 heartbeat/hang/oom/comm_timeout/device_error/process_exit/ecc/link_down），`info` 也只是 `sev` 的取值。
    - 本批不扩充枚举，按以下方式处理：探针安装失败、运行中降级时，记入 attachment `state.json` 的 `capabilities.unavailable`（带 `reason`）与 `errors`，并经 `inspect` 显示；run 照常继续。无 scope 的调用由分析器从 `op` 缺 `scope` 加 `tid` 统计，写入 coverage。
    - `health.kind` 是否新增 `probe_degraded` 等值，留到 P3 设计 health 探针与规则引擎时按 [03 §8](03-event-schema.md#8-版本与演进规则) 走 minor。上述三处文字各加当前实现注记。

**不变**：L-核心与 L-字段 `1.0` 不变（本条没有新增字段或枚举；2026-10-27 起 [D47](#d47) 为 opsum 新增两个可选字段，L-字段升为 `1.1`）；T4 门禁锁定的文件不变；P0 的已知限制（D45 第 8 条）照旧适用。

**影响**：[05 §3](05-probes-and-vendors.md#3-预设preset) 预设表与 §1 第 6 条注记、04 §3.1 注记、[04 §3.8](04-correlation.md#38-p1-设计输入两跳归属与连接键域借鉴-nsys2026-10-16) 状态行、[10 路线图](10-roadmap.md) P1 状态与 §9、PLAN README、codex-tasks README、[12 交接](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/12-codex-handoff.md) §3 第 6 条注记与 §8、`personal/FlagPerf-advance.md`。

<a id="d47"></a>

### D47 — opsum 增加 `dev`/`nested`（L-字段 1.1）；route 判定表与判定范围

**日期**：2026-10-27。**状态**：设计者提议；用户 2026-10-27 批准（方案 B）。修订 [D46](#d46) 第 2、3 条中与本条冲突的部分，随 T10.1–T10.3 的修订一并下发。

**背景**：D46 第 2 条规定 summary 只写 `sid`、`route_decision`、`n`、`dur_*`、`win`。T10.2 要回答的问题（`route.coverage`、`inventory_v1_view`、回退的次数与时间占比、`missing_ops.jsonl`）还需要下面五项信息：

| 信息 | each 中的来源 | D46 下的 summary | 由什么决定 |
|---|---|---|---|
| 是否加速器调用 | `op.dev` | 没有：sid 按 [03 §4.2](03-event-schema.md#42-sig--算子调用签名字典) 不含设备，opsum 没有 `dev` | 每次调用 |
| 是否深度 0 | `op.parent_corr`、route 槽位的 depth | 没有：嵌套调用照样计数；`route_decision` 缺省同时代表嵌套调用、`route_unobserved`、FlagGems off 三种情况 | 每次调用 |
| 具体 reason | `route.reason` | 只有 decision：`policy_excluded` 与 `device_unsupported` 合并成 `excluded`，与 D46 第 3 条“分开记录”、[07 §4](07-analyzers-and-reports.md#4-面向组件开发组的导出清单r31-的反馈至算子库编译层和模型适配工具链) 引用的 R18/R22 冲突 | aten 键与静态配置 |
| impl | `route.impl` | 没有 | aten 键（每个键一个注册函数） |
| 层与调用实例 | `op.scope`、`corr` | 没有（D46 背景，有意不写） | 每个调用实例 |

另有三处相关缺口：
- D46 第 3 条的判定范围只写了“深度 0”，没有排除非加速器调用。CPU 上对已注册键的调用会计入 `route_unobserved`，CPU 上对未注册键的调用会计为 `fallback`，回退清单出现假条目。v1 的口径是深度 0 且参数、kwargs 或输出中有非 CPU 张量（`inference/inference_engine/pytorch.py:31-41`）。
- 命中调用的 `dur` 已含其内部嵌套调用的耗时。summary 筛不出深度 0 时，主机时间占比会重复计入。
- `perf-lite` 没有 each 窗口，D46 下它的 `route.coverage` 只有 decision 一级。

**决策**：按信息由什么决定分三类处理。

1. **每次调用的属性进入 opsum 聚合键**（L-字段 `1.0` → `1.1`，[03 §8](03-event-schema.md#8-版本与演进规则) 新增可选字段走 minor）：
   - opsum 新增可选字段 `dev`，取值规则与 `op.dev` 相同。作聚合键时，对象形式按规范 JSON（键按字典序）比较。
   - **调用设备的取值**（`op.dev` 与 `opsum.dev` 共用，写定此前没有定义的情形）：依次收集张量参数、device 类型参数、输出张量所在的设备。全部相同时写设备串；不止一个时写 `{路径: 设备串}`，参数路径与 argtree 一致，输出路径为 `out`、`out.<i>`。没有任何设备信息的调用不写 `dev`。
   - dispatch 探针**不为 `dev` 设分片默认值**，`dev` 总是显式写出，避免缺省值被 `meta.defaults` 补成加速器。
   - opsum 新增可选字段 `nested`：只在为真时写出，值为 `true`。含义与 each 下 `op.parent_corr ≠ 0` 相同，即 route 槽位 depth>0 时看到的调用。
   - 聚合键为 (`sid`, `dev`, `nested`, `route_decision`)。写出周期（每 1 s，关闭时补写）不变；仍不写 `scope`、p50、p99。
   - `SCHEMA_VERSION` 与分片头 `v` 改为 `1.1`。读取方按 03 §8 忽略未知字段，`1.0` 的 store 照常可读。schema 校验：`nested` 只能为 `true`，`dev` 与 `op.dev` 同规则。
2. **由键决定的属性写成 route 判定表**（不改事件字段）：
   - route 探针在 `only_enable` 完成后，把 `route_table` 写入 attachment 状态。表对 FlagGems 全量配置 `_FULL_CONFIG` 中的每个键各有一行，以 sig 的 (`name`, `overload`) 为键，字段为：`registered`（bool）、`impl`（已注册时的注册函数名）、`policy_excluded`（bool）、`device_unsupported`（bool）。表另记 include 列表 SHA、芯片未用清单、FlagGems 源码身份与整表 SHA。
   - 表外的键判为 `fallback/not_registered`。
   - 两个排除来源同时成立时判为 `device_unsupported`：FlagGems 把两者合并成一个排除表，这样的键即使被 include 也不会注册。表中两个标志都保留。
   - dispatch/route 探针运行时就按这张表判定非命中原因，判定只有这一个来源。
   - 分析器经公共接口读表，为 summary 行补 `reason` 与 `impl`。each 窗口内的 route 事件与表逐条核对，不一致的计入 `route_table_mismatch`。
   - `runtime_error` 与 `decision=error` 一一对应，不需要查表。
3. **route 判定范围**：深度 0 且为加速器调用（`dev` 中含非 `cpu` 设备，与 v1 同口径）。**2026-10-28 由 [D49](#d49) 第 2 条 d 修订（用户 2026-10-28 批准）**：加速器改为 `dev` 中含 `cpu`、`meta` 以外的设备类型；`meta` 来自模型构造，v1 只包住 forward，实际没有观测到它。范围外的调用不写 route、不填 `opsum.route_decision`、不计 `route_unobserved`。`route_unobserved` 只计范围内、键已注册、包装器却没被调用的调用。
4. **调用实例才有的信息留在 each 窗口**：opsum 仍不写 `scope`，也不分配 corr（理由同 D46 背景）。只在 summary 中出现的行，“涉及的层”记为 unavailable（`reason=summary_only`），定位信息用 opsum 的事件身份 `{w, seq}` 加 `win`。coverage 报告只在 summary 中出现的 sid 数及其调用占比，用来衡量 each 窗口能代表多少。
5. **分析器口径**：
   - `route.coverage`、`inventory_v1_view`、回退的次数占比与时间占比，在 `op` 与 `opsum` 两种粒度上用同一筛选：`nested` 为假且 `dev` 为加速器。`dev` 缺失的调用计入 coverage 的 `dev_unknown`，不进加速器视图。
   - `perf.op` 的主机时间占比只用 `nested` 为假的调用；`nested` 调用单列，注明“耗时已含在外层调用中”。
   - store 为 `1.0` 时，opsum 部分输出 `partial` 并写明缺 `dev`/`nested`。

**不变**：L-核心不变；`op`、`route` 等既有字段的名字与语义不变（`op.dev` 只补写此前没有定义的情形，P1 之前没有 `op` 的生产者，历史数据不受影响）；D46 其余各条不变；T4 门禁锁定的文件不变。

**代价**：L-字段升一次 minor。summary 的写出条数最多增至约 4 倍（`dev` 通常只有 `cpu` 与一个加速器两种，`nested` 两种）；D46 的预期是每秒几百条，增加后仍低于 W5 的 3,013 条/s。attachment 状态多一张表，大小随 FlagGems 全量配置而定，T10.1 登记字节数。

**影响**：[03 §4.3、§4.3b、§8](03-event-schema.md#43b-opsum--算子聚合低开销模式)；D46 第 2、3 条与“不变”注记；[T10.1](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-29067dfd8983) §1、§3.3、§3.6、§3.12、§4、§5、§6 与自检；[T10.2](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-51d0d35bc759) §2、§3.5、§3.7、§5、§6 与自检；[T10.3](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-d60f95337bf0) §3.3、§4.2、§5；`docs/P0-store-notes.md` 的 opsum 字段表（T10.1 实现时回填）；10 路线图、PLAN README、codex-tasks README、12 交接状态块、`personal/FlagPerf-advance.md`。

---

<a id="d48"></a>

### D48 — P1 执行契约补齐：接入时机、无探针基线、有界分析与少量验收反例

**日期**：2026-10-27。**状态**：用户在本轮审阅后明确要求修订任务书；本条记录该授权及配套执行约定。用户确认 D47 的 summary 方案已经完成，要求保留；将“关联率 100%”的问题定位为补充少量验收反例，发现逻辑错误在实现阶段优化，针对性测试通过后不在每次生产运行重复证明。

**决策**：

1. **关联验收的位置**：在 T10.1 A6 的小 fixture 中补充“交换两个已有 op 的合法 corr”“漏发一次预期 route”“无 compile 或全部 corr=0”的反例，连同原有不存在 corr、嵌套帧恢复测试定位实现错误。T10.3 保留一次正式关联验收，空分母记为未覆盖，E2 降级独立呈现。生产路径沿用已有校验、计账和 D47 一致性处理，不增加独立重放或逐次证明。
2. **模型接入与窗口**：T10.1 提供幂等的 `Attachment.register_model(model)`；runner 在加载/设备迁移后、预热前登记。普通脚本由进程内 module 调用观察入口在首次最外层调用时惰性发现。根前向依据 module 调用深度，与 user scope 分开；每个线程/Task 的根帧固定本次序号及 each/summary 选择，首轮、递归与异常都由小模型验收。
3. **组件与探针所有权**：FlagGems 启停使用共用组件适配器；route 是可选观察者。dispatch 关闭时组件仍可启用，route 为 `unavailable/dispatch_disabled`。`--probes none` 关闭项目探针，组件配置独立生效；FlagGems off 下的 `perf --probes none` 保持 P0 对照含义。安装回滚和关闭只撤销本 attachment 拥有的资源。
4. **final 配置接线**：CLI、attach、runner 采用同源配置。windowed 沿用配置文件/环境变量到 bootstrap 的通路；final 将同一配置显式传到 `record_final/capture_target/attach`。记录实际生效配置与 include SHA，组件只启用一次。
5. **输出基线与缓存**：T10.3 增加 C0-G，使用同一组件适配器的独立 FlagGems-on runner，关闭全部探针/采集与 Writer，按前向序号对齐 R2/R3。比较器阳性对照使用受控修改的输出副本；不要求 FlagGems on/off 自然产生差异。T10.1 最小复现区分缓存冷/热，T10.3 登记专属缓存的初始策略与身份，原有共享缓存保持原状。
6. **有界分析全链路**：T10.2 将预算覆盖到读取状态、corr/sid/span 索引、聚合、证据样本、Result、HTML 与导出。大状态使用有界缓存和磁盘索引；默认 limits 与规模 fixture 在运行前登记，超限显式降级。资源观测与确定性业务结果分开。新增 `iter_native_relations`、`probe_status`、`analysis_source/open_collection`，与 `iter_events` 一并纳入本单授权的公共只读接口范围。
7. **身份与时间**：sig 按 sid 内容键定位，不制造 seq；seal 身份须通过采集实例/来源引用及 trace 摘要绑定，不能只检查身份文件自身 SHA。层独占时间按同一时钟下直接子区间并集扣除；不完整或非法树显式降级。AnalysisSet 通过公共接口读取、解析和校验声明来源。
8. **报告与测量**：HTML 测试核对具体指标、单位和单元格映射，检查文本转义与实际外部资源引用。R3 的 linked 比例以全部持久化设备事件为全程分母，分类和 unknown 并列；每条 marker 来自 each 不意味着分母只含 each。N1 固定吞吐比方向、block 统计单位与计时边界，仍只报告。
9. **实施次序与范围**：先用一个 CPU 小模型跑通 each/summary、状态、公共读取和报告，再扩展已批准覆盖。T10.1/T10.2 可按原依赖部分并行，最终仍由 T10.3 交付一次 P1 退出复审。日历、NPU 与墙钟总预算不变，C0-G 纳入原预算；不增加中途 Gate。单模型验收对应登记范围，500 模型是后续规模化目标。

**与已有决策的关系**：D47 的 opsum `dev/nested`、`route_table`、判定范围与 L-字段 `1.1` 保持原方案。D48 替换 D46 第 2 条“scope 栈为空”的根前向定义，并细化第 1、3、6、7、8、9 条的接线、接口与验收；其余约定沿用。T4 冻结文件、P0 原始结论与证据保持原状。

**影响**：[T10.1](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-29067dfd8983)、[T10.2](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-51d0d35bc759)、[T10.3](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-d60f95337bf0)；02 当前接入说明、05 预设依赖、10 阶段范围与 PLAN/任务索引/12 交接状态。此次只修订任务与设计文档，生产实现仍由三张任务单交付。

---

<a id="d49"></a>

### D49 — P1 退出复审：功能链路通过，报告口径由 P1.1 修补，非阻塞项一次处置

**日期**：2026-10-28。**状态**：设计者提议；用户 2026-10-28 批准（“我同意D49和D50”）。复审材料为 [P1 退出矩阵](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-567cd9829d3a)、[T10.3 报告](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-86ccff91a5b8)、T10.1/T10.2 报告，以及设计者对封存 R1–R3 导出文件的重读，未追加实验。分析过程见 [2026-10-28 复盘页](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-8578565fdbb8)。

**背景**：
- **站住的部分**【实测】：C1–C8 全部通过。真实设备事件中项目 linked 1,692 条，抽样如 `aten::cat → aclnnCat`；探针开/关输出逐值相等；FlagGems 命中函数与 v1 的 23 个一致，`route_table_mismatch=0`；真机闭环抓到两个会改变结论的缺陷（嵌套路由覆盖外层归属、Reader 误拒有效数据）。P1 生产代码约 1.9k 行，T4 冻结文件未改。
- **会误导读者的部分**（设计者重读封存导出时发现，C1–C8 都没有覆盖）：
  - **耗时面板含探针开销与首次编译**。R1–R3 全程开启 dispatch：R1、R2 是 `coverage`，R3 是 `perf --dispatch each-window`，窗口外仍走 summary。R1 三次前向根层合计 4.00 s，即每次约 1.33 s；同日无探针 C0 为 90.3 samples/s、batch 4，约 44 ms/次。R2 的 `aten::index` 3 次调用计 16.1 s、`aten::embedding` 3 次计 12.4 s，同一 run 有 66 次 Triton 编译共 110.9 s，每次 1.4–2.1 s，全部落在首次调用里。R3 根层统计含预热，`layers.0.self_attn` 的 65 s 是预热时的编译。
  - **回退清单（`missing_ops.jsonl`）噪声多**。R2、R3 各 99 行、28 个算子键，其中：
    - 29 行设备为 `meta`，共 12 个算子（`uniform_`、`normal_`、`empty` 等），来自模型构造；
    - 视图类、`to`/`_to_copy`、组合算子（`matmul`、`softmax.int`）占多数；
    - 同一算子按签名拆成多行，例如 `to.dtype` 12 行、`unsqueeze` 15 行。
  - **成因在设计侧**：
    - [D47](#d47) 第 3 条把“`dev` 含非 `cpu` 设备”定为加速器，`meta` 因此被计入。v1 只包住 forward，碰不到构造阶段，所以同一口径在 v1 下没有暴露；
    - T10.2 没有要求把预热、编译和探针开销与稳态耗时分开；
    - [D46](#d46) 第 1 条让 `perf-lite` 默认开 summary dispatch，而 N1-a 测得它的吞吐比为 0.043，名字与行为不符。
- **导入速度**【实测】：R3 共 522,183 条来源记录，导入 393 s，其中 prepare 313 s，峰值 RSS 42 MiB，约 1.3k 条/s。早先 105 次前向的 N1-b 共 2,401,518 条，导入在 900 s 上限处退出。profiler 产生记录的速度约为导入的 160 倍。低负载下一次 LLM 生成请求解码 100 步就会到达这个规模，P2 的设备视图都经过这条路径。

**决策**：

1. **P1 退出**：验收 ①②④ 与 D45 第 7 条的三个缺口（主机桥接、seal 身份、开销口径）在登记范围内通过，判为 `passed_registered_small_scope`。登记范围是 Qwen3-Embedding-0.6B、910C 单 die、P1 镜像 `1147704d…`。**P1 退出**，附第 4 条已知限制。
   - 面向使用者的两类结论（耗时面板、回退清单）以 P1.1（[T10.4](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-3f47daaaa459)）修补后的版本为准。P1.1 完成前，这两类产出不交给 FlagGems 开发组。
   - P1.1 不阻塞 P4、P2 开工。
2. **P1.1 范围**（T10.4；实现只用 CPU，验收含一次 ≤ 20 min 的 NPU 短跑）：
   - a. **耗时按根前向分开**。`perf.layer`、`perf.op` 增加根前向序号维度。有编译事件经 corr→op→scope 归到某次前向的，该前向标 `compile_in_forward`。头条（HTML Top-N 与 JSON 摘要）只取没有归属编译的前向；全部前向都有编译时，头条照常给出并标明。corr=0 的编译单列总量。
   - b. **探针开销显式标注**。dispatch 开启的 run，主机耗时列标“含 dispatch 探针开销”。`coverage` 报告的头条改为调用次数与回退，耗时降为次要列。
   - c. **修订 D46 第 1 条 `perf-lite` 行**：dispatch 改为关；route 因此为 `unavailable/dispatch_disabled`（[D48](#d48) 第 3 条），回退清单由 `coverage` 产出。`perf-lite` 成为“module + compile、无官方 profiler”的低开销档，层耗时的头条取自它。
   - d. **修订 D47 第 3 条的加速器定义**：`dev` 中含 `cpu`、`meta` 以外的设备类型才算加速器调用。探针（route 判定范围、`route_unobserved`）与分析器共用同一个判断函数。排除的 `meta` 调用计入 coverage 的 `excluded_meta_calls`。`inventory_v1_view` 同样适用，因为 v1 实际观测范围里没有 `meta`。
   - e. **算子类别表（`op_kinds`）**。属性由键决定，与 D47 第 2 条 `route_table` 同类，不改事件字段。对每个 (`name`, `overload`) 由 torch 注册信息给出类别：
     - 返回值是某个输入的只读别名（不含原地写，原地算子按计算归类）的为 `view`；
     - 否则有 CompositeImplicitAutograd 实现的为 `composite`；
     - 其余为 `kernel`。

     新 run 在 dispatch 探针卸载时为全部观测到的键写表，连同 torch 版本写入 attachment 状态。封存 run 用镜像内离线生成的同格式文件，经 `flagprof report --op-kinds` 传入。torch 版本与 run 的 `meta.env` 不一致时，类别记为 `unknown`。
   - f. **回退清单改为按算子键聚合**：
     - 主表只列 `kind=kernel` 与 `unknown`，按主机时间占比排序；
     - sid 行作为子行；
     - `composite` 与 `view` 各列一节，注明“覆盖情况取决于其分解后的算子”。

     完整 sid 级行保留在 `route.coverage` 导出中。
   - g. 使用说明补充导入用法：采集窗口取 1–3 步，并给出导入前的预计耗时算法（记录数 ÷ 约 1.3k 条/s）。
3. **非阻塞项一次处置**（之后不在每份文档中重复）：

   | 项 | 处置 | 理由 |
   |---|---|---|
   | N1-a 吞吐比 0.043（summary dispatch） | 接受，只报告 | profiling 慢可接受，误导性由第 2 条 a–c 解决。签名缓存等优化在 P3 常驻监控需要常开 summary 时再做 |
   | R3 非零 corr 编译分支为空 | 接受为结构性结果 | 预热已编译全部 kernel，each 窗口在预热之后；R2 已验证 60/60 |
   | 编译失败、失效、进程内复用未覆盖 | 接受 | 真实负载没有触发，假 JIT 有测试；出现真实样本时补 |
   | 桥接比例 3.088% | 转 P2 | 分母是整份采集（含预热和编译），分子只来自一次 each 前向；P2 设计时分母改为窗口内 |
   | 时钟 unavailable、SDK loss unknown | 转 P2 | 原归属不变 |
   | 51 键对 v1 的 40 键、summary≠2×each | 接受，已解释 | 整个 run 与单次前向范围不同；第 2 条 d 后自然收窄 |
   | `route_unobserved=1`；N1 只有 3+1 对 | 接受 | 观察阶段够用 |
   | 固定镜像 `docker save` 失败 | 用户打 tag 防清理 | 见第 6 条 c；原失败保留 |

4. **P1 已知限制**（与退出矩阵一并发布，只在此处与 p1-exit 列出）：
   - 登记范围外（其他模型、generate、多卡、A100）未验证；
   - 主机耗时在 dispatch 开启时含探针开销，P1.1 后显式标注；
   - 设备时间只覆盖 each 窗口，`clock_valid=false`；
   - 百万级来源记录的导入在 900 s 内完不成；
   - 编译的失败、失效、进程内复用三个分支未覆盖；
   - `route` 探针自身开销未单独测量；
   - P0 `1.0` 的已知限制（[D45](#d45) 第 8 条）照旧适用。
5. **导入速度归为 P2 入口条件**：
   - P2 首个任务先对 prepare 做一次定点分析，再按场景定门限。门限由用户给出，形式为“目标模型 N 步采集的导入在 X 分钟内完成”。
   - 在此之前按第 2 条 g 的用法规避。
   - 【推断】峰值 RSS 只有 42 MiB，说明为大规模场景做的有界内存设计在用速度换内存。推理节点内存充足，“以内存换速度”的档位很可能是主要改进手段。
6. **流程调整**（P1 复盘的反思，适用于此后全部任务单）：
   - a. **读报告检查**。凡产出面向使用者结论的任务，验收增加一项：打开 HTML/JSON 头条，拿至少两个已知事实核对 Top-3 结论，记录不超过 10 行。已知事实可以是无探针前向耗时、编译次数、v1 清单等。不一致即为发现，修正后再交付。
   - b. **预登记写端到端耗时估算**。每个 run 用已测速率估算采集与导入总耗时，即每次前向记录数 × 前向数 ÷ 导入速率，再加前向耗时。估算超过预算一半时，先缩小再跑。
   - c. **限制说明单一出处**。阶段的已知限制只写在阶段决策与退出矩阵，其他文档链接过去，不重复固定句式。
   - d. **任务单篇幅**：单张不超过约 200 行；下发前自检表每问一行。用户要求不启动子代理时，[codex-tasks README §5](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-6fe64a9751e0) 第 1、3 步由设计者内联核查，并在自检表中注明。
   - e. **用户操作**：给 P1 镜像打 tag 防清理，命令见 [p1-exit](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-776843daad9e)。
7. **后续次序**：
   - P1.1（T10.4）与 P4 首批（[D50](#d50)，T11.1/T11.2）并行。
   - P2 拆为 P2a（导入可用性 + 显存视图）与 P2b（通信、时钟、跨 rank，需多卡）；P2a 排在 P4 首批之后，或在资源允许时并行。
   - P3 的排序提为 [Q11](#q11--p3故障检测与热加载是否提前)。用户 2026-10-28 裁决：P3 不提前，当前目标是先实现 v1 的已有功能，再让 v1 退休。

**不变**：L-核心与 L-字段 `1.1` 不变（`op_kinds` 是 attachment 状态，不是事件字段）；T4 冻结文件不变；P1 的全部原始证据、未覆盖记录与历史失败保留，不改写。

**影响**：[p1-exit](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-567cd9829d3a)、D46 第 1 条与 D47 第 3 条注记、[05 §3](05-probes-and-vendors.md#3-预设preset) 预设表注记、[10 路线图](10-roadmap.md) P1/P2 状态与 §9、PLAN README、codex-tasks README、[12 交接](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/12-codex-handoff.md) 状态块、`docs/P1-usage.md`（T10.4 回填）、Report_for_human_reading（README、新复盘页）、`personal/FlagPerf-advance.md`。

---

<a id="d50"></a>

### D50 — P4 首批：Q10 裁决、固定输入、张量记录、算子级下钻与 oracle 分析器

**日期**：2026-10-28。**状态**：设计者提议；用户 2026-10-28 批准（“我同意D49和D50”），含 [Q10](#q10--p4-的张量采集与数值比对是否复用-msprobe) 的裁决。任务单 [T11.1](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-6deef0520efd)、[T11.2](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-97b0743ec8d6) 随之下发。

**背景**：
- **需求与验收**：R52 要求逐层比对英伟达与国产芯片的结果，定位浮点顺序、舍入及敏感算子；R86/R88 要求 A100 与国产芯片用同一份 schema 与探针代码；X5 要求失配只报告。[10 §5](10-roadmap.md#5-p4--精度差分) 的验收为 ①–④。
- **v1 已有块级 A100 对照**【代码事实】：
  - 参考包在 `inference/oracles/qwen3-bf16-v6-20260929/`（Git 忽略，66 MB，`oracle_id` `c6aa029e…`）：12 条固定输入分 3 批、每批 4 条，BF16、eager，边界为 pooled、embedding（归一化后）、`layers.0–27`；A100 数值设置见 `inference/vendors/nvidia/numerics.py`。
  - 指标公式见 `inference/runtime/metrics.py`（127 行）。
  - v1 不做块以下的定位，也不定义发散规则（implementation_6 §4）。
- **v2 现成可用的部分**【代码事实】：
  - module 探针给出完整路径名，如 `<root>.layers.0`；
  - sig/sid 与 `route_table`；
  - runner 已支持 `cuda`；
  - `tensor` 事件已在 schema 中（`flagprof/store/schema.py:28,43`），但没有生产者。
- **10-13 msprobe 实验**【实测，[复用实验 §5](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-50ebce818e0e)】：
  - 跨芯片首个非零差异在 `layers.0`，embedding 输出一致；API 级定位到 RMSNorm 中的 `pow`/`mean`。
  - 删除张量后仍报 pass；跨版本 `Tensor.expand.2` 一边是 `repeat_kv(key)`、另一边是 `repeat_kv(value)`，却被配成一对。
  - L0 dump 约 300 MB；910C 开 Gems 时单次采集 129 s；P800/PPU 镜像中没有该包。
- **规模**：本模型 12 条输入的全部块输出约 66 MB（与 v1 包相同），完整保存原值可以负担。stats/chunks/probe 主要为 P5 的规模化准备。
- **两侧软件栈不同**：A100 为 torch 2.8 + transformers 4.56.1，910C 为 torch 2.10 + transformers 5.5.3。算子序列可能不同，必须能检出误配。

**决策**：

1. **Q10 裁决：不复用 msprobe 作为采集或比对的数据来源**，自研 tensor 探针与 oracle 分析器。逐条对应 Q10 的问题：
   - 问题 3：第二家厂商是平头哥 PPU（[Q3](#q3--第二家厂商选哪个)），其固定镜像没有 msprobe，采用它就要维护两条采集路径。
   - 问题 1、2：msprobe 的张量身份是 API 名加调用序号，已实测到跨版本误配与删除后仍报 pass。对齐与完整性检查本来就要 v2 自己做，而这正是难点。
   - 问题 5：复用能省下的是 dump 与指标计算。v1 的指标约 127 行；v2 的算子下钻复用 P1 的 dispatch 拦截。为 msprobe 的 dump 格式写适配器并跟随版本，长期维护面大于节省。
   - 问题 4：采集扰动（129 s）不是决定因素。
   - msprobe 保留为人工外部交叉核对：T11.2 把 10-13 实验的首个差异结论与 v2 结果并列（只报告），不引入依赖，不写适配器。
   - **重新打开的条件**：图模式等 TorchDispatchMode 看不到算子的场景（[D21](#d21--范围边界暂不做与不做清单) B9），或某厂商只能经其工具取得中间张量。
2. **固定输入**：
   - runner 增加 `--inputs-from <v1 参考包>`：读取包内 `prepared/inputs.pt`（`torch.load(weights_only=True)`）、`forward-inputs.json` 与 `samples.json`，不重新分词；按包清单校验文件 SHA。
   - `--samples <id,...>` 选子集，与 `--batch-size` 一起决定批划分；缺省时沿用包内批划分。
   - 身份写入包的 `oracle_id`、`inputs.pt` SHA、样本 id 与批划分。
   - [06 §5.3](06-model-onboarding.md#53-seal-模式的输入封存) 的 `record --seal` 改称“固定输入模式”（`--inputs-from`），因为 CLI 的 `seal` 已用于封存外部导出（[D46](#d46) 第 7 条）。按 `inputs.recipe` 生成固定输入留到后续批次。
3. **数值设置**：
   - CUDA 上 runner 的 `--numerics reference` 按 v1 `vendors/nvidia/numerics.py` 的同名设置执行：TF32 关、确定性算法、`CUBLAS_WORKSPACE_CONFIG=:4096:8`、cudnn benchmark 关、BF16 降精度归约关。只复制做法，不 import v1。
   - NPU 用默认设置。
   - 实际取值写入身份。
4. **`accuracy` 预设**：
   - tensor 开；module 开且 `layers=all`（不折叠）；dispatch 关（下钻时 tensor 探针自带拦截，见第 7 条）；无官方 profiler；compile 开。
   - FlagGems 由组件适配器按 `--flaggems` 启用，on 时写入 `route_table`。
   - 与性能预设互斥（[05 §2.3](05-probes-and-vendors.md#23-tensor-探针的扰动)）：accuracy run 的报告不出耗时面板。
5. **边界**（只按结构判定，不按类名）。默认集合：
   - 输入嵌入模块（`get_input_embeddings()`）的输出；
   - 最大的同类型兄弟 `nn.ModuleList`（即 decoder 层）中每个元素的输出；输出为 tuple 时取第 0 个张量；
   - runner 的池化输出（`pooled`）与最终输出（`output`）。

   `--tensor-boundaries <json>` 可显式给出 module 路径列表，替换默认集合。Tier-1 profile YAML 留到后续批次。
6. **张量记录**：
   - **按样本记录**。批的第 0 维是样本。输出前两维等于 `input_ids` 形状时，按 `attention_mask` 只取有效 token；否则取整行。`mask` 记 `{"from": "attention_mask", "valid": n}`。
   - **`call_key = <scope_path>#<pass>#<boundary>#<sample>`**：
     - `scope_path` 用 module 探针的路径命名；
     - `pass` 为该 module 在本 run 内第几次被调用，从 0 起；
     - `boundary` 为 `out`、`in/<i>`（只用于下钻 scope 的输入）或 `op:<name.overload>[/<i>]`；
     - `sample` 取固定输入的样本 id，例如 `en-short`。
     - 池化输出与最终输出的 `scope_path` 为 `<root>`，`boundary` 为 `pooled`、`output`。
   - **统计在主机上以 FP64 计算**。先把有效区域复制到 CPU，再算 `stats`、`chunks`、`probe`，避免两侧设备的归约顺序混入比较。具体规则：
     - `chunks`：按展平元素序切成 K=64 块，余数并入最后一块；
     - `probe`：M=min(256, N) 个原值，`step = N // M`，`phase = int(sha256(call_key)[:16], 16) % step`，下标为 `phase + k·step`；
     - `probe_alg = "p4v1"`，标识上述 K、M、下标公式、FP64 与摘要算法。
   - **`digest` 用 `sha256:<hex>`**，对象是有效区域原 dtype 的小端连续字节。[03 §4.9](03-event-schema.md#49-tensor--张量引用与统计oracledevice-差分的载体) 原写 `xxh3_64`，但镜像没有 xxhash，且不安装新包（[12 §4](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/12-codex-handoff.md#4-代码规范)）。`digest` 此前没有生产者，不影响历史数据。语义仍按附录 A #21：只用于判等，字节不等不单独构成数值结论。
   - **blob**：
     - `--tensor-blob all|none|<call_key 前缀列表>`，默认 `none`。
     - 内容为有效区域原 dtype 字节，由探针在目标进程内顺序写入 `<run>/blobs/`。`blob` 字段为 `{path, offset, nbytes, hash, fmt}`，`fmt` 写作 `raw-le:<dtype>:<shape>`。
     - 总量上限默认 1 GiB。超限后停止写 blob，后续事件不带 `blob`；在 attachment 状态记被跳过的数量与首个 call_key，`inspect` 可见。
     - `inspect --verify` 校验 blob 摘要。
7. **算子级下钻**：
   - `--tensor-ops-in <scope_path>` 记录该 module 在 scope 栈上期间执行的每个深度 0 加速器 aten 调用的张量输出（`role=out`）。深度 0 与加速器的判定与 route 判定范围同源（D47 第 3 条，经 [D49](#d49) 第 2 条 d 修订）。只记该 module 的第 0 次 pass。
   - 下钻 run 用 batch 1（`--samples` 选一条），没有 padding，不需要掩码。
   - 算子的 `boundary` 用 `op:<name.overload>`，不用 `op:<sid>`（修订 [06 §5.2](06-model-onboarding.md#52-call_key跨-run-对齐张量的确定性键)）。原因：sid 含签名细节，跨 torch 版本是否稳定没有验证过。sid 仍写在事件上，供与 `perf.op` 连接。`seq` 为该键在其最内层 scope 内第几次出现。
   - **`src`（tensor 新增可选字段，L-字段 `1.1` → `1.2`）**：按参数顺序列出每个张量输入的来源。取值为：
     - 本 scope pass 内产生它的算子输出的 call_key；
     - `param:<module 路径>.<名>`（参数与 buffer）；
     - `in/<i>`（scope 的第 i 个张量输入，以 `boundary=in/<i>` 各记录一次）；
     - `unknown`。

     跟踪靠张量对象的弱引用，不得因 id 复用产生假来源。原地算子的输出把来源更新为该算子。
   - 下钻对模型输出逐值无影响，由验收的透明性检查证明。
8. **分析器**（纯标准库，经公共 StoreView 读两个 run：`--ref` 与 `--cmp`）：
   - **`oracle.identity_diff`**：
     - 必须相同：模型文件内容摘要、固定输入包身份与 `inputs.pt` SHA、样本 id 与批划分、dtype、attention 实现、池化语义、边界集合、`probe_alg`；
     - 可声明的差异：设备、软件栈（torch、torch_npu/CUDA、transformers、FlagGems 身份与开关）、数值设置。
     - `--declare <json>` 列出预期不同的字段。必须相同的项不同，或存在未声明的差异时，其他 oracle 面板输出 `unavailable`，原因为 `identity_mismatch` 或 `undeclared_difference`。差异表总是完整输出。
   - **`oracle.layer`**：
     - 按 call_key 配对。等级取两侧共同具备的最高等级：两侧都有 blob 为 `full`；都有 probe 且 `probe_alg` 相同为 `sampled`；否则为 `aggregate`。
     - 指标沿用 v1 公式：MSE、MAE、max_abs、relative_mean 与 relative_max（分母下限 1e−12）、cosine。非有限值按 NaN、+Inf、−Inf 分别计数，有限配对的指标注明 `finite_pairs_only`。另给 `digest_equal`。
     - 每个边界按样本汇总：各指标分别给最差样本，不合成单一分数；另给样本 cosine 的均值与最小值。
     - shape 或 dtype 不同记 `misaligned_shape`，不计算指标。
   - **`oracle.first_divergence`**（不设阈值）。沿 ref 侧的采集顺序：
     - `first_inequal` = 第一个有样本 `digest` 不等的边界。等级不低于 `sampled` 且观测到数值差异时，写“首个数值不等边界”；只有字节不等时，写“首个字节不等边界，数值差异未确认”。
     - `largest_jumps` = 相对 L2 误差（取共同最高等级）对上一边界之比的前 5 名，只排序，不判“显著”。
   - **`oracle.op_sensitivity`**（只用于下钻 run）。每对算子给出：
     - `error_out`；
     - `error_in` = 各来源误差的最大值，`param` 计 0，`unknown` 记 null；
     - 放大倍数 = `error_out / error_in`（`error_in > 0` 时）。
     - **`introduced`**：全部来源 `digest` 相等，且输出在 `full` 等级下数值不等。含义是在逐字节相同的输入上，两侧输出不同，所以差异由该算子自身的计算路径产生。这一判断不需要 replay。来源已有差异的算子只报放大倍数，作为线索（[07 §3.3](07-analyzers-and-reports.md#33-精度r52r86r88)“放大不等于引入”）。
     - 每行带 sid、FlagGems on 时按 `route_table` 给出的预期路由。
   - **对齐清点**：
     - 列出 `only_ref`、`only_cmp`、`misaligned_shape`、`misaligned_producer`、无 scope 计数；
     - `misaligned_producer` 指已配对的算子，其来源没有互相配对；
     - 不做任何近似匹配。
   - **报告**：`flagprof report oracle --ref <run> --cmp <run> [--declare <json>]`，复用 P1 的报告与导出机制。
9. **验收要点**（T11.2）：
   - **模型与对照组**：Qwen3-Embedding-0.6B；A100 与 910C；对照为 A100 vs 910C-off、A100 vs 910C-on、910C-off vs 910C-on，对应 v1 的三组。
   - **每侧两类 run**：块级 run（12 条输入，`--tensor-blob all`）与下钻 run（`first_inequal` 所在块，1 条样本，`--tensor-blob all`）。
   - **阳性对照与反例**：
     - 同一 run 自比全等；
     - 对 blob 副本改一个元素，`first_inequal` 移到该边界；
     - 删除一条 tensor 事件，它出现在 `only_ref`；
     - 交换两个算子的张量，检出 `misaligned_producer`；
     - 隐去 blob 后结论按等级改写，`first_inequal` 不变；
     - 两侧探针开/关的模型输出逐值相等。
   - **v1 交叉核对**（只报告）：A100 上 v2 采集的块输出与 v1 参考包逐字节比较。
   - **结果前预期**（不是门）：
     - embed 两侧相等；
     - `first_inequal` 为 `layers.0`（与 10-13 实验一致）；
     - 下钻中首个 `introduced` 算子落在 `input_layernorm` 的 `pow`/`mean` 一段【推断】。
   - **路线图 ④**：只报告。910C 上用同一条样本跑一次 P1 `coverage`，按 sid 连接 `perf.op` 与算子误差表，报告连接行数与未连接行。
10. **不在本批**：
    - `oracle.replay`；
    - `inputs.recipe` 生成与 profile YAML；
    - generate task、TP 多卡、P800/PPU、图模式；
    - 容差与判定层（[00 §6](00-requirements.md#6-需求池参考文档补充) X8）。

    P4 退出要求补齐 replay（用于来源已有差异时的隔离）与跨 run 的 sid 对齐，由 P4 第二批承接。
11. **流程**：
    - 两张单一次下发。T11.2 的分析器部分可在 T11.1 产出 CPU fixture store 后并行。
    - 中途不设 Gate，终点为设计者 P4 首批复审。
    - 日历时限：T11.1 为 2026-11-06，T11.2 为 2026-11-10。
    - 真机预算：910C ≤ 1 h，A100 ≤ 1 h，墙钟 ≤ 6 h。
    - 升级规则按 D45 第 9 条；流程按 D49 第 6 条。

**不变**：L-核心不变（附录 A #21 的四级证据与“digest 只判等”沿用）；P1 探针与分析器的语义不变；T4 冻结文件不变；v1 代码与参考包只读。

**代价**：
- L-字段升一次 minor（tensor 增加 `src`）。
- `digest` 算法由 03 原文的 `xxh3_64` 改为 sha256，在每张量几十 KB 到几 MB 的量级上计算成本可接受【推断】。
- 新增 `accuracy` 预设、tensor 探针与四个分析器，大约是 P1 生产代码的一半规模【推断】。

**影响**：[03 §4.9、§8](03-event-schema.md#49-tensor--张量引用与统计oracledevice-差分的载体)、[05 §2/§3](05-probes-and-vendors.md#2-探针目录)、[06 §5.2–§5.3](06-model-onboarding.md#5-tier-1profile-yaml-与-call_key)、[07 §3.3](07-analyzers-and-reports.md#33-精度r52r86r88)（本条为实现口径，正文加注记）；Q10 状态；10 路线图 P4 状态与 §9；PLAN README、codex-tasks README、12 交接状态块；`personal/FlagPerf-advance.md`。

---

<a id="d51"></a>

### D51 — P4 首批复审：登记范围内通过；P4.1 修订 oracle 误差口径与页面；P2a 从导入定点分析开工

**日期**：2026-10-28。**状态**：**已批准（用户 2026-10-29）**，T11.3、T12.1 同日下发；T12.1 已交付真实场景成本与热点，导入门限由用户给出，目标负载确认为 v1 OneRec-8B 生成 32 个新 token。复审材料为 [T10.4](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-c6b5dc8115ca)、[T11.1](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-739103c01a44)、[T11.2](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-549afbe0c21d) 报告，[P4 首批矩阵](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-2214b2c18032)，六份正式 oracle 报告的 HTML／result.json／JSONL 导出，以及设计者用 flagprof 自带纯 Python 解码器对 A1、N1、AD、ND、NDg 真实 blob 的只读重算。分析见[复审页](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-ea4d5679df2b)。

**背景**：
- **站住的部分**【实测】：块级三组各 372/372 配对，下钻各 129/129，来源未知 0；三组首差异均为 `layers.0`；A100 vs 910C-off 首个 introduced 为 `mean.dim`，开 FlagGems 的两组为 `pow.Tensor_Scalar`；透明性三组字节全等；A100 采集与 v1 参考包 360/360 逐字节相等；NP 82/82 行按 sid 连接、路由一致。P1.1 的 R2/R3 主表各 5 键，L1/L0 吞吐比 1.0032。
- **会误导读者的部分**（六份报告的 G8 读报告检查都没有覆盖）：
  - **放大倍数被掩码哨兵污染**。A-N、A-Ng 下钻的放大 Top-10 首行为 `softmax.int`，1.0×10³⁸。其上游 `add`（加 causal mask）输出中 522,240／1,048,576 个元素为 BF16 最小值，两侧逐位相同，使相对 L2 的分母约为 2.4×10⁴¹，`error_out(add)`=4.19×10⁻⁴²；去掉这些元素后为 1.44×10⁻⁴，softmax 的放大倍数约 2.9。
  - **v1 相对误差两列读不出信息**。块级 A-N 的 28 层 `relative_mean` 为 1.6×10⁵–3.2×10⁸，`relative_max` 为 1.5×10⁹–4×10¹²；成因是逐元素分母 `max(|x|, 1e−12)`（`flagprof/tensor_data.py:65`）遇到抵消为 0 的元素。
  - **`max_abs` 需要 ULP 才能读**。`layers.2`–`26` 的 `max_abs`=32，取值元素为 6,176 对 6,208，即 1 ULP；`layers.27` 的 128 为 −1,088 对 −960，即 24 ULP，是全模型唯一一处超出舍入量级的差异。
  - **页面不可读**。oracle HTML 每行约 30 个字段竖排、JSON 原样显示，单页约 380 KB。
- **一条可直接交出的发现**【实测＋代码事实】：两家原生 `pow(x, 2)` 逐字节相等；910C 开 FlagGems 后 87.9% 的元素偏离 1–14 个 FP32 ULP，910C off/on 对照中 `layers.0` 的三处 RMSNorm 均判为 introduced。工作区 FlagGems 的 `pow_tensor_scalar` 对任意标量指数调用通用 `tl_extra_shim.pow`（`src/flag_gems/ops/pow.py:22,44-45`）。
- **核对后不需要处理**：两组跨芯片下钻各 8 行 `call_config_mismatch` 只因 `contiguous`／`stride` 不同，8 行输入在两侧本来就不同，没有遮住任何 introduced 结论。
- **成因在设计侧**：D50 第 8 条“指标沿用 v1 公式”只考虑了 v1 对照，没有检查下钻带来的新数据形态（掩码哨兵、精确 0）；D49 第 6 条 a 的读报告检查只核对 Top-3 结论，不问量级是否物理上可能。这与 D49 的 `meta` 口径是同一类问题：v1 口径在 v1 的观测范围内成立，扩大范围后才暴露。

**决策**：

1. **P4 首批复审通过**：路线图 P4 验收 ①–③ 与块内 `introduced` 定位在登记范围内通过，判为 `passed_registered_small_scope`。登记范围是 Qwen3-Embedding-0.6B、固定参考包 `c6aa029e…`、A100 v1 venv、910C 单 die 与 P1 镜像 `1147704d…`。P4 退出仍按 D50 第 10 条需要第二批。面向使用者的 oracle 页面以 P4.1 修订后的版本为准；`pow` 发现可以先由用户按复审页 §2.4 转交 FlagGems 组。
2. **P4.1 范围**（[T11.3](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-3c84559c539d)；只改分析器与报告，CPU 重出六份报告，不用设备）：
   - a. **成对哨兵**：同一位置两侧值相同、绝对值等于该 dtype 最大有限值的元素记为 `paired_sentinel`，与非有限值同样单独计数，不进入任何误差与范数；不相等且涉及有限极值的有限配对计入新增 `finite_extreme_pair_mismatches` 并照常计算有限值误差，真实非有限值计数保留原含义（本轮修订）。规则只看 dtype 的表示极值，不设阈值。
   - b. **ULP 统计**：full 等级的浮点配对按原 dtype 的位表示计算逐元素 ULP 距离，输出不同元素数与占比、ULP 分布（1、2、3–4、5–16、17–256、>256）与最大值；`+0` 与 `−0` 距离为 0。分桶只用于展示，不是判定门。
   - c. **头条指标**：HTML 的层表与算子表展示 `relative_l2`、cosine、`max_abs`、不同元素占比与 ULP 分布；`relative_mean`、`relative_max` 继续按 v1 公式计算，只保留在 result.json 与 JSONL。
   - d. **布局属性**：`ext.call_config` 中张量节点的 `contiguous`、`stride` 不参与调用配置比较，两侧不同时以 `layout_differs` 单独展示，归入设备侧差异，不需要另行声明。其余配置比较不变。
   - e. **页面**：每个面板一张横向行表，列见 T11.3；首屏为身份结论、首差异、introduced 表及其 ULP 读法。完整字段留在 JSONL。
   - f. **实现结构**：`oracle.analyze` 按面板拆分函数，语义不变，为第二批扩展 op_sensitivity 做准备。
3. **P2a 开工**：[T12.1](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-6ce6c9c166a0) 在 S/M 两份封存采集（97,275／522,183 条来源记录）上测量真实场景导入成本与 prepare 热点；L（2,401,518 条）按本轮代表性条件执行，交付阶段与函数级热点、候选改进及各自的实测或推算收益；不改生产导入实现。独立校验在生产导入中的必要性与耗时一并报告，是否保留另行决定。导入门限沿用 D49 第 5 条的形式，N 与 X 由用户在 T12.1 交付后给出；目标负载为 v1 的 OneRec-8B 默认性能负载（生成 32 个新 token，用户 2026-10-29 确认）。
4. **P4 第二批的位置**：排在 T12.1 之后。候选范围为 replay（只对输入已不同的算子）、`layers.27` 下钻（解释最终 output 误差的主要来源）与跨 run sid 对齐，第二批规划时另行决定。P4.1 的 ULP 描述差异量级与分布，introduced 定位同输入下发生差异的调用；运算顺序、舍入或实现成因需要实现证据或定点实验，不能由 ULP 单独判定（本轮修订）。
5. **流程调整**（D49 第 6 条的补充，适用于此后全部任务单）：
   - a. 读报告检查增加一问：每个面板的最大值与最小值在物理上是否可能，例如 10³⁸ 倍放大、10¹² 的相对误差、超出 ULP 解释范围的 `max_abs`。记录仍不超过 10 行。
   - b. 把 v1 口径用到更大的观测范围时，任务单 §4 预登记列出新范围内 v1 没见过的数据形态（`meta` 设备、掩码哨兵、精确 0、非有限值）及其在公式下的结果。
   - c. 设计者每轮准备两张互不依赖的任务单，供实现方并行执行。

**不变**：L-核心与 L-字段 `1.2` 不变（ULP、哨兵与布局都是分析器输出，不是事件字段）；tensor 事件、digest、call_key 与 `introduced` 规则不变；v1 指标公式照常计算；T4 冻结文件不变；P1/P4 的原始证据、失败与六份原报告保留，不改写。

**影响**：[T11.3](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-3c84559c539d)、[T12.1](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-6ce6c9c166a0)、[07 §3.3](07-analyzers-and-reports.md#33-精度r52r86r88) 注记、[10 路线图](10-roadmap.md) P4／P2 状态、[P4 首批矩阵](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-2214b2c18032)、PLAN README、codex-tasks README、Report_for_human_reading（README、复审页）、`docs/P1-usage.md` 的 oracle 读法、`personal/FlagPerf-advance.md`。批准后由设计者同步状态块，实现回填由 codex 完成。

**批准记录（2026-10-29）**：用户批准本条全部五项并下发 T11.3、T12.1；同意门限在 T12.1 交付后再定，目标负载为 OneRec-8B 生成 32 个新 token；同时裁决 [Q12](#q12--p5-之前是否按-v1-能力清单排序) 为建立 v1 能力清单。设计者同日同步任务单状态、[10 路线图](10-roadmap.md) P2／P4 状态与 v1 能力清单、codex-tasks README、Report_for_human_reading。`docs/P1-usage.md` 的 oracle 读法与 `personal/FlagPerf-advance.md` 在 T11.3 实现落地后同步（只有代码与功能变化时才改）。


**本轮修订批准与生效口径（2026-10-29）**：用户认可 codex 复审并要求修订后执行，原批准记录保留。以下优先于本条原有不一致说明：

- ULP 是描述量；不单独解释运算顺序、舍入或实现错误。最大绝对误差的 ULP、样本与位置同源；层级 ULP 桶和有效分母累加。
- 有限极值失配独立计数；digest 相等快捷路径保留，只有可能含哨兵或统计不足才读取；cosine 在排除哨兵的有效元素上计算。
- T12.1 交付真实场景成本和热点，不把 S（探针与 FlagGems 关闭）和 M（开启）的单条差异归因于规模。S/M 必做，L 仅在已有 OneRec 真实证据证明代表性时执行，其他情况下不影响本单完成。
- M 仅测 prepare 页缓存 2→256 MiB 的单参数变体；复用既有校验并比较原有语义汇总，不新增生产全量检查。OneRec 按一次 prefill＋31 次 decode 推算全部来源记录。
- 本轮单主会话、零设备；性能测量与 CI／报告重出串行使用 CPU。工程完成不代替设计者复审、P4 退出或 T12.2 门限裁决。


**本轮工程进展**：T11.3 在 `3410daac` 完成六报告、字段映射、四项变异与双解释器完整 CI，见 [T11.3 报告](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-4ea9cd3ce263)。设计者复审及完整 P4 退出保持各自边界。T12.1 已在同提交上完成 S/M 测量、profile 与页缓存单参数对照，见 [T12.1 报告](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-a103fc7f312b)。256 MiB 页缓存未观察到提速，后续优先研究重复 marker 映射与 BIGINT 比较回调；L 条件未满足而不执行。OneRec 数量／耗时为明确假设下的敏感性区间，门限仍由用户给出。生产导入未改。

**T12.2 用户追加授权与交付（2026-10-29）**：用户直接批准并要求实施 prepare 提速计划，采用 M 约 200 s / 外层 300 s 的软目标、4 CPU / 16 GiB、零设备、总墙钟 ≤4 h，常规 smoke 迭代连续执行。本单完成映射复用与精确整数索引；M prepare 中位数 320.59→204.19 s（−36.31%），公共导入外层 407.92→323.75 s（−20.63%）。三对 M、S、Reader 全遍历/重开和 Python 3.9/3.11 各 496/79/21 项通过。两个软目标未完全达到；更新 prepare-only profile 后未发现明确 ≥5% 的局部完整收益方案，按收益收敛收尾。原始 CI 日志目录失败和复测保留。OneRec 32 token 的真实门限仍待匹配导出，P2/P4 退出各按原条件。见 [T12.2](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-c7d5393110c1)。

---

<a id="d52"></a>
### D52 — P2a 设备/显存与 P4 第二批连续工程交付

**日期**：2026-10-30。**状态**：用户已批准完整计划并要求实施。

1. 下发 [T12.4](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-d8bb934896dc)、[T12.5](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-adf34abaf4ad)、[T11.4](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-2c6767077801)、[T11.5](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-05864a1ccb76)。基线 ff5e2547，Qwen3-Embedding-0.6B、既有参考包、910C 固定镜像 1147704d 与 A100 venv。先最小完整链路，随后冻结正式矩阵，单主会话连续执行。
2. 官方显存记录优先，显式 profile_memory 默认关闭；使用现有 counter/memop 与公共 StoreView。allocated/reserved/设备占用/搬运分列，峰值为窗口内观测值，归属须有明确证据；不开展旁路遥测或跨时钟校准。
3. replay 支持 mean.dim、softmax.int、rsqrt、pow.Tensor_Scalar；三组既有 layers.0 对照各最多两目标，只选输入已不同且配置/来源/布局可重建者。参考和比较输入各在两侧执行，同侧复现后方算有效。跨 run 性能连接遵守冻结签名；不近似合并布局或配置。
4. layers.27 固定 zh-short、batch 1、A100/910C off/on；现象未复现保留，不扩成干预实验。OneRec、P2b、主线之外的规模化和导入专项精修不在本批。
5. 新预算：910C 单 die/A100 单卡各累计 3600 秒，实验验收总墙钟 21600 秒（首个验收程序启动计时，编写时间单列），含 smoke/失败/重试；4 CPU/16 GiB，设备串行，计时不与 CI/报告争用 CPU。固定环境不装包。本地 capture/Store/work/scratch 使用会话 ext4，新目录；A100 登记实际本地文件系统。
6. 程序计账/监控。常规工程问题自行解决；冻结契约、签名/指标/归因口径、资源/模型/算子范围或实验类型变化时仅暂停受影响工作提交决策。新事实不改写历史失败。源码/精简证据本地提交，不 push。
7. 本批工程验收不代替 P4 退出复审，P2 全退出仍含 P2b；OneRec 真实门限沿既有安排。

2026-10-30 资源补充：用户明确允许 A100 官方采集与封存原件使用独立 overlay 目录，校验传回本地 ext4 后导入、报告、重开；导入和查询的 ext4 准入不变。设备身份随当次证据登记，原预算不变。当次仅对 NVIDIA 官方 final 采集开放过文件系统选项。该入口已移除，现行版本直接使用所选输出目录。

2026-10-30 路径续接记录：原 `/home` ext4 剩余约 67 MiB 时，FlagGems 导入出现 ENOSPC，封存与失败现场保留。另核实 `/var/tmp` 为 `/dev/sda3` 上的 ext4（准入时约 3.2 GiB 可用），后续运行与 CI 使用独立临时目录，预算账本保留首验收起点、续接位置和所有失败计账。这些是既定 ext4 约束内的路径修复，没有增加设备／时间预算。已完成中间目录另有逐文件 SHA256 验证的 dtfs 归档副本；本批尚未删除原目录，归档释放不再是推进前置条件。

## 待定问题（需用户拍板）

### Q1 — 包名

**问题**：主包暂定 `flagprof`，CLI 同名。是否沿用？候选：`flagprof` / `flagperf_prof` / 其他与 FlagPerf 命名体系一致的名字。
**影响范围**：全部代码与文档的 import 路径、CLI 名称。**越早定越好**（P0 之前）。
**倾向**：`flagprof` —— 短、与 FlagPerf 家族一致、不与现有包冲突。
**状态**：同意使用flagprof

### Q2 — TensorFlow / ONNX Runtime 的范围

**问题**：R22/R34 要求覆盖 PyTorch / TF / ORT。v2 首版只实现 PyTorch 探针（schema 用 `framework` 字段保持中立）。TF/ORT 是本轮做、下一轮做，还是暂不承诺？
**影响**：[00 §3](00-requirements.md)、[10 §10](10-roadmap.md) 的范围排除。
**倾向**：本轮不做。R92–R97 的 500 个搜广推模型绝大多数是 PyTorch；过早抽象多框架会让 dispatch 探针的设计被迫泛化而失去精度。schema 已预留 `fw` 字段，后续接入不需改地基。
**状态**：本轮不做，预留地基即可

### Q3 — 第二家厂商选哪个

**问题**：P6 要接入第二家国产芯片以检验"厂商无关"的抽象。候选：平头哥、寒武纪、壁仞、燧原、昆仑芯。
**决定依据**：硬件可获得性、profiler 能力（是否有 kernel trace 与关联 id）、与 FlagGems 的适配成熟度。
**影响**：[10 P6](10-roadmap.md)。可在 P4 前后再定，不阻塞当前工作。
**状态**：平头哥

### Q4 — 训练场景是否纳入

**问题**：当前全部设计面向推理。AGENTS.md 的最终任务未排除训练（长稳运行、故障恢复在训练场景更常见）。schema 已预留 `tensor.role=grad`，但未设计反向/优化器/梯度通信的事件。
**倾向**：v2 第一轮不做，但**不要在设计中引入阻碍训练接入的假设**（如假定"一次 forward = 一个 run"）。
**影响**：[10 §10](10-roadmap.md)。
**状态**：同意，第一轮不做，但是保留之后引入训练的可能。

### Q5 — tensor blob 的保留策略

**问题**：默认不落 blob（[03 §4.9](03-event-schema.md)）。但 `oracle.replay`（算子级重放定位浮点顺序/舍入差异，R52 原文要求）需要 blob。策略是"先 stats 定位首个发散层 → 再对该层开 blob 重跑"，还是"对所有边界的输入输出各保留 1 个样本的 blob"？
**权衡**：后者一次跑完即可重放，但 500 模型的存储量可观（需估算）；前者省空间但要跑两次。
**倾向**：默认前者；Tier-1 profile 可声明少量"总是保留 blob"的关键边界。
**影响**：[03 §7](03-event-schema.md)、[07 §3.3](07-analyzers-and-reports.md)、P4 验收。
**状态**：选择前者，我接受第二轮重跑。

### Q6 — vLLM 等引擎的 attach 时机与版本策略

**问题**：引擎适配器（打 prefill/decode span）绑定具体 vLLM 版本，版本升级即失效。策略是：① 只支持声明的若干版本，失配则降级为无 engine span；② 不做引擎适配，只靠 module 树；③ 推动引擎侧提供稳定 hook。
**倾向**：① —— 已写入 [06 §6](06-model-onboarding.md)（失配自动跳过，不中断 run）。但需确认优先级：引擎适配在哪个阶段做？当前未排入 P0–P6。
**影响**：[06 §6](06-model-onboarding.md)、[10](10-roadmap.md)。
**状态**：延后决策，暂不考虑。P0–P6 无依赖，服务化观测成为实际需求时再定

---

### Q7 — Spike-C 实测回填与冻结边界

**来源**：2026-10-10 [Spike-C 报告](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-e1bd695b52c5)、[03 实测回填](03-event-schema.md#9-spike-c-实测回填2026-10-10已裁决多数已并入正文)、[04 实测回填](04-correlation.md#8-spike-c-实测回填2026-10-10已裁决规范部分已并入正文)。

**实测建议**：已测 CANN 9.0 / torch_npu 2.10 / FlagTree cendAs eager 配置支持 `per_call`；queue=1 需显式 Enqueue/Dequeue 桥。修订 A 级的判据为完整 op→launch→kernel 链路；补原生 ID 的 trace/rank 命名空间、时钟来源、compile 逻辑名与多 ELF entry、多特化候选及关联证据引用。

**设计者裁决（2026-10-10）**：实测数据本身已独立复核通过 —— 全部头条数字可由原始文件重算复现，`parse_trace.py` 中不存在"最近时间戳/容差窗口/最近候选"一类逻辑（`Intervals.inside` 返回**全部**包含区间，候选数 ≠1 即判 `ambiguous`），剥离证据的负对照在 28 个 fixture 上均得到 `linked == 0`。因此**观测结论采纳**，建议部分逐条裁决如下：

| 建议 | 裁决 | 去向 |
|---|---|---|
| A 级判据应为完整 op→launch→kernel 链路 | **采纳并加强**：不只是改判据，而是改为二维 segments | [D12](#d12--关联降级是二维的主机归因--设备链接) |
| queue=1 需显式 Enqueue/Dequeue 桥 | **采纳**，并据此取消强制改环境 | [D13](#d13--工具不改变被测系统的运行配置) |
| 补原生 ID 的 trace/rank 命名空间 | **采纳** | [03 §5.1](03-event-schema.md) |
| 补时钟来源 | **采纳并加强**：单位换算 ≠ 时钟域转换，增加 `clock_valid` | [03 §5.2](03-event-schema.md) |
| 补多特化候选与关联证据引用 | **采纳** | [03 §4.8](03-event-schema.md) 的 `candidates`/`reason`/`evidence` |
| compile 逻辑名与多 ELF entry | **暂缓**：`compile` 类在本轮无实测，按 [D11](#d11--schema-分三层冻结不是一次性整体冻结) 属 L-字段，P0 期间按实测补 | [10 P0](10-roadmap.md) |
| 按已验范围冻结、8 卡留作后续扩展 | **采纳**，但冻结范围按 D11 分层，不是整体冻结 | [D11](#d11--schema-分三层冻结不是一次性整体冻结) |

**口径修正（须随数字一同传播，不得只报好数）**：

1. **100% 关联是"已标记范围内"的口径。** 全量 89,312 个 kernel 中落在标记范围内的是 46,145 个（51.7%）；`acceptance.json` 的 `compute_kernels` 须补上范围限定词。
   > **更正（2026-10-11 第二轮，[D15](#d15--t1t3-之后的契约回填r1r8) R5）**：本条的「落在标记范围内」是设计者的误读。[T3](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-3e9f24f98cfd) 复算表明：46,145 是 63 条 **marked 记录**的计算 kernel 数，43,167 是 57 条 **plain 记录**（不开标记的对照 run）的计算 kernel 数，51.7% 是这两类记录之间的条数比，不是任何单个 run 的范围覆盖率，也不是时间比。「范围内 100% 不等于整体 100%」的教训仍然成立，单 run 上的正确量是 `import_completeness` 与 `profiled_window`（[04 §2](04-correlation.md#2-关联状态)）。原文保留，不改写。
2. **M3 的形状回查有 90 处不一致**（`exact 913 / flattened_numel 734 / mismatch 90 / unavailable 151`，即唯一真实模型上 4.8% 不符）。REPORT §183/§219 已如实披露，但 [04 §8](04-correlation.md)、[05 §6](05-probes-and-vendors.md)、本条原文与 `personal/FlagPerf-advance.md` 四处回填都只写了"100%"。形状回查是**唯一不依赖关联机制本身**的独立验证，它的不一致必须跟着 100% 一起出现。
3. **"18 次正式启动全部完成"应写明共 24 次尝试**（18 成功 + 5 incomplete + 1 incomplete_decode；HCCL r0 试了 5 次）。失败次数是 P0 稳定性预算的输入。

**状态**：**已裁决**。观测结论采纳；规范变更以 D11–D14 为准，不以报告建议原文为准。三处口径修正列为 codex 的跟进项。Q1–Q6 的既有用户决定保留。

### Q8 — 导入期解析与索引是否复用 Perfetto trace_processor

**来源**：[D22](#d22--采集层复用官方-profiler不做源码级融合) 的复用原则。[自研与复用边界审查](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-268394df660f) §4 把 Perfetto 列为候选，但没有验证。

**问题**：原生关系视图与证据索引，需要对模型级 trace（数万到数十万条记录）做解析、嵌套与 flow 查询。两个选项：
- 沿用标准库路径，即冻结的 `chrome.adapt` 加 `Intervals`；
- 把 trace_processor 作为导入期的解析与索引引擎。

**约束**：
- 规范化继续走冻结的 `chrome.adapt`（由 [T4](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-3f0433ab6328) 门禁锁定）。
- 若采纳，trace_processor 只用于导入期构建派生索引与关系：
  - 以固定版本的独立可执行文件提供；
  - 不进被测镜像，也不进 store 的读取路径。
- store 的读取始终是纯标准库。

**裁决规则（预登记）**：
- [T8](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-24a77204cd82) Stage B 的硬条件全部通过，才采纳。
- 任一硬条件不通过，就保留标准库路径，并把不通过项登记为"此处需自研"的证据。
- 不允许两套后端并存。

**影响**：若采纳，需修订 [12 §4](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/12-codex-handoff.md#4-代码规范) 的依赖约束。

**状态**：**已关闭（2026-10-15）：采纳 REJECT（当前接入方式），只保留标准库这一套后端。**

依据是 T8 Stage B 的限时 pilot（[pilot.json](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-812eb23b3beb)）：
- 固定 Perfetto v58.2 的现行接入方式下，在 P800 与 PPU 的真实 M0 样本上，只找回 50/128 与 59/148 个来源 loc。未保留的元素包括 metadata 与 flow。
- 硬条件 B2（逐来源身份）不通过，B1（记录守恒）未能证明；B5（部署）通过。
- B3（关系等价）与 B4（反例）**未运行**，不得写成通过。

裁决边界：
- 这项裁决只否定"当前接入方式"，没有证明 trace_processor 的所有用法都不可行，也没有做性能优劣比较。
- 将来若重新提出，须给出能逐 loc 保留身份的接入方式，并按 T8 §5 的硬条件全量重验。

另：本问题"约束"中"规范化继续走冻结的 `chrome.adapt`"一句，按 [D25](#d25--冻结语义与输出不冻结厂商分类表) 改读为"规范化继续走 `chrome.adapt`，其输出受输出锁保护"。

### Q9 — P0 吞吐门槛在原生优先路径下如何推导

**来源**：[D22](#d22--采集层复用官方-profiler不做源码级融合) 第 5 条；[GLM 审查](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-c0a14c121a60) 冲突 F。

**问题**：
- P0 验收 ③ 要求单 writer ≥ 50 万事件/秒入队。依据是"自回归生成每个 token 触发数千次 aten 调用，逐次写 `op`"的负载画像（[02 §9](02-architecture.md#9-已知的架构风险)、[D6](#d6--新增-opsum-聚合事件类型)）。
- D22 之后，perf 场景的高频设备记录与主机记录留在官方 profiler 的原件里，经离线导入进入 store，不经过在线 writer。在线 writer 承载的是 module / route / compile / health / counter 等语义事件，以及按需开启的 `dispatch(each)`。
- 待定的是：门槛保持不变、按场景拆分，还是改为按在线事件来源的实测画像推导？

**现状**：
- 历史基线：门槛**不变**，P0 ③ 仍未通过。见 [throughput.json](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-a85475325554)：1 线程入队 18.0 万/秒，持续落盘 3.3 万/秒。
- 不得因数据路径变化宣布 ③ 通过。

**输入**：T8 Stage D 产出的"在线事件来源清单"（[P0-store-notes §8.4/§9.5](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-9b1f35e3598c)）。

**状态**：**已关闭（2026-10-19）**：由 [D31](#d31--p0-吞吐验收改为三项并报退役单一-accepted-速率) 承接。以下为历史状态：方法已定（2026-10-15），2026-10-18实测已归档；原门槛未修改，P0③未通过（2026-10-18 设计者审核：由 D31 提议承接，用户裁决后关闭）。门槛按三组预算分别推导，不再用一个入队速率代表 store 能力：

| 预算 | 回答什么 | 怎么得到 |
|---|---|---|
| 在线生产 | 被测进程里的在线生产者（module / route / compile / health / counter，以及按需的 `dispatch(each)`）每秒产生多少事件、多大、突发峰值多少，允许丢多少 | 在线事件率 = Σ(各来源调用频率 × 每次产生的事件数)。负载画像先在 T9 任务单中预登记，按默认 perf 与按需 dispatch(each)/精度两类场景分别给出 |
| 持续排空 | 在同一负载下，入队、持续落盘、积压、丢弃与显式 flush 是否跟得上 | T9 实现 attach 与在线生产者骨架后，按预登记负载实测 |
| 离线消费 | 导入与读取能否承受模型级 trace | 按 trace 字节数与来源元素数，测导入耗时、峰值 RSS、派生体积与查询延迟；另计窗口导出与校验停顿（[D26](#d26--采集成本的验收口径)） |

约束：
- 在 T9 按此方法给出实测之前，现行门槛与未通过结论继续有效，不得因数据路径变化宣布 ③ 通过。
- T8 已有离线消费的初步数据：最大 P800 样本原件 53.1 MiB，worker 峰值 RSS 约 2.7 GB。该 RSS 含查询、等价检查与第二次导入，不是导入器单独的峰值（[stage-d-costs](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-c6a6040131ae)）。T9 须把导入、首次打开、重复查询、分页与完整核验拆开测量。

**2026-10-18 实测回填（不构成降门槛裁决）**：固定镜像三次默认perf合成画像各40130业务记录全部落盘；dispatch(each)目标20万/s存在供给欠账和大量丢弃。单writer真实draining条件下accepted约20.46–21.28万/s、持续排空约2.32–2.38万/s，未达50万/s。离线固定三样本分别记录导入/RSS、首次与重复读取、分页、完整verify；P800兼容样本导入峰值约1000MiB。此预算未实现自动探针，不能用合成画像替代实际模型事件产生率，也不能用原件单文件预算替代新capture工作+sealed双份目录复制成本。[预算](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-f07fc39a4dfa)、[独立复算](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-16fd7476c3e0)、[解释与限制](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-61e29505d51c)。

> **更正（2026-10-18，T9.0–T9.3 设计者审核，上段原文不改）**：上段 budget.json 的"持续排空约2.32–2.38万/s"是**生产者停止后的独占尾部排空**（尾部 flush 约 2.4 s 排 65.5k 条），不是与生产者并发时的速率。并发时排空在 GIL 竞争下塌缩：dispatch 画像生产期 10 s 内只落盘 1,918–1,928 条（约 192/s）；设计者重跑无竞争 3.25–3.28 万/s，纯 Python 忙线程（switchinterval = 5 ms）下 0.36–0.45 万/s。accepted 速率这一口径本身也随循环长度漂移，不反映持续能力（见 D31 背景）。详见 [D31](#d31--p0-吞吐验收改为三项并报退役单一-accepted-速率) 背景（审核 §1.3，【复核】；a3b2_contention 重跑为【已核实】）。

### Q10 — P4 的张量采集与数值比对是否复用 msprobe

**来源**：[profiler 复用实验](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-5c3f718c65c0) §5.2、§5.3、§7；[自研与复用边界审查](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-268394df660f) §2、§4；[跨厂商复核](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-47afb6f332f8) §2。汇总见 [复用边界登记表](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-0d2ad63869ea) U9。

**问题**：P4 的 tensor 探针与 `oracle.*` 分析器（[07](07-analyzers-and-reports.md)），是自研张量捕获与误差计算，还是把 MindStudio Probe（msprobe）的 dump/compare 结果作为全部或部分来源，由 v2 补上完整性与可比性？

**已知事实**（截至 2026-10-15，均来自固定版本的一次性实验，不是集成验收）：
- 能力：mindstudio-probe 26.1.0.post1 在腾昇与 A100 上，能从 30 个模块锚点缩小到 API 级。三组对照中第一个非零差异都在第 0 个 decoder block（MaxAbsErr=0.001953125）。A100 的 API 细查定位到 RMSNorm 中的 `pow`（MaxAbsErr=9.31e-10）。
- 缺陷，都需要 v2 另做检查才能发现：删除一个张量后该行仍报 pass，误差为 unsupported；跨版本调用序号误配（`Tensor.expand.2` 一边是 `repeat_kv(key)`，另一边是 `repeat_kv(value)`）仍报 pass；GPU 侧多出的 28 个 `cache_position` 字段没有对应项，230 行却全部 pass；正则白名单导致 dump 为空，进程以 0 退出。
- 成本：单次 L0 dump 约 300 MB；腾昇在 Gems 开启时单次采集墙钟约 129 s。
- 覆盖：P800 与 PPU 的固定镜像中没有该包（blocked）；对其他国产芯片的支持未验证。
- 对齐方式：精度 dump 与性能 trace 是两次独立的 run，靠模型、输入、层路径与实现配置对齐，不共享事件 ID。

**无论如何裁决都不变的部分**：`call_key` 对齐、有效区域掩码、`oracle.identity_diff`、证据等级、完整性与未匹配清点由 v2 负责（[07](07-analyzers-and-reports.md)），不委托外部工具。工具报 pass 不等于证据完整。

**状态**：**已关闭（2026-10-28）：按 [D50](#d50) 第 1 条裁决，不复用 msprobe 作为采集或比对的数据来源，保留为人工外部交叉核对（用户 2026-10-28 批准）。** 以下为裁决前的约束原文：
- 不接入 msprobe，也不为它预留适配结构或依赖；
- P1、P2 的设计不得假设任一结论；
- tensor 事件的 schema 与附录 A 不因本问题改变。

**裁决时需要回答的问题**（只是提示，不是判据；正式硬条件在 P4 任务单中预登记，规则同 [Q8](#q8--导入期解析与索引是否复用-perfetto-trace_processor)）：
1. msprobe 的逐张量身份能否无歧义地映射到 `call_key`？映射不上的项能否被 v2 独立检出？
2. 缺失、未匹配、误配能否被 v2 机械地检出，而不是依赖工具自身的 Result？
3. 在 P4 时主线两家的固定镜像上能否使用？其版本能否写进解析身份？
4. 采集是否改变被测配置（[D13](#d13--工具不改变被测系统的运行配置)）？许可是否允许按预期方式集成？
5. 与自研方案相比，省下的是哪一部分（采集、存储、指标计算），以及换来哪些长期维护面？

**影响**：若采纳，需修订 [05 §2](05-probes-and-vendors.md#2-探针目录) 的 tensor 探针、[07](07-analyzers-and-reports.md) 的 oracle 输入、[12 §4](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/12-codex-handoff.md#4-代码规范) 的依赖约束，以及 [10 P4](10-roadmap.md#5-p4--精度差分) 的交付项。

### Q11 — P3（故障检测与热加载）是否提前

**来源**：[D49](#d49) 第 7 条；2026-10-26 起的复盘页多次提及。

**问题**：AGENTS.md 的五个顶层功能中，“故障检测与任务恢复”“模型热加载与长稳运行”两项属于 P3。按 [D20](#d20--分阶段推进主线先行) 与 [10 §0](10-roadmap.md#0-阶段总览)，P3 排在 P5、P6 之后，是最后一个阶段。要裁决的是：是否把 P3 的一个最小子集（例如 hang/OOM 检出与 lifecycle span）提前到 P4 首批之后、P5 之前。

**需要的输入**：任务拆分表（`personal/任务拆分-港科广（标蓝部分）(1).xlsx`）与外部节点对这两项功能的时间要求。[D21](#d21--范围边界暂不做与不做清单) B4 规定阶段不锚定外部日期，但外部节点可以作为排期参考。

**设计者倾向**：先看外部节点。如果有节点要求演示故障检测或热加载，就把 P3 拆出最小子集提前，代价是 P5 规模化后移；如果没有，维持现序。

**状态**：**已裁决（用户 2026-10-28）：P3 不提前**，维持 [10 §0](10-roadmap.md#0-阶段总览) 的次序。用户原话：“P3不要提前，当前目标应该是先实现v1的已有功能然后让v1退休。”据此，主线之后的排期以 v1 能力对齐与 v1 退役（[10 §7](10-roadmap.md#7-p6--第二家厂商与-v1-退役) 的退役条件）为目标；上面的“设计者倾向”保留为原文。

### Q12 — P5 之前是否按 v1 能力清单排序

**来源**：[D51](#d51) 复审；Q11 的裁决（先实现 v1 已有功能，再让 v1 退休）。

**问题**：路线图把 v1 能力对照表放在 P6（[10 §7](10-roadmap.md#7-p6--第二家厂商与-v1-退役) ③），排在 P5 规模化（≥ 50 个模型的 campaign）之后。复审页 §5 按 v1 `support.json` 整理出的差距中，generate（OneRec-8B）、推荐模型（DLRM、DeepFM）、FlagTree 编译器对照、preview 策略、A100 性能基线五项没有归属阶段。要裁决的是：是否现在就以该表为 v1 能力清单的底稿，并按它安排 P2 之后、P5 之前的工作。

**设计者倾向**：建立。清单决定 v1 退役还差什么，P5 的规模化不缩短这条路径；D5 的退役条件（P6 ③ 全部打勾，且两家厂商各稳定跑完一个 campaign）不变。

**状态**：**已裁决（用户 2026-10-29）：建立。** 现在就以复审页 §5 的差距表为 v1 能力清单，按它安排 P5 之前的工作。清单与排序写在 [10 路线图 §0.1](10-roadmap.md#01-v1-能力清单p5-之前的排序依据)；D5 的退役条件与 P6 ③ 不变，P6 ③ 的对照表以该清单为底稿。

---

## 附录 A：L-核心冻结清单（P0 开工即冻结）

> 本清单是 [D11](#d11--schema-分三层冻结不是一次性整体冻结) 中 **L-核心** 层的全部内容，由 2026-10-11 的 P0 契约评审产出，同日第二轮按 [D15](#d15--t1t3-之后的契约回填r1r8) 修订（23 → 24 条）。
> 2026-10-14 按 [D23](#d23--原生关系作为一等证据与项目绑定分立)、[D24](#d24--导入契约身份分层来源账本完成标记证据索引) 扩充为 28 条（A.5 #25–#28）：
> - 新增条目约束的是导入、来源记账与派生文件，不改任何事件字段的名称、语义或单位，所以 `schema_version` 不变（[03 §8](03-event-schema.md#8-版本与演进规则)）。
> - T7 时期写出的 store 没有这些派生文件。读取方按 legacy 处理，相关视图报 `unavailable`，不报错。
> 清单内的任何改动都是 **major**，必须先改 PLAN 正文、在本文件新增条目，然后才能动代码（[12 §7–8](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/12-codex-handoff.md)）。
> 清单**外**的一切（字段增删、枚举扩充、`ext` 键、厂商规则）按 D11 走 minor 或不计版本，codex 可在 P0 期间按实测自行推进。

### A.1 身份与时钟

| # | 冻结内容 | 正文 |
|---|---|---|
| 1 | **writer = 一个写入进程实例**：被测进程、counter 进程、导入器各自独立。`writer_id` run 内唯一、**永不复用、与 `rank` 无关**，经 `writers/` 文件锁取号；同一进程不得被 attach 两次，重启后 attach 是新 writer | [03 §3](03-event-schema.md#3-corr关联-id) |
| 2 | `seq` 在产生侧分配，且**取号与入队（或丢弃计数）在同一临界区**，由此单个 writer 的文件顺序 = `seq` 顺序，分片内跳变即确定丢弃。控制记录（`sig`、`meta` 的 `shard_header`/`defaults`/`clock`/`drop_report`）不带 `seq` | [03 §2](03-event-schema.md#2-事件信封) |
| 3 | 进程唯一键 = `{boot_id, pid_ns, pid, proc_start_ticks}`。裸 `pid` 不足以标识进程（容器重名、厂商合成 pid） | [03 §4.1](03-event-schema.md#41-meta--身份环境配置) |
| 4 | `meta.clock` **周期标定**（默认 60 s），换算按最近两点分段插值，残差入 `clock_transform` | [03 §4.1](03-event-schema.md)、[04 §4](04-correlation.md#4-时钟) |
| 5 | 信封 `ts` 为 `int\|null`，`clk` 标所属时钟域，**只有同一 `clk` 的 `ts` 可比较**。离线导入事件只在有来源的时钟换算成立时写 `ts`；不成立时 `ts=null`，事件照常写出、留在一切分母中，但不参与任何跨来源时间比较（含「用时间排除候选」） | [03 §2](03-event-schema.md#2-事件信封)、[03 §5.2](03-event-schema.md#52-时钟来源) |
| 6 | 厂商原生 id 的**命名空间**规则；`trace_uid` 由导入器分配并登记在 `traces/<trace_uid>.json` | [03 §5.1](03-event-schema.md#51-厂商原生-id-的命名空间)、[03 §6.2](03-event-schema.md#62-manifest-与-writer-片段谁写哪个文件) |
| 7 | `identity.env` **全量采集 + 模式脱敏**（保留键名与值哈希），不用白名单 | [03 §4.1](03-event-schema.md) |

### A.2 关联与降级

| # | 冻结内容 | 正文 |
|---|---|---|
| 8 | 第一原则：**时间邻近永不作为选择依据**；时间排除须带保守容差、须计数、`clock_valid=false` 时禁用 | [04 §1](04-correlation.md#1-第一原则) |
| 9 | `link` 的完整结构（`status` / `corr` / `candidates` / `segments` / `via` / `reason` / `evidence`）、四值枚举与**候选并集判定**：每条规则都求值，同 corr 合并、不同 corr 保留为 `ambiguous`，「一个候选 + 一条归属未知的 launch」也是 `ambiguous`；时间排除在合并之前；结果与规则顺序、输入顺序无关 | [03 §4.8](03-event-schema.md#48-kernel--memop--设备执行)、[04 §2](04-correlation.md#2-关联状态)、[04 §3.6](04-correlation.md#36-linker-算法候选并集与判定) |
| 10 | 降级级别是 `{host_attr, device_link}` 的**函数**，且**逐事件判定**（`ok` 要求归属唯一）：设备事件只有 A / B+ / C，B 属于主机侧 launch 记录；run 只报 `level_distribution`，不贴单一标签；`not_applicable` 无级别。H4 是独立能力位 `kname_aggregate`，不参与级别 | [04 §6](04-correlation.md#6-降级与可信度两段链路四个级别) |
| 11 | **C 级不得按主机 span 窗口切分设备时间**；无归属证据时层成本标「不可获得」 | [04 §6](04-correlation.md) |
| 12 | 关联指标按集合定义（R / E / X / A / L，`compute`/`comm`/`memcpy`/`unknown` 分开）：`linked_count_ratio`、`linked_time_ratio`、`import_completeness`、`dur_missing` 同时报告，空分母为 null；原始清单 R 由导入器独立产出。采集范围报 `profiled_window`。跨 run 的统计量必须带 `campaign_` 前缀，不得冒充单 run 指标 | [04 §2](04-correlation.md#2-关联状态)、[07 §2](07-analyzers-and-reports.md#2-coverage每个结论自带的可信度) |
| 13 | `not_applicable` 只能来自**厂商 registry 的可枚举白名单**并随 manifest 落盘；linker 不得自行推断。「无法归因」的情形（如图回放）不是「不该归因」，标 `unlinked` 并给 `reason` | [03 §4.8](03-event-schema.md#48-kernel--memop--设备执行)、[04 §5](04-correlation.md#5-已知的关联盲区) |
| 14 | `op.parent_corr` 表达嵌套（顶层为 0）；`kernel` 用单数 `link` **引用** corr 而非共享 | [03 §4.3](03-event-schema.md)、[04 §3.2](04-correlation.md) |
| 15 | `comm.group = hash(成员列表 ‖ 通信域创建序号)`；跨 rank 只用 `(group, group_seq, op)` | [03 §4.6](03-event-schema.md#46-comm--集合通信)、[04 §3.5](04-correlation.md) |

### A.3 store 完整性

| # | 冻结内容 | 正文 |
|---|---|---|
| 16 | **可解码不变式**：每条存活的、引用 `sid`/`osid` 的事件，在同一分片中出现之前，其 `sig` 必已写出。`sig` 不经队列、不阻塞；签名字典有预算，超出时截断或丢弃引用事件并计数，不允许「事件已写出、签名不可读」 | [03 §4.2](03-event-schema.md#42-sig--算子调用签名字典) |
| 17 | `drop_report` 是**累计值**并带 `next_seq`，在分片封口、run 结束时写出，运行中按周期写出；writer 未正常关闭时，丢弃量报**下界**并标 `tail_unknown`，不得报告零丢失 | [03 §4.1](03-event-schema.md#41-meta--身份环境配置)、[03 §6.3](03-event-schema.md#63-写入丢弃与崩溃) |
| 18 | **封口协议**四步（登记新分片 → 停写旧分片 → 标 sealed 并写定 `records` 但仍为明文 → 压缩完成后才改 `path` 并删除明文）。尾读方**按记录数判断读完**（不按时间戳），压缩后按记录数跳过已读部分，按事件身份去重 | [03 §6.4](03-event-schema.md#64-封口与尾读交接)、[08 §3](08-online-and-fault.md#3-在线尾读协议) |
| 19 | **每个文件只有一个写者**：`manifest.json` 归 run 创建者与 finalizer，`writers/w-<id>.json` 归该 writer，`traces/<uid>.json` 归导入器；读取方以 `writers/`、`traces/` 为准。manifest 中采集侧事实的键名为 **`collection`**（与分析器结论的 `coverage` 区分） | [03 §6.2](03-event-schema.md#62-manifest-与-writer-片段谁写哪个文件) |
| 24 | **身份不随存储变化**：产生侧事件 `(run_id, writer_id, seq)`、`sig` 以 `sid`、`drop_report` 以 `(writer_id, 分片 index)`、厂商原始记录 `(trace_uid, loc)`；`evidence` 与报告回指只用这些身份，不用路径加偏移。compact 不删除、不重编号；精简是显式步骤并记入 `manifest.retention`，之后分析器按保留范围降级 | [03 §6.5](03-event-schema.md#65-事件身份)、[03 §7](03-event-schema.md#7-保留与压缩策略) |

### A.4 精度与在线的数据条件

| # | 冻结内容 | 正文 |
|---|---|---|
| 20 | `sid` = `{name, overload, role, tree}` 规范 JSON 的 SHA-256 前 64 位，写为 16 位小写十六进制字符串（[D17](#d17--sid-写为十六进制字符串)）；`tree` 是**规范参数树**（参数路径 + 节点类型，容器递归，`None` 也是节点，参数形式以 dispatcher 层为准）。**签名中没有任何设备信息**，设备记在 `op.dev`；`stride` 仅在非连续时记录 | [03 §4.2](03-event-schema.md#42-sig--算子调用签名字典) |
| 21 | `tensor` 的四级数值证据：`stats`（全局）+ `chunks`（分块）+ `probe`（确定性抽样原值）+ `digest`（仅判等）。`chunks` 切分规则必须与设备无关，`probe_alg` 随数据落盘。比较结果按两侧共同具备的证据等级（`full`/`sampled`/`aggregate`）输出，低等级上无差异不证明张量一致 | [03 §4.9](03-event-schema.md#49-tensor--张量引用与统计oracledevice-差分的载体)、[07 §3.3](07-analyzers-and-reports.md#33-精度r52r86r88) |
| 22 | scope 缺失时**不得产出 `call_key`**，记 `align:"unscoped"` 并计入「不可对齐」 | [03 §4.9](03-event-schema.md)、[07 §2](07-analyzers-and-reports.md) |
| 23 | `heartbeat_period_ns` 必须写入 `meta.run_start`；卡死判定取被测方的实际值，不取规则默认值 | [03 §4.1](03-event-schema.md)、[08 §2](08-online-and-fault.md#2-检测规则) |

### A.5 导入、原生关系与派生证据（2026-10-14 扩充）

| # | 冻结内容 | 正文 |
|---|---|---|
| 25 | **原生关系与项目归属分立。**<br>① `kernel.link` 只表达项目 corr 归属，#9–#14 不变。<br>② 原生关系（设备记录 → launch → 原生调用 → 作用域）是导入时生成的派生证据。节点只以 `(trace_uid, loc)` 引用，不分配、不改写、不冒充 corr。<br>③ 原生侧同样取候选并集，结果与规则顺序、输入顺序无关。<br>④ 时间只用于同一来源线程内已被证明的严格嵌套；嵌套不成链（部分重叠、等界）即为歧义。<br>⑤ 作用域注释只作作用域，不作归属。<br>⑥ 原生指标不得使用 #12 的指标名，与项目指标分开报告 | [04 §3.7](04-correlation.md#37-原生归属原生调用关系)、[D23](#d23--原生关系作为一等证据与项目绑定分立) |
| 26 | **每条来源记录恰有一个处置。**<br>① 处置取值为 `imported` / `source_only` / `unrepresentable` / `unknown`，后两者带原因；各处置条数之和等于来源记录总数。<br>② 记录单位由导入器声明；枚举独立于规范化与 linker。<br>③ 设备执行记录不得处置为 `source_only`。<br>④ 处置不缩小 #12 的 R；能缩小 A 的只有 #13 的白名单。<br>⑤ 单条记录无法表达时，不放弃整份 trace，也不静默丢弃 | [04 §2](04-correlation.md#2-关联状态)、[D24](#d24--导入契约身份分层来源账本完成标记证据索引) |
| 27 | **身份分三层。**<br>① 硬件：须来自 trace 字段或采集时实测；无来源即 `unknown`，不得由导入器名或规则族名推断。<br>② 采集器：官方 profiler、版本、实际配置。<br>③ 解析：官方导出器版本，以及本项目导入器与规则版本。<br>另外，`capture_id` 由采集会话分配，标识一次采集窗口；`trace_uid` 标识一份不可变原始文件。一个 capture 可对应多个 `trace_uid`，二者不得互相代替 | [03 §5.1](03-event-schema.md#51-厂商原生-id-的命名空间)、[03 §6.2](03-event-schema.md#62-manifest-与-writer-片段谁写哪个文件)、[D24](#d24--导入契约身份分层来源账本完成标记证据索引) |
| 28 | **导入完成可判定，派生物不改写事件。**<br>① 完成标记由导入器在其事件全部持久化之后写出，记录写出数与丢弃数；无标记即 `partial`，有丢弃即不是 `complete`。<br>② 派生物（原生关系、来源账本、证据索引）只新增文件，不改写 `events/` 与 `vendor_raw/`。<br>③ 派生物记录输入 SHA 与解析器、规则版本；同一输入可逐字节重建。<br>④ 索引只是加速结构，不是身份（#24） | [03 §6.2](03-event-schema.md#62-manifest-与-writer-片段谁写哪个文件)、[03 §7](03-event-schema.md#7-保留与压缩策略)、[D23](#d23--原生关系作为一等证据与项目绑定分立)、[D24](#d24--导入契约身份分层来源账本完成标记证据索引) |

### A.6 明确**不在** L-核心（P0 期间可自由演进）

- T8 新增的表示形式属 L-字段（[D24](#d24--导入契约身份分层来源账本完成标记证据索引) 第 5 条），由 T8 Gate 1 定稿为 `1.0-rc`，随 P0 退出转为 `1.0`。包括：旁路派生文件的目录、文件名与格式，descriptor 新字段名，处置原因枚举，证据索引格式，完成标记格式。
- 原生关系规则的实现方式与检查顺序：与 linker 相同，不冻结，但结果必须与顺序无关（#25）。
- `compile` 的多 ELF entry、逻辑名、`triton.entry_symbols` / `binary_sha256` —— 本轮零实测，P0 按实测补（L-字段）。
- warmup / autotune 的 `phase` 标注字段 —— 同上。
- `route.reason`、`health.kind`、`link.reason` 的**枚举值扩充** —— minor，读取方把未知值归 `other`。
- `counter.values` 的指标名集合 —— 由 registry 声明，schema 不枚举。
- `findings.jsonl` 的格式 —— 分析产物而非事件流，P3 另行冻结。
- 规范参数树节点的具体字段细节、`writer_id` 的位宽划分、签名字典预算与 `drop_report` 周期的默认值 —— L-字段，P0 按实测定。
- linker 规则的实现方式与检查顺序 —— 不冻结，但结果必须与顺序无关（#9）。
- 全部 `ext` 键与厂商规则 id —— L-厂商，不计版本。
- **厂商分类表**（来源记录类型 → 类别；"是否设备执行记录"的判定）—— L-厂商，放在 `vendors/<v>/`，带版本号并写进解析身份。新版本须附新旧差异预期；历史样本的输出受输出锁保护（[D25](#d25--冻结语义与输出不冻结厂商分类表)）。本条是对 D11 既有分层的澄清，不新增 L-核心条目。

---

## 变更记录

| 日期 | 变更 |
|---|---|
| 2026-10-09 | 建立本文件；登记 D1–D10、Q1–Q6。D2 为对当日早期草案的修订（attach 由后置改为第一优先） |
| 2026-10-10 | Spike-C 实测回填 03/04/05；登记 Q7，明确待确认而非冻结；147 次单进程与 18 次 TP2 完成；NSS 修复与跨 rank ID 重用有实测证据，8 卡暂缓。 |
| 2026-10-10 | 设计者审核 Spike-C：修订 D1 理由（原"nsys 表结构稳定"为事实错误）；新增 D11 分层冻结、D12 二维降级、D13 不改被测配置、D14 扰动分流；Q7 结论化并列出三处口径修正。正文改动见 03 §2/§4.2/§4.8/§5、04 §2/§6、05 §3/§4.1、07 §2、11 §2。 |
| 2026-10-11 | P0 契约评审完成，产出**附录 A（L-核心冻结清单，23 条）**。评审修掉 19 处冻结前缺陷，其中 3 处是 10-10 修订自身引入的矛盾：`sig` 不可丢弃与"绝不阻塞被测进程"冲突（改为分片头部重写）、降级级别因 `host_attr=任意` 而不是函数（H4 拆为能力位）、`sid` 去设备只去了顶层而漏了 `args` 内的 `device`。正文改动见 03 §2/§3/§4.1/§4.2/§4.3/§4.6/§4.8/§4.9/§5.1/§6/§8、04 §1/§2/§3.2/§4/§6、07 §2、08 §2/§3。 |
| 2026-10-11（第二轮） | 审核 codex 的 T1–T3 交付与 [review](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-1bb29bac8d48)，新增 **D15**，附录 A 修订为 24 条，D12/D14 加修订说明，Q7 第 1 条加更正注记。**本轮修正的设计者自身错误**：① 把 51.7%（campaign 中 marked/plain 两类记录的 kernel 条数比）误读为单 run 的范围覆盖率，并据此定义了不可算的 `marked_scope_ratio`；② D14、05 §3、07 §2.1 越过 17 组对照能支持的范围，把设备时长写成天然无扰动；③ 第一轮给出的「分片头部重写 sig」机制做不到（写头部时不知道之后的新签名，崩溃时补写不会发生）；④ 图回放 kernel 标 `not_applicable`，违反白名单规则并虚高关联率；⑤ 04 §7 的「优先级」措辞与 04 §8 的冲突保留建议矛盾；⑥ `cann.connection_id` 曾写作 run 内唯一。正文改动见 03 §2/§3/§4.2/§4.3/§4.8/§6/§7/§8、04 §1/§2/§3.3–§3.6/§5/§6/§7、05 §2.2/§2.3/§3、07 §1/§2/§2.1/§3.2/§3.3/§4/§5、08 §2/§3/§6、10、12。任务单 T4–T7。 |
| 2026-10-11（第三轮） | 编写 T5–T7 时核对已验证镜像与 dispatcher 行为，新增 **D16**（封口分片压缩编码按分片条目的 `codec` 解码，默认 gzip：镜像无 `zstandard`）与 **D17**（`sid` 写为十六进制字符串，避免 JS 按数字解析丢精度）；附录 A #20 措辞随之修订。另澄清 03 两处会让实现者卡住的空白：控制记录带哪些信封字段（`sig` 不带 `ts`/`seq` 等，`meta` 控制记录带 `ts`）；writer 的 `lost` 状态由 finalizer 记在 `manifest.writers`，不写回片段（原文让 finalizer 改写他人的片段，违反单写者）。03 §6.2 的 `traces/<trace_uid>.json` 增加 `inventory`，作为原始清单 R 的落盘位置（04 §2 原文只说「导入器独立产出」，没有说放在哪里）。编写 T7 Stage B 时新增 **D18**（关联在导入时完成，`link` 随设备事件一次写出；厂商主机侧记录留在 `vendor_raw/`，不转成 store 事件）。改动见 03 §2/§3/§4.2/§4.8/§6.1–§6.4/§7、04 §2/§7、08 §3、12 §4/§5。 |
| 2026-10-13 | 新增两份项目参考文档（`<私有开发工作区>/docs/` 下的实施方案与运行时功能拆分表），设计者完成对照。按用户裁决新增 **D19**（需求文档是参考，不绑定设计）、**D20**（主线先行：S1→P0→P1→P2→P4，之后 P5→P6→P3；阶段编号不变）、**D21**（范围边界 B1–B9 的唯一出处，新增 B1「不承担运行时监控诊断模块本体」、B2「不做精度修正/自动调优/自动修复」、B4「roadmap 不锚定外部日期」）。新文档中 V4 未覆盖的要点登记为 00 §6 需求池。正文改动见 00 §0/§1/§2/§4/§6、07 §3.3/§4、08 头部/§1/§4、09 §5、10 §0、各阶段「层级」行、P3/P5/P6 三节、§9 与 §10（各阶段节按执行顺序重排，P3 移到 P6 之后，编号随之变化）、README。 |
| 2026-10-14 | 审核 codex 的三份 review（profiler 复用实验、自研与复用边界、cross_vendor 复核）与 GPT、GLM 的独立审查。按用户裁决（复用优先、不做源码级融合；自底向上、主线先行；先冻结基座）新增：<br>• **D22**：采集层复用官方 profiler；单一会话所有者；窗口分段导出；采集前置条件与执行策略开关分列；`dispatch(each)` 降为按需。<br>• **D23**：原生关系作为派生证据，与项目绑定分立；store 提供公共只读接口；修订 D18 第 1/3/4/5 条与 02 P3、07 §1 规则 1。<br>• **D24**：导入契约，含身份三层、来源账本、完成标记、证据索引；表示形式为 L-字段 1.0-rc。<br>• **Q8**：trace_processor 是否复用。**Q9**：P0 吞吐门槛如何推导，现行门槛不变。<br>附录 A 扩充为 28 条：新增 A.5 #25–#28，不改事件字段，`schema_version` 不变；原 A.5 改为 A.6。<br>**本轮修正的设计者自身错误**：10-10 修订 D1 理由时漏改了 02 P1 的 nsys 依据，本轮补改；本文件与 codex-tasks 中指向 `codex_reviews/` 的链接已失效，本轮修复。<br>正文改动见 02 §1/§2/§5/§6/§9、03 §5/§5.1/§6.1/§6.2/§6.5/§7/§8、04 §2/§3.7/§7、05 §2/§3/§4/§4.1/§4.2、07 §1/§2、10 P0/P2/§9/跨厂商节、12 §2/§3/§4/§8、codex-tasks/README。任务单 T8。 |
| 2026-10-15 | 审核 codex 的 T8 交付与 [自评](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-30a5e4c5b678)，设计者审核见 [claude review](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-b6ab26ea7cbc)。按用户裁决（审核判断由设计者决定；T9 不提供人可见输出），新增和修订：<br>• **D25**：冻结语义与输出，不冻结厂商分类表。源码锁转为一次性提升证明，长期门禁改为输出锁（`linker.py` 的字节锁保留）；公共模块不出现厂商类型字符串；生产默认值不带实验命名；新增永久验收"当前采集器 → 当前导入器"。<br>• **D26**：采集成本的验收口径。腾昇 A6 保留"不可判定"，P0 ⑩ 的包装开销项以结构论证豁免；成本分三层报告；窗口停顿与无效窗口策略列为 T9 必做。<br>• **Q8 关闭**：采纳 REJECT（当前接入方式）。**Q9**：方法定为三组预算，数值待 T9。<br>• 附录 A.6 增加"厂商分类表属 L-厂商"一条，L-核心 28 条不变。<br>**本轮修正的设计者自身错误**：① 10-11 review R4 已指出"源码字节锁不宜作长期门禁"，当时未裁决，T8 又沿用这把锁，导致腾昇新格式进不了规范路径（新采集的 compute 为 0）；② T8 的 `validity-criteria` 只要求设备轨非空，不要求导入器能识别，验收矩阵缺"当前采集器 → 当前导入器"贯通项；③ T8 任务单把模型级 B2 样本的锚点链与作用域覆盖当作原生优先路径的代表，没有要求在无实验注释的新采集上报告作用域覆盖，98.6% 这一数字因此容易被误读。[GPT 审查](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-d3460fd97571)冲突 6 已经指出 B2 的模块锚点依赖预先知道 Qwen 的模块命名，当时没有转成验收项；④ 02 §5 第 4 点写"没有项目探针时性能诊断仍可到模块作用域一级"，高估了能力，本轮改正；⑤ 05 §4.1 的冲突检测与前置条件两行停留在"待 T8"，本轮回填。<br>正文改动见 02 §1/§5、05 §4/§4.1/§4.2、07 §1、10 P0/P2/§9、12 §8、README、codex-tasks/README。任务单 T8.1。 |
| 2026-10-15（第二轮） | 按用户要求「推进到哪个阶段再决定」，新增 **Q10**（P4 的张量采集与数值比对是否复用 msprobe）：登记已知事实与裁决时需要回答的问题，状态为待定，P4 进入时裁决；在此之前不接入、不预留。[10 P4](10-roadmap.md#5-p4--精度差分) 增加「进入时裁决」行。同时在 [Report_for_human_reading](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-0d2ad63869ea) 新增复用边界登记表，汇总 D3/D18/D22–D25、Q8、Q10 与 01 §4 中的复用内容。没有新增或修改任何 D 条目。 |
| 2026-10-15（第三轮） | 审核 codex 的 T8.1 交付与[自评](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-c29eb5d75a76)，设计者审核见 [claude review](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-573c75ba342e)。**T8.1 Gate 通过。** 新增：<br>• **D27**：格式指纹覆盖全部注入钩子；主机身份还原须有格式依据，证据不足时保留原值；格式兼容验收报告逐跳命中数，0 必须指出断点（扩展 D25 第 5 条）。<br>• 任务单 **T8.2**（腾昇主机进程身份还原，离线，一个 Gate），列为 T9 前置，用户批准下发；P0 退出条件增加 T8.2。<br>**本轮修正的设计者自身错误**：① T8.1 §4.1 只要求"分类表版本写进解析身份"，没有要求覆盖全部格式解释，导致 `host_pid`、`is_launch` 不在指纹内；② T8.1 的 E2 与 Stage 0 只要求登记主机链"在不在"，没有要求解释到连接键，Gate 输入因此只给出 `no_bridge` 计数而没有断点；③ Stage 0 要求把全部基线放进 `docs/validation/t8.1/`，使 7.3 MB 的 `output-lock-baseline.json` 入库，CI 实际只用其中一小部分。<br>正文改动见 02 §1 P6、04 §3.7、05 §4/§4.1/§4.2/§5、07 §1、10 P0/P6/§9、12 §8、README、codex-tasks/README。 |
| 2026-10-15（第四轮） | 审核 codex 的 T8.2 交付与[自评](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-651c40aea958)，设计者审核见 [claude review](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-dc425489f08c)；同时综合用户点名的两份格式评审（[codex](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-6da71915530e)、[设计者](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-00e0b6f3ed11)）。**T8.2 Gate 通过**：腾昇当前采集三窗各 10,120 条设备记录原生 owned（格式 v3），历史与 A100 输出不变。新增：<br>• **D28**：采集配置显式化并入身份；每个格式版本带契约，导入时判定适用性；静默失败（轨道角色审计、unknown 归并）转显式；第 4 条开放式导入待用户确认。<br>• D27 背景加更正注记。<br>• 承接任务 T8.3（待用户批准），排在 T9 前。<br>**本轮修正的设计者自身错误**：① T8.1 审核与 D27 背景把 `CANN` 进程名消失归因于格式漂移，实际是我们的会话未声明 profiler level（默认 Level0 裁剪）；05 §4.1 已列"采集配置"为绑定条件，却没有要求会话声明、验收比较；② T8.2 任务单 §4.3 只要求逐跳计数"改动前后各一份"，未要求同一调用/注释配置并登记，导致 F1；③ 同类风险清单按任务编写，不随格式版本维护，v3 新增的 `Python` 进程名依赖无处登记。<br>正文改动见 04 §3.7、05 §4/§4.1/§4.2、07 §1、10 P0/§9、12 §8、00 §6、README、codex-tasks/README。 |
| 2026-10-15（第五轮） | 用户批准 T8.3 排在 T9 之前，并确认 D28 第 4 条（已证实的设备活动在类别未知时进入 E）。D28 状态改为已定；第 4 条补写适用边界（不改 `allreduceAicpuKernel`，契约登记的重复表示不进入）。编写任务单 [T8.3](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-18cd774a5eb9)。正文改动见 10 P0/§9、12 §8、README、codex-tasks/README。 |
| 2026-10-16 | 审核 codex 的 T8.3 交付、[交付复盘](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-d94c86bbac29)与 [Gate 审查](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-6d89220407b3)，设计者审核见 [claude review](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-ed6a5f5f7031)；源码复核与测试由独立复核子代理执行两轮，关键项经设计者抽查。**T8.3 Gate 未通过**：配置贯通、三值判定、C7 队列键修复、F1、版本回归与保全成立；阻塞项为 NVIDIA 设备执行轨被判为 host（B1，codex 自查发现，复核扩大到 20/21 份 Kineto 历史来源）、unknown 入选未检查轨道角色（B2）、设备轨整条缺失仍判契约内（B3）、契约约一半字段未被执行（B4）。新增：<br>• **D29**：同一事实的多个判断须同源或有一致性门禁；结构证据优先于名称，冲突显式；每份契约至少一条必需结构条件；契约条目须被执行或被测试绑定；新增判定以性质门禁、阳性对照与变异杀伤验收。<br>• D28 追加执行进展注记（另两条错误肯定路径：C7 已修，B3 交返工）。<br>• T8.3 任务单追加 §9 返工轮，用户 2026-10-16 批准下发；12 §5 新增"新增判定"测试要求，codex-tasks README §3 新增第 11 条；12 §8 T9 备忘加证据生产者表与 inspect 状态区分。<br>**本轮修正的设计者自身错误**：① T8.3 §4.3 把角色审计定义为只报告的旁路，§4.4 要求入选前提为设备执行轨，验收表却没有要求两者一致的不变量；② E5 的预期写成"无未识别轨道、无 unknown 组"，检测器坏掉时照样成立；③ §4.2 强调"合法缺项不当异常"、§4.3 第二条告警要求"设备轨缺失**且**存在未识别轨道"，把"至少存在设备执行轨"这一最基本的结构前提也放掉了；④ E3 只要求契约进入指纹闭包，没要求契约条目驱动判定或被测试绑定；⑤ 任务单给每个新能力写了"要有什么"，没写"怎样证明它对"，验收材料偏重"其他东西没变"。<br>正文改动见 05 §4/§4.2、07 §1 第 10 条、10 P0/§9、12 §5/§8、README、codex-tasks/README、Report_for_human_reading（README、02 中期更新、glossary）。 |
| 2026-10-16（第二轮，T8.3 返工复审） | 审核 codex 的 T8.3 返工交付与[返工复盘](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-711fa68dfd18)，设计者复审见 [claude review](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-81d74b957ee6)；复核与调研由两个子代理执行，关键项经设计者抽查。**T8.3 返工轮 Gate 通过**（2026-10-16，附遗留 L1–L6 转 T9 §0）：R1–R5、R8 成立，R6 成立但薄，R7 部分成立；独立复核没有发现错误输出。P0 未退出，五窗仍 indeterminate，主要原因是证据没有喂进判定链路，不是格式判不了。新增和修订：<br>• **D30**（设计者提议；已于 2026-10-16 第三轮确认）：契约的每个必需条件登记证据生产者；判定"不可观察"之前先清点产物自述；已封存采集的派生事实写进新 run，不就地改旧 store；完整性的认证只来自采集端，导入端只做精确 ID 的单向负证据。<br>• D29 追加执行进展注记：返工轮通过；第二信号作为支持范围条件（不做角色判据）的补充裁决转 T9.0。<br>• D27 追加更正注记：钩子范围只覆盖 `SourceFormat` 协议，账本处置、规则与共享判定代码不在任何代码哈希身份内，转 T9.0。<br>• codex-tasks README 第 12 条加"契约数据变异"；12 §8 的 T9 备忘改为 T9.0–T9.3 拆分建议（设计者建议；已于 2026-10-16 第三轮确认）；T8.3 任务单追加 §9.9。<br>**本轮修正的设计者自身错误**：① T8.3 §9.2 第 6 条把第二信号只放在验收与 CI，生产对 `pid ≠ args.device` 仍静默；② §9.5 R7 的契约字段映射停在字段级，没要求条件行集合与预登记逐项比较，导致"通过"掩盖了条件删除存活；③ §9.3 允许六份格式身份变化，却没要求说明版本标签与内容修订的关系；④ 12 §8 上一版未核对原件就采纳了"NVIDIA 没有独立实际配置"；⑤ D27 把"钩子"限定为 `SourceFormat` 协议，账本处置与规则代码落在身份闭包之外。<br>正文改动见 04 §3.8、05 §4、07 §1 第 6、10 条、10 P0/§9、12 §5/§8、README、codex-tasks/README、T8.3 任务单 §9.9。 |
| 2026-10-16（第三轮，用户确认） | 用户确认 D30 与 T9 拆分为 T9.0–T9.3；编写 T9.0 任务单（[T9.0](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-3e7f0f466f04)，离线，一个 Gate，待下发）。D30 状态由"设计者提议，待用户确认"改为已确认（用户 2026-10-16）；T9.1–T9.3 待编写，各在前一段 Gate 后编写。T9.0 的设计者裁决（契约修订号、第二信号做成范围条件、身份闭包 `parser.closure`、格式一致性套件等）写在任务单 §4。归档复核方变异清单至 [`2026-10-16-t8.3-rework-mutations/`](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-48cf730576e3)。同步改动见 [复审 §8](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-16641a9481fa)。 |
| 2026-10-18 | 审核 codex 的 T9.0–T9.3 交付与[自评](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-1a5b874163ee)，设计者审核见 [claude review](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-79d0492278f2)；复核由子代理执行，关键项经设计者抽查。**Gate 结论**：T9.0 通过；T9.1 通过（附测试缺口）；T9.2 有条件通过（record 自动注入范围由实现方收窄而未进 DECISIONS，本轮以 D32 追认）；T9.3 工程/测量闭环成立，但 ⑩ 的日志项与 ② 的 truncated/lost 只在验收 harness 路径成立，生产入口未贯通，开收口轮 T9.4。P0 未退出，L-字段保持 1.0-rc。新增和修订：<br>• D30 追加设计者裁决（补充）：NVIDIA `exporter.version`、`execution.mode` 保留 required，接受 indeterminate，追认 T9.1 任务单写法。<br>• **D31**（设计者提议，**待用户裁决**）：P0 ③ 改为 ③a 热路径成本 / ③b 并发无损持续速率 / ③c 突发吸收三项并报，退役单一 accepted 速率；500k 作为历史基准保留；裁决前 ③ 维持 failed。<br>• **D32**（设计者追认，**待用户确认**）：record 只自动注入 wrapper 直接启动的 Python 目标，以完整 proc_key 匹配父身份；后代与 worker 显式 attach；含流程更正。<br>• Q9：状态段注明由 D31 承接；实测回填段后加更正（"持续排空约 2.32–2.38 万/s"是生产者停止后的独占尾部排空，并发时在 GIL 竞争下塌缩），原回填文字不改。<br>• D26：加适用范围说明（腾昇豁免只覆盖原 Session 普通 step，当前 attach 以 T9.3 实测为准）。<br>• [12 §7](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/12-codex-handoff.md#7-提交与汇报) 新增 6 条交接规则（流程，无 D 号）：Gate 的 reviewed_input 必须是已提交的 blob；改设计范围、动用设计者保留裁决须先在 DECISIONS 提议；每条验收写明验证所经的生产入口；复核脚本进 tests/ 或 CI；多 case 工具的退出码由逐 case 状态汇总、零 case 非零退出；沿用 codex 自评 §5.2 的任务单六段大纲。<br>**本轮修正的设计者自身错误**：① P0 ③ 的测量协议从 T7 起没定义清楚（只写"单 writer ≥ 50 万事件/秒入队，同时报告持续落盘"，没规定循环长度、生产者是否并发、排空在什么条件下测），T9.3 又预登记"仍按 accepted ≥ 500000/s 判定"，测到的是"填满 65,536 队列的速度"；Q9 在 10-15 已定"不再用一个入队速率代表 store 能力"，却没有改 ③ 本身，同一事实两处表述不一致，是 D29 第 1 条在设计文本上的再犯；② P0 ⑩、② 的验收没写"经哪个生产入口验证"：⑩ 的日志项在验收 harness 里接了 log_reader 就算通过，生产 record 没接；② 只要求 store 标 truncated，没要求公共读取接口暴露；与 T8 "validity 只要求设备轨非空"同族，同族第三例是验收工具给导入器传 `queue_capacity=262144` 而生产 worker 用默认 65,536。新原则：每条 P0 条件写明验证所经的生产入口，验收工具不得使用生产入口没有的配置；store 记录的每种失败状态都必须经公共只读接口可见（D29"静默转显式"延伸到读取侧）。其余反思（变异杀伤率第二次出现"实现方清单 100%、复核方自设约 50%"、任务单预登记与 Gate 流程、验证成本与用户价值失衡、attach/none ≈ 2.0 的使用限制）见设计者审核 §4。<br>正文改动见 02 §3/§5/§6、03（sealed 术语区分）、04（:114/:118/:367）、05（§1/§2/§3/§4/§4.3/§5）、09（§1/§2）、10 P0/§9、12 §7/§8、README、codex-tasks/README；reviews（[设计者审核](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-79d0492278f2)、[复核证据归档](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-86904147c1b4)）；Report_for_human_reading（README、01、02、03、glossary、[progress/2026-10-18-t9-delivery-and-p0-boundary.md](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-47f0f924820e)、`tools/foundation_showcase.py` 加 t9.3 预设、[progress/assets/2026-10-18-t9.3-foundation-showcase.json](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-b893de3b23de)）。与实现不符之处的清单见设计者审核 §1.7、§8.4。任务单 [T9.4](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-e525188761b6)（生产入口收口；待用户确认后下发）。 |
| 2026-10-19 | 用户采纳 [D31](#d31--p0-吞吐验收改为三项并报退役单一-accepted-速率)：P0 ③ 改为 ③a 热路径成本 / ③b 并发无损持续速率 / ③c 突发吸收三项并报，500k accepted/s 退役为历史基准（T7 18.0 万/s、T9.3 20.5–21.3 万/s 的 failed 记录保留不改）。D31 状态由“设计者提议，待用户裁决”改为已确认（用户 2026-10-19）；[Q9](#q9--p0-吞吐门槛在原生优先路径下如何推导) 关闭，由 D31 承接。据此改写 [10 P0 验收 ③](10-roadmap.md#2-p0--store-与-schema)（旧文字保留为“历史（至 2026-10-19）”），编写任务单 [T9.5](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-06e993298ce0)（Writer 消费端移出 GIL 与 ③ 三项验收；待下发，Stage 0 可与 T9.4 并行）。仍待用户：[D32](#d32--record-自动注入范围只注入-wrapper-直接启动的-python-目标) 确认、T9.4/T9.5 下发、提交当前工作树文档。<br>正文改动见本文件 D31、Q9，10 P0 验收 ③/依赖/状态/§9，12 §8，README、codex-tasks/README；reviews（[设计者审核](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-79d0492278f2) §6、§7 加注记，原文不改）；Report_for_human_reading（README、02、[progress/2026-10-18-t9-delivery-and-p0-boundary.md](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-47f0f924820e)、glossary）。 |
| 2026-10-19（第二轮，下发前核查） | T9.4/T9.5 下发前核查（审核见 [claude review](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-47315ffad958)）：设计者失误目录 F01–F30 的复发分析显示，规则只写给实现方、写任务单时没有检查环节。新增和修订：<br>• **流程规则“设计者下发前自检”**（无 D 号）：设计者编写或修订任务单时，下发前先派只读复核代理做前提核查，再逐条回答 Q1–Q12 并附自检记录表（同日晚改为三步流程、Q1–Q13（修订后复核））；没有该表的任务单不得请用户确认下发。见 [codex-tasks/README §5](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-6fe64a9751e0)、[12 §7](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/12-codex-handoff.md#7-提交与汇报) 第 7 条。<br>• [T9.4](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-e525188761b6)、[T9.5](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-06e993298ce0) 下发前核查后修订，仍待用户确认后下发。<br>• [D31](#d31--p0-吞吐验收改为三项并报退役单一-accepted-速率) 补充（设计者提议，**待用户确认**）：③a 纳入被测线程进度比 R，③c 可吸收量以实测确定；不改 D31 的三项结构与“P1 前 ③a 不设门槛”。<br>正文改动见本文件 D31 补充，12 §7/§8.3，codex-tasks/README §2.0/§5；reviews（[下发前审核](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-47315ffad958)）。 |
| 2026-10-19（第三轮，用户裁决） | 用户采纳 [D31 补充](#d31--p0-吞吐验收改为三项并报退役单一-accepted-速率)（③a 加被测线程进度比 R、③c 可吸收量改实测、P-dispatch-window 改为计数框与同负载窗口间隔 1.2496 s）；[10 P0 ③](10-roadmap.md#2-p0--store-与-schema) 按补充改写；T9.4 / T9.5 经三轮修订后确认下发，待用户提交工作树后开工。D32 仍待确认。 |
| 2026-10-20（用户裁决） | 用户主动提出并确认 **[D33](#d33--恢复attach-不改被测代码)**（恢复"attach 不改被测代码"为默认设计；显式 `handle.step()` 推进窗口降为可选项；用户接受官方 profiler 固有扰动作为采集代价；路线细化须给出超限行为或窗口上限的显式设计，边界为单个 trace 超约 65,536 设备事件导入 partial（丢按位置排序的连续尾部）与导入耗时/内存随事件量线性增长（6 万设备事件约 110 s / 2.5 GiB））。同步改动：[02 §3](02-architecture.md#3-目标接入attach--wrap--launch) 当前实现、[09 §2](09-cli-and-campaign.md#2-record-的三种形态) record、[README](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/design-history.md) 术语表 attach 模式行、[12 §8](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/12-codex-handoff.md#8-当前待办)（2026-10-20 更新注记 + 新增待办第 6 条：D33 默认接入路线细化，任务单待编写）；Report_for_human_reading（README、02 风险表与决策表、progress/2026-10-18 补注）。10-roadmap 与 personal/FlagPerf-advance.md 经用户确认本次不改（D33 不改变 P0 退出条件；personal 文档留待代码/功能落地时同步）。仍待用户：D32 确认（T9.4/T9.5 已于同日按 [D34](#d34--t94t95-读取批次与测量边界补充) 授权修订任务单并实现，"下发"不再待办）。 |
| 2026-10-21（T9.5 Stage 0 Gate） | 设计者审核 T9.5 Stage 0 证据包（[审核](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-44739a19cd50)）：接受证据；选定同进程候选 A，淘汰 B（原型形态）；kill 前三档预算可判定（A 以 ≥100 倍余量满足），15 项未执行接受关闭；5% A/A 失败保留、不重跑，其服务的单窗耗时门撤下。新增 **[D37](#d37--t95-gate-裁决在线-emit-按模式分契约弃用以现行-writer-为参照的时间比较设计者提议待用户确认)**（设计者提议，待用户确认）：dispatch(each) 改为有界背压，时间/进度比较不再以现行 Writer 为参照，R 回归门改为对原型 A，G2 改报全线程进度比，新增自检 Q14。Stage 1 待 D37 确认后放行；进入 Stage 1 前须先对主机 CI 的压缩期尾读失败分因。正文改动：本文件 D37；T9.5 任务单头部注记；12 §8 注记。10-roadmap 待确认后改。 |
| 2026-10-21 晚（T9.5 B 类重做 smoke） | 应用户要求，设计者在 scratchpad 重做 B 类原型（无锁 SPSC 环、生产端成批 marshal、普通子进程、快速校验器），在登记镜像跑 smoke（[审核 §8](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-fe14eae2f1ea)）：B2X 十窗 G1/G2 的 k=1/2 均零丢，emit 1.65 µs，G1 R(3013)=1.00，μ≥7 万/s，内存在预算内，6 个故障反例符合预期。修订：选型重新打开（B 类领先，A 为退路），D37 第 1 条暂缓、第 4 条保留；建议 codex 在登记协议下对 B2X 补充取证，设计者起草附录 A #19 代理写者澄清（均待用户确认）。 |
| 2026-10-21 晚（用户确认补充取证） | 用户同意让 codex 在登记协议下对 B2X 补充取证，并要求起草 #19 澄清。新增任务单 [T9.5b](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-34cf6c3c0cce)（B2X Stage 0 补充取证，用户已确认下发，待用户提交工作树后开工）与 **[D38](#d38--附录-a-19-澄清写者--writer-实例的唯一物理写盘进程允许登记代理设计者提议待用户确认)**（附录 A #19 澄清：写者 = writer 实例的唯一物理写盘进程，允许登记的唯一代理；设计者提议，待用户确认，只在选 B 类时生效）。另在 [Gate 审核 §8.6](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-a3f79201c99c) 补充 A 方案上限的推断。 |
| 2026-10-22（T9.5b Gate 与 T9.5c/T9.6 下发准备） | 设计者审核 T9.5b 证据包（[审核](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-2a47357d5a94)；三个复核子代理并行，设计者抽查 4 处代码与原件）：codex 取证可信，容量与内存全面支持 B2X；复核另发现 4 处候选语义缺陷（均源自设计者 10-21 原型）、"≤100 ms 死亡检测"在规定轮询机制下结构不可达（设计者任务单失误）、测试面 22 个空洞且最终 CI 不执行候选代码，以及 Reader 全量常驻与 finalize 整读、登记镜像缺失。用户裁决：方向选 B2X 类、不保留 A；Stage 1 前插 T9.5c；Reader 流式化 T9.6 为 P0 退出前置。新增 **[D39](#d39--t95b-gate-裁决选-b2x-类不保留-astage-1-前插-t95creader-流式化t96为-p0-退出前置)**（第 1–3 条用户裁决，第 4–10 条为设计者配套修订，随 T9.5c / T9.6 下发、用户提交即视为采纳）；[D37](#d37--t95-gate-裁决在线-emit-按模式分契约弃用以现行-writer-为参照的时间比较设计者提议待用户确认) 状态行补"第 1、2 条撤回，第 4 条按 D39 第 4 条处置"；[D38](#d38--附录-a-19-澄清写者--writer-实例的唯一物理写盘进程允许登记代理设计者提议用户已确认) 标题按状态行同步为"用户已确认"（保留旧锚点，原链接仍可用）。新增任务单 [T9.5c](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-cdbf854eab27)、[T9.6](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-6d7e83e32eee)（下发前核查中）。仍待用户：D38 第 3 条与"不保留 A"的取舍（Stage 1 任务单提案时确认）、T9.5c 第 0 步的镜像方案、提交设计者文档。正文改动：本文件 D37/D38/D39；T9.5、T9.5b 任务单头部注记；codex-tasks/README §2 索引与 §5（Q14、Q15，Q1/Q11 补充）；12 §8 的 P0 退出条件；Report_for_human_reading（README、02）；reviews（[设计者审核](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-2a47357d5a94)、[证据目录](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-d0fe59db20d3)）。10-roadmap 未改（P0 ③ 中没有背压表述）。 |
| 2026-10-23（共享目录迁移与存储性能处置） | 用户审核七处文档修改稿并授权落盘，新增 [D40](#d40)：后续默认使用新工作区的 dtfs 共享目录，保留历史 ext4 数值与结论；记录逐条 flush 放大小写成本的归因，暂不修改生产 flush 或新增 dtfs 专项优化。T9.5c 的 70,000/s 改为历史容量参考与扫描观察，规定在线负载、语义、资源及扰动要求继续验收；接受离线处理耗时增加。同步 T9.5c、T9.6、T9.5、10-roadmap、12-codex-handoff 与 personal/FlagPerf-advance.md。此次仅修改文档，未改代码或历史实验包，不构成新环境正式验收或 P0 退出。 |
| 2026-10-27（P0 收尾） | 设计者对照 T9.7 交付、T9.8 真实闭环与项目阶段（初期为低负载 profiling）完成 P0 退出复审，用户 2026-10-27 批准，新增 **[D45](#d45)**：W7 有效失败处置为已知回归并降为跟踪基准；W9 以 94.44% 供给下的零回退观察作为 aarch64 A5 证据；③c 以名义窗口无损为准，不承诺 2 倍余量；③ 判为登记低负载范围达标并附已知限制清单；**P0 退出，L-字段由 `1.0-rc` 定为 `1.0`**；一并确认 D32；登记交给 P1 的设计约束与流程调整。历史失败与无效样本不改写。同步 p0-exit（md/json）、blockers.json、10 路线图、PLAN/codex-tasks README、12 交接、T9.7/T9.8 任务单、03 §8、04、人读文档与使用说明。 |
| 2026-10-27（P1 首批下发） | 设计者编写 P1 首批规划，用户 2026-10-27 批准：新增 **[D46](#d46)**（预设组成、两级 dispatch、route 判定、选层折叠、主机桥接、分析集、seal 身份传播、N1 只报告、首批的门与不做项）与任务单 [T10.1](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-29067dfd8983)、[T10.2](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-51d0d35bc759)、[T10.3](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-d60f95337bf0)。同步 05 §3 预设表、04 §3.8 状态行、10 路线图、PLAN README、codex-tasks README、12 交接。只改文档，未改代码。D50 第 6、7 条的实现口径已作为注记回填 03 §4.9/§8、05 §2/§3、06 §5.2–§5.3、07 §3.3；D49 第 2 条 c 回填 05 §3。 |
| 2026-10-27（P1 首批修订） | 用户指出 summary 丢失的信息与 T10.2 要回答的问题没有对齐。设计者核对后确认：opsum 缺设备与嵌套信息、reason 与 impl 只剩 decision、只在 summary 出现的行没有层与 corr；另有 route 判定没有排除 CPU 调用、嵌套耗时重复计入、`perf-lite` 没有 each 窗口三处缺口。用户 2026-10-27 批准方案 B，新增 **[D47](#d47)**：opsum 增加 `dev`、`nested` 两个可选字段（L-字段 `1.1`）；route 探针写静态判定表；route 判定范围为深度 0 且加速器调用；只在 summary 出现的行按 `summary_only` 降级。同步 D46 注记、03 §4.3/§4.3b/§8、T10.1–T10.3 与各状态块。仅改文档，未改代码。 |
| 2026-10-27（P1 执行契约补齐） | 用户要求保留 D47，并按本轮审阅修订其余任务书。新增 **[D48](#d48)**：关联问题归入少量开发验收反例；补齐根模型发现与前向计数、组件与探针分工、final 配置、C0-G 无探针基线、缓存、公共只读接口和有界分析，修正控制记录身份、时间口径、seal 绑定与报告测试。同步 T10.1–T10.3、02/05/10 和入口索引；范围、总预算与最终一次 Gate 沿用。仅改文档，未执行 P1 实现或实验。 |
| 2026-10-28（P1 退出复审与 P4 首批） | 设计者完成 P1 退出复审并起草 P4 首批；用户 2026-10-28 批准 D49、D50（含 Q10 裁决），并裁决 Q11 为 P3 不提前（当前目标是先实现 v1 已有功能，再让 v1 退休）：新增 **[D49](#d49)**（P1 退出，判为登记小范围通过；耗时口径与回退清单由 P1.1 修补；`perf-lite` 去掉 dispatch；加速器判定排除 `meta`；算子类别表；非阻塞项一次处置；导入速度转 P2 入口；流程调整）、**[D50](#d50)**（Q10 提议裁决不复用 msprobe；固定输入复用 v1 A100 参考包；`accuracy` 预设；张量记录与 `src` 字段，L-字段拟升 `1.2`；算子级下钻与 `introduced` 判定；oracle 四个分析器）与 **[Q11](#q11--p3故障检测与热加载是否提前)**（P3 是否提前，已裁决不提前）。新任务单 [T10.4](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-3f47daaaa459)、[T11.1](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-6deef0520efd)、[T11.2](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-97b0743ec8d6)。只改文档，未改代码。D50 第 6、7 条的实现口径已作为注记回填 03 §4.9/§8、05 §2/§3、06 §5.2–§5.3、07 §3.3；D49 第 2 条 c 回填 05 §3。 |
| 2026-10-28（P4 首批复审） | 设计者完成 T10.4、T11.1、T11.2 的复审，重读六份正式报告的导出并用 flagprof 自带解码器只读重算真实 blob。新增 **[D51](#d51)**（设计者提议，待用户批准）：P4 首批在登记范围内通过；P4.1 修订 oracle 误差口径（成对哨兵、ULP 统计、v1 相对误差退出头条、布局属性）与页面；P2a 以导入 prepare 定点分析开工；P4 第二批排在其后；读报告检查加问量级是否物理上可能。新增 **[Q12](#q12--p5-之前是否按-v1-能力清单排序)**。任务单草案 [T11.3](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-3c84559c539d)、[T12.1](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-6ce6c9c166a0)。复审页见 [10-28 复审](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-ea4d5679df2b)。仅改文档。 |
| 2026-10-29（用户批准 D51、裁决 Q12） | 用户批准 **[D51](#d51)** 并下发 [T11.3](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-3c84559c539d)、[T12.1](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-6ce6c9c166a0)；导入门限待 T12.1 规模曲线后再定，目标负载确认为 OneRec-8B 生成 32 个新 token。[Q12](#q12--p5-之前是否按-v1-能力清单排序) 裁决为建立 v1 能力清单，写入 [10 路线图 §0.1](10-roadmap.md#01-v1-能力清单p5-之前的排序依据)。同步两张任务单状态、10 路线图 P2／P4 状态、codex-tasks README、Report_for_human_reading（README、复审页 §7）。仅改文档。 |
| 2026-10-31（T13 之后设计者复审） | 设计者只读复审 T13 之后的状态并对照项目实施方案，抽查 T12.4 两份证据 JSON，发现设备工作量头条混入 A100 载入期 H2D。新增 **[D54](#d54)**（设计者提议，待用户批准）：P2 退出范围（8 卡移出、counter 移至 P3）、P6-0 昆仑芯 P800 契约探针、交付前读报告检查、下发 T14.1/T14.2 草案。复审页见 [2026-10-31 设计者复审](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-4921efdeb1c3)。仅改文档。 |
| 2026-10-31 晚（用户批准 D54、下发 T14） | 四个只读复核代理核对 T13 交付与设计者复审的数字（31 项一致）、补做 T14 下发前自检、对照项目目标、检查工程健康，并在 profile 窗口内实测设备忙闲（[复核](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-3b5745cc81f4)）。复核发现 T14.1e 草案拿 profile 窗口拆无诊断增量（跨窗口），以及 T12.4 更正页、T13 交付页、设计者复审中的计数与出处问题。用户批准 **[D54](#d54)** 全部五条及复核修订（2 卡 A100 TP2 采集、忙闲读法、导出窗口身份、14.1e 窗口内拆分、14.2b 只测），下发 T14.1、T14.2。同步两张任务单、T12.4 报告、T13 交付页、设计者复审、10 路线图 §0.1 与 P2、PLAN README、12 交接、codex-tasks README、Report_for_human_reading（README、02）、personal 指南。另在工作树修改 `ci/quick.sh`、`ci/no_site.sh` 的环境预检与 `flagprof/cli.py` 的帮助文本（解析行为不变）。 |

### D52 执行回填（2026-10-30）

四任务登记范围工程验收完成，见 [联合报告](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-9596bcfb2a96) 与 [验收矩阵](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-6b80c36d9df2)。A100 采集位置例外沿用户明确批准，所有消费继续 ext4；没有改变冻结契约、签名或误差归因口径。P2a 设备／显存成立；完整 P2 的 P2b 与后续 OneRec 匹配门限保留。P4 第二批证据齐备，退出状态为待设计者复审，本回填不是退出裁决。原失败与资源计账完整保留。

D52 资源处置补充：用户明确批准校验归档后释放本批中间目录。按原登记清单重新逐文件核验后释放 14 个 scratch/work，共约 1.64 GiB；原始采集、Store、输出、日志和失败状态保留。归档与删除前身份见 [释放回执](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-ded9f5a8ed36)，未扩大设备或时间预算。


<a id="d53"></a>
## D53 — T13 连续交付（用户已批准，2026-10-30）

用户明确下发 [T13 任务书](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-a272319ae7a0)：集中复审 P4，OneRec-8B 单卡生成及匹配 A100 基线，昇腾 TP2 HCCL／FlagCX。采用独立 rank Store 和相对组清单，生成首分歧步纳入比较；根执行覆盖完整生成步；schema 1.2 与四段式 call_key 保持。来源默认 1 GiB、OneRec 显式 8 GiB；长期数据全部 dtfs，ext4 只做可归属的临时消费并验证恢复。预算、四条件覆盖与排除项见任务书。常规工程可自主推进；契约、诊断含义、实验类型或资源范围变化再决策。本条是实施授权，未预判 P4 或本批验收结果。

### D53 执行回填：T13.1 P4 集中复审

用户下发的退出复审完成，结论为 `passed_registered_small_scope`，P4 在登记范围退出。逐项理由与未满足项见 [裁决](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-49da047de8fe) 和 [当前核验](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-601b45a4e9bd)。保留首批、T11.3、第二批原判定、失败及 layers.27 未复现记录。本条不将 OneRec、TP2 或完整 P2 判为通过；数据恢复交付由 T13.2 另验。


<a id="d54"></a>
## D54 — T13 之后：P2 退出范围、P6-0 契约探针、交付前读报告检查与 T14 下发（用户已批准，2026-10-31）

**背景**：T13 后 P0、P1、P4 均在登记小范围退出，完整 P2 未退出。[设计者复审](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-4921efdeb1c3)对照项目实施方案：验证面为 2 个模型 × 1 家国产芯片（A100 作参照）；指标 (9) 中通信开销、Kernel 利用率、Host 与 Device 传输仍缺设备侧证据。只读抽查 T12.4 证据发现，设备工作量头条中 A100 合计的 89.7% 是载入期 H2D（234.77 / 261.86 ms），只比测量前向时 910C 19.89 ms、A100 12.84 ms（已关联事件的下界），与直接读合计的方向相反；FlagGems 合计的 96.4% 在测量前向之外。数据守恒与复算不受影响，[T12.4 报告](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-dccf909d6621)头条已于 2026-10-31 按此更正，HTML 与导出待 T14.2 重出。

**提议**：

1. **P2 退出范围。** 完整 P2 退出 = 已登记 TP2 + 设备通信明确 ID 连接或显式不可用原因 + 时钟来源判定 + 设备忙闲（`perf.gap`）。[10 P2](10-roadmap.md#4-p2--设备侧与通信) 验收 ⑤ 中的 8 卡移出当前退出，改为按需扩展（出现 8 卡模型需求时另行登记）；交付中的 counter 探针与验收 ④ 移至 P3 在线监控。P2 退出提议在 T14.1 交付后由设计者起草。
2. **P6-0 契约探针。** P5 之前、与 T14.1 并行，用昆仑芯 P800 对 [05 §4.2](05-probes-and-vendors.md#42-接入一家新厂商的验收清单) 清单做最小链路检查（单卡、Qwen3-Embedding-0.6B、coverage 与块级 accuracy）。只登记适配缺口和对 `store/`、`correlate/`、`analyzers/` 的改动需求，不做完整 P6，不改变 D20 中 P6 的位置。理由：项目验收按国产芯片家数计（效果验证 ≥3 家、接口 ≥5 家），P6 验收 ① 若不成立，越晚发现返工越大；dev-1.0 已有 P800 环境与通信准备。任务单在批准并与 P800 环境维护者确认可用窗口后编写。
3. **交付前读报告检查。** 实现方的工程自验收保持不变。报告交给组件团队或其他外部读者之前，设计者对每类报告做一次读报告检查：每类不超过 1 小时，必问“量级是否物理上可能”“并列比较是否同类别、同窗口”。不恢复每个阶段的全量设计者复审。首批范围：T12.4/T12.5、T11.4/T11.5、T13 各报告。
4. **下发** [T14.1](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-7271dc8d7c92)、[T14.2](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-1fa80036fb14)，两单并行，文件边界见各任务单 §6。批准后设计者在 [§0.1 能力表](10-roadmap.md#01-v1-能力清单p5-之前的排序依据)增加“验证面（模型 × 芯片 × 规模）”一列。
5. **登记待答问题，本条不决定。** P5 进入前须给出分层验收（框架变动走完整协议，模型接入走轻量剖面），以及实施方案指标 (9) 中“缓存命中率”的口径。

**不变**：D20 主线顺序（P6-0 是探针，不是 P6）、Q11（P3 不提前）、Q12 排序，D45、D49、D51–D53 的既有裁决与历史记录。

**用户裁决（2026-10-31）**：批准第 1–5 条。T14.1、T14.2 按 [T13 之后复核](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-3b5745cc81f4)修订后下发，并一并批准复核中的以下修订：

- a. **一次登记的 2 卡 A100 TP2（NCCL）profile 采集**，回答 T14.1 Q1 的 A100 一半（冻结 A100 采集为单卡，没有集合通信记录）。环境由用户准备；配置对齐昇腾 TP2 HCCL profile smoke；设备上限与暂停规则见 T14.1。环境就绪前只暂停该分支。
- b. **设备忙闲读法**：头条用 compute（+memcpy）忙时间并集；通信任务占用单列为“跨 rank 下界 + 超出部分”；`NOTIFY_*` 不计忙，单列为等待；每个并集旁给出时长和。依据是 profile 窗口实测：`NOTIFY_*` 的归属只改变总忙 0.32 ms/步，通信任务计不计忙则让 rank 0 的忙比例在 7.7% 与 62.2% 之间变化，rank 1 在 7.7% 与 15.9% 之间（[忙闲 spike](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-324784a4241b)）。
- c. **导出携带窗口身份**（warmup、forwards、profiler 开关、dispatch 模式、窗口类型），跨窗口并列由代码检查，落在 T14.2a。`link_status` 是同一窗口内的归属维度，不属于窗口身份。起因：本轮复核在 T12.4 头条、T14.1e 草案和设计者复审中共查到同类跨窗口比较。
- d. T14.1e 改为在 profile 条件内部拆分（设备侧每步 167.3 vs 103.2 ms），与无诊断增量（+39.795／+37.908 ms）并报，不互相替代。
- e. T14.2b 冷读／热读只测不优化。
- f. P6-0 与 T14 同批启动；任务单仍按第 2 条，在与 P800 环境维护者确认可用窗口后编写。

**状态**：用户已批准（2026-10-31），含上述修订。下发前自检第 1 步由只读复核代理完成，记录在两张任务单末尾；第 3 步修订后复核见 [复核证据目录](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-74fab6d12386)。P2 退出提议在 T14.1 交付后起草；P6-0 任务单待 P800 窗口确认。

### D54 执行修订（用户批准，2026-11-01）

用户批准 T14 审阅建议并下发连续实施：关联状态用已关联/未关联项目调用；区间并集与工作量分列、逐步/均值拆分；通信跨 rank 最小值仅为观测占用；decode 相邻窗口与完整请求分开；时钟换算、对齐和误差界分开；公共 Store 派生接口提供分析上下文；窗口比较复用已有执行身份。A100 两卡入口 `bitahub-A100-2GPU`，launch 与 runner 一并支持 NCCL。普通工程故障预算内自主修复，保留失败；定向迭代、最终双解释器回归，复用真实交付链路，不增加生产重校验。完整内容以 T14 两单的 2026-11-01 修订为准。P2 退出仍由交付证据支持后单独登记。

### D54 执行回填（2026-11-01）

T14.1/T14.2 工程任务完成，已保留失败证据、旧报告与来源身份；[最终样本](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-a3dc58763b96)、[读取耗时](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-f3955146e837)、[恢复证明](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-e551f42b719d)已登记。完整 P2 退出与对组件团队交付前的设计者阅读检查分别保留，不由工程完成自动替代。

### D54 请求时钟补充（用户批准，2026-11-01）

用户批准 [请求时钟任务](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-8dfa5acb2efe)：同 capture 的 RAW 到官方导出轴映射、完整生成请求窗口及八 rank 验证；误差界与映射可用性独立记录。优先复用封存证据，必要时在登记预算内补采单个最小条件。事件 schema 1.2 不变，普通工程问题自主修复；完整 P2 裁决仍单列。

### D54 请求时钟执行回填（2026-11-01）

[八 rank 验收、双解释器回归和可恢复交付](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-aaa05675a16c)完成，新增设备使用为零。项目请求边界对应关系及完整请求窗口已可用；硬件同步误差上界仍未知，原事件时钟字段保持原含义。完整 P2 退出仍由设计者裁决。


<a id="d55"></a>
## D55 — P2 退出与收尾（2026-11-02，用户授权本次复核）

用户明确表示“我同意做P2退出和收尾”。按该授权核对 D54 登记证据，结论为 **`passed_registered_small_scope`，P2 在登记范围通过并退出**。本次退出理由、逐项矩阵和未覆盖能力见 [P2 退出记录](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-0bb32f584712)，本轮源码/证据身份与汇总复核见 [机器核验](https://github.com/FlagRT/FlagPerf/blob/941e06f022521e48c89fecac2abe078960a6715a/inference/docs/history/history-references.md#ref-4f9059d43723)。

T14 的 10 条件、13 rank 核验通过；HCCL/FlagCX/NCCL 三组各对齐 2,336 次模型通信，控制调用缺设备表示按原因保留。请求时钟补充的五条件八 rank 完整窗口成立，135 个生产文件与最终快照一致。两解释器回归、定向修复和归档公共重开沿用原验收记录，本次未新增设备实验。

P0/P1/P4 的既有裁决保持，主线阶段退出条件已齐备。硬件时钟同步误差上界未知、跨机器时钟、8 卡按需、counter 移至 P3、P800 契约探针及读取性能债保持各自边界。P5 进入前的分层验收方案与缓存命中率口径仍待明确。D54 第 3 条对组件团队交付前的设计者逐类阅读检查独立待登记，本次 P2 退出不替代该检查。历史工程报告、失败和原件不改判；本次仅新增退出证据并同步当前文档。

## 生产遥测的设备身份（2026-11-30）

PPU 和 P800 共用 NVML 调用接口。每个适配器维护可确认来源的设备型号，任务通过唯一 UUID 关联芯片。设备逻辑序号仅在框架的可见设备空间内有效；缺少身份依据时，资源报告保留节点数据和目标未绑定的原因。具体登记和读回行为见[监控指南](monitoring.md)。
