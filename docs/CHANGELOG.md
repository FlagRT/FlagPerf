# 适配与文档变更记录

## 2026-12-30 昆仑芯 P800 全模块完善与 `flagperf-inference` 0.3.2 发行包

- **Inference（Profiling 归因）**：修复 `capture_mode=final` + `dispatch=each-window` 默认前向窗口索引偏移（由第 2 次修正为覆盖全部前向），并新增模块作用域兜底归因（`flagprof::mod#<corr>`），在不改变原始原生关联优先级的前提下覆盖绕过 Python `TorchDispatchMode` 的 XPyTorch `LinearFunction` 内部内核（如 `cast_te`、`findmax1d_cluster`、`xblas_xpu3` GEMM），P800 单卡推理 `<root>.forward` 内 28 层内核 100% 关联（整体事件归因率由 22.4% 提升至 98.2%+）。
- **Inference（Oracle 跨精度语义与通信诊断）**：在已声明 `dtype` 的跨精度 Oracle 对照中，识别已核验浮点 `aten::to.dtype` 目标精度转换（`expected_dtype_cast`）与逐字节一致的同精度无操作转换来源（`expected_noop_cast_producer`，恢复残差加法的 `error_in` 与 `amplification`），原生产出 `comparable` / `ok` 判定，并将跨精度算子重放状态明确标为 `replay_cross_precision`；同时为昆仑芯默认异步提交线程命中 `flow_has_no_registered_marker` 补充 `BKCL_INFERENCE=1` 离线诊断提示。
- **Base（P800 团队 v3 声明与监控覆盖）**：原生内置昆仑芯 P800 团队算子 v3 声明（`base/configs/kunlunxin_p800_team_v3.yaml` 与 `base/vendors/kunlunxin/xpytorch_2.9_p800_team_v3/`）及兼容 profile 校验钩子，消除运行期声明补丁；升级 P800 机内 `MPI` / `P2P` 正式用例配置为 `qualification` 规模（保留 `case_config.smoke.yaml`），并对搜索型 `main_memory-capacity`（`MODE: capacity`）启用 0.1 s 连续采样与搜索型有效样本门槛（≥ 1 条窗口重叠有效样本）。
- **Operation（P800 团队 v3 声明、本地诊断与设备错误分类）**：原生内置 `p800-xpytorch29-v3` 运行配置；修复 `--execution local` 离线诊断与同模式重放时的 `runtime` 记录校验；新增厂商失败分类钩子 `classify_failure`，将昆仑芯 `cudaErrorInvalidDeviceFunction` 与 `cudaErrorLaunchFailure` 归类为 `vendor-device-error`（保持 `failed` 判定不降级）。
- **发行包**：将 `flagperf-inference` 版本升至 `0.3.2`（纯 Python、零强依赖 wheel `flagperf_inference-0.3.2-py3-none-any.whl` 及源码包）。

## 2026-12-21 Base / Operation 非特权容器与宿主机直跑统一入口

- **Base Benchmark**：新增 `--execution {docker,container,local}` 与 `--container <name>`，支持从宿主机直接 `docker exec` 进入既有非特权运行容器（自动校验设备映射、映射容器内 `ASCEND_RT_VISIBLE_DEVICES`、挂载复用或临时拷贝并在超时/中断时不删除外部容器，保留宿主机 `npu-smi` 同窗监控与报告生成），以及在容器内通过 `--execution local` 直接运行。
- **Ascend Base Toolkit**：新增 `--execution {docker,host}` 与 `--toolbox-path` / `--cann-path` / `--mpich-path`，支持宿主机非 root 直跑（自动发现 `$FLAGPERF_TOOLBOX_DIR`、`~/Ascend/toolbox`、配置路径及默认路径下的 ToolBox `>= 26.1.0`，无需 Docker 与 `--allow-privileged-root`）。
- **Operation**：`diagnose --replay` 支持沿用源任务的 `--execution local` 进行本地同输入复放（保持 Docker 源任务的镜像 ID 严格校验，拒绝跨模式降级）；Ascend local worker 在未预先 `source` CANN `set_env.sh` 时自动加载本机 CANN 环境变量。

## 2026-12-21 `flagperf-inference` 0.3.1 发行包整理

- 将外部训练观察适配器 `ObservationSession` 正式收编进 `flagprof.training`（`from flagprof.training import ObservationSession`），保留 `inference/tools/flagscale_adapter.py` 向后兼容重导出；导入不加载 `torch`，未设置 `FLAGPROF_TRAIN_OBSERVE` 时保持纯 no-op。
- 新增 `flagprof --version` 版本输出，并将 `flagperf-inference` 发行包版本升至 `0.3.1`，配合 `test_packaging.py` 校验包版本号、CLI 版本输出、全部厂商契约与报告静态资源及 `ObservationSession` 生命周期。
- 面向跨平台纯 Python wheel（`flagperf_inference-0.3.1-py3-none-any.whl`）及源码包的可复现离线安装与镜像固化。

## 2026-12-14 BR166 运行与监控检查

- Training 根据厂商 execution 适配器加载设备扩展、选择通信后端。CLI 从注册描述读取厂商和遥测来源，保留 `record --plugins` 自定义入口。
- 计算、搬运、内存和通信共用按芯片校验的实现约束。Toolkit 按物理端点选择运行时设备，并复核子进程的 UUID、PCI 与可见顺序。
- P800 和 PPU 的计算用例限定 `native-xpytorch`，BR166 限定 `native-supa`。运行计划会验证合并后的配置。
- [BR166 预检](biren/README.md) 按入口处理共享授权。监控仅把同时具有利用率和显存读数的样本计入有效数量。
- Inference wheel 包含壁仞契约与版本锁。[遥测检查](../inference/docs/monitoring.md) 支持按卡查询 `brsmi`，采样和任务登记按 UUID 关联。

## 2026-11-30：PPU/P800 遥测设备归属

- 设备型号经适配器核对，容器任务以唯一 UUID 关联芯片。历史注册记录若缺少实体，读取时按未知身份处理并保留原因。排障及选卡说明见[监控指南](../inference/docs/monitoring.md)。

## 2026-11-16：推理监控、诊断与结果交付

- 合入 Ascend/NVIDIA 遥测、独立节点监控、滚动保留和在线故障诊断；新 Store 使用 schema 1.3，监控及诊断默认关闭。
- 新增独立 CPU FX/ONNX 导出、离线交互报告、两路/三路 Oracle、runner 性能基准、条件比较和历史重绘。
- 保留已有厂商和模型适配，补齐退出回执整合与 wheel 报告静态资源。使用与来源见 [Inference](../inference/README.md) 和 [迁移记录](../inference/docs/migration.md)。

## 2026-11-12 — 模型适配 PR 审查修复

- CTR/rerank 使用任务专属 Oracle 身份，采集的 scores 输出可进入差分报告；批次、初始权重、打分语义与代码身份纳入比较。
- 包任务执行组件/数值策略开关及 repeats，并检查采集器配置冲突；不适用参数显式报错。
- embedding/rerank 采集入口统一要求显式厂商代码授权；代码指纹递归覆盖子目录，模块缓存按代码版本隔离。
- CLS 默认右填充并选择首个有效 token；修复单样本非单位步长分数的二进制导出。
- embedding 训练 loss 显式使用 FP32 池化、归一化与相似度计算，数值协议记录精度边界。
- 新增 CPU 完整采集与 Oracle 回归，并加入有 torch、无设备的 CI 作业。用法与验证入口见[模型适配](../inference/docs/thead-model-adaptation.md)。
- 后续排查修复编译器测试的进程状态依赖；补齐 CPU 套件的 Transformers、Accelerate 和 Triton 依赖，线上 CI 扩展到完整推理套件及 Gloo TP2。厂商镜像缺少驱动时的 CPU 隔离方式见[使用说明](../inference/docs/usage.md#cpu-冒烟测试)。

## 2026-11-11 — Training v2 标准训练观测（候选）

- 复用 Inference v2 采集、Store 和报告，新增训练阶段、标准分类/HF causal LM、梯度与参数对比、检查点恢复及标准 DDP 逐 rank 入口；旧训练入口保留。
- CPU/PPU 功能与无采集对照通过，P800 最小设备健康探针未完成，保留为待验证；不声明模型收敛或独占性能资格。
- 入口与边界见 [Training v2](training/v2.md)、[验证记录](training/v2-validation.md)。

## 2026-11-03 — 平头哥 PPU Inference（flagprof v2）候选适配

- 新增 `inference/flagprof/vendors/thead`（会话、格式契约、分析、证据、导入与执行）并把
  `thead` 接入 record/launch/seal/import/report 共享路径；身份经 `FLAGPROF_THEAD_IDENTITY`
  sourced JSON 注入并做 ppu-smi/torch UUID 交叉核验，契约钉住 PPU-ZW810E、驱动
  1.5.1-1d747a/1.5.3-5239a4、torch.profiler 2.10.0、schemaVersion 1。
- thead 采集的 `performance_disposition` 固定 `not_qualified`；集合通信只采信 exporter
  显式元数据（kernel 名字族不作判据，见下方实测定案）；多窗口时钟按窗口独立投影。
- 通用修复两处：契约 `expected_process_names` 接受解释器显示名 `python`/`python3`
  （PPU Kineto 以 argv[0] 派生显示名，非工作身份）；内置运行器直连 `--inputs` 时补齐
  oracle 身份（model_files/inputs_sha256/oracle_id/samples/batches/probe_alg），
  使 accuracy 预设不经 prepared 包也能做 A/A。
- 新增 `inference/tests/test_thepad.py` 负例回归与真实 PPU exporter 片段 fixture
  （含 provenance 与 `.gitattributes` 行尾锁定），并接入通信探针测试。
- 真机实测（2026-11-03）：单卡端到端 record → import → inspect → report；预设矩阵
  perf / perf-lite / accuracy A/A oracle（逐位一致）/ modules / perf+memory / coverage
  （gems 镜像）全通过；TP2 双 rank（nccl）group complete，并据隔离实测定案集合通信
  识别：PPU 通信 kernel 均带显式 `Collective name` 元数据，`pcclKernel_AllReduce_RING_LL_Sum_float`
  名含 AllReduce 而元数据为 barrier——维持只认显式元数据、不钉名字族；delivery
  publish→verify→restore 跨容器通过。同型第二台主机（契约允许的另一驱动版本）复制
  CPU 套件、单卡冒烟与 TP2，结果一致。
- 新增 [PPU Inference 指南](thead/inference-v2.md)，更新文档导航与 Inference 使用说明。
## 2026-11-04 — P800 Inference v2 文档与数值边界复核（未发布）

- 撤回策略后的源码在两机重新通过 Inference、Gloo、Base、Operation、公开分发回归；7 份历史 Store 校验及报告重建通过，补充 accuracy 报告判读和新模型接入限制。设备占用预检拒绝，未重新执行硬件推理，开放缺陷和资格不变。

- 补齐公开导航、固定栈准备、输入包生成、基线/采集/离线判读、TP2 依赖与排障说明；区分现行命令与编号文档中的历史设计。
- 登记 P800-INF-007：同一 P800 的 OneRec 单卡/TP2 第 14 个生成 token 为 6741/5582，最终 hidden 摘要也不同；根因未确认，TP2 内部一致不代表与单卡等价，精度与完整性能资格尚未通过。
- 更正历史回归计数（Inference 总计 19、含 1 skip；Base 总计 381、含 1 skip），保留采集证据限制与历史失败。文档核查不新增设备运行结论。
- 后续定位 P800-INF-007 的直接触发：BF16 输出舍入造成两个最高 logits 并列。曾添加的 FP32 词表头策略、入口及专项测试已按用户要求撤回；离线重投影只作诊断，不改变原 BF16 协议，缺陷未关闭。

## 2026-11-03 — P800 Inference v2 候选适配（未发布）

- 新增独立 kunlunxin 采集/格式契约与真实 SMI/UUID 身份接入；复用公共 Store、参考、导入和报告，不继承 NVIDIA 硬件资格。
- 兼容固定 FlagRT 镜像的 Linux pidfd/memfd 包装、FlagGems 注册接口与 Transformers TP 计划；补齐 runner 分窗口 step、functional collective 观测与子进程超时回收。
- 增加候选使用指南与 CPU/真实 Gloo 回归。模型实测、失败与未闭合边界以指南为准，不自动声明性能资格。

## 2026-11-03 — 移除 Inference 历史资料目录

- 删除 `inference/docs/history/` 全部 5 个文件，更新模块入口和文档导航。
- 正文历史引用改指删除前的固定 Git 提交，保留原有出处与锚点。

## 2026-11-02 — Inference 迁移后整理

- 新增 `inference/tests` CPU 冒烟测试（无 torch 导入检查；假厂商插件走通 record → import → inspect → report）及 `inference-smoke` GitHub Actions（Python 3.9 / 3.11）。
- 删除 `docs/inference` 下 13 个跳转页，入口改指 `inference/README.md` 与 `inference/docs`；修正 Ascend 指南中的 v1 Inference 命令。
- `inference/docs` 分为框架文档与 `history/`；02 §6 改为实际目录结构；migration 增加 v1 未实现项，来源改为逐字节对应的开发仓库提交；usage 增加设备最小验收与冒烟测试。
- `delivery publish` 不再要求特定文件系统；源码增加许可证头；清理 `.gitignore` 中的 v1 条目。

## 2026-11-02 — Inference 迁入 flagprof v2

- 以进程探针、厂商采集、封存导入、Store、分析器和报告替换旧模型评测入口；增加脚本与可安装 CLI 入口。
- 将 v2 的 00–12 框架和决策记录迁入 `inference/docs`，增加两人协作导航、当前使用说明和历史引用索引。
- 旧 Inference 文档入口指向新指南；旧命令与结果通过迁移前提交恢复。测试、验收工具和实验记录继续留在本地验证工作区。

## 2026-10-27 — 平头哥 PPU Operation 候选适配与验收文档（未发布）

- 新增 `operation/vendors/thead` 与 `torch210-ppu`：锁定镜像、固定源码 FlagGems 构建、候选授权及设备身份校验；复用公共 catalog、输入、容差与报告协议。
- Docker 及 local 首轮+28 个续跑各尝试 308 个适用组合，各保留 299 个 `partial`、9 个 `failed`；partial 中各有 9 项缓存路由证据不足，原始 local 首轮的 390 个 not-run（166 适用、224 类型不适用）不改写。原失败、中断与重跑独立保留。
- 如实记录 FP32 数值超差、LayerNorm 混合 dtype 拒绝、FlagGems FP32 首次调用超时，区分复现事实与未确认根因；修正“未知降精度格式”“开关无效”及“linear 最小脚本无 DONE”等过度或错误结论。运行栈保持 `validated:false`。
- FP8 所测 runtime 路径不可用；代表性 Asight 采集和补充 Base/P2P 证据不替代完整 Operation 验收，原生 PPU 指标不映射为 Ascend 六组计数器。
- 根 README、docs 导航和各级 PPU/Operation 入口同步状态、失败与晋级条件。CPU 回归历史结果为 Operation 167、公开分发 14；Base 共 381（380 通过、1 skipped）。无 Ascend 硬件，本轮未做 Ascend 实机回归。

## 2026-10-21 — P800 Operation 完整矩阵与文档复核（未发布）

- Docker/local 各完成 728 项规划中的 308 个适用组合尝试；保留数值、编译和运行失败，干扰与独立补测分列，不宣称原 Docker 整轮持续独占。
- 主 README、Operation 入门及厂商导航同步最新覆盖、最小命令和报告位置，区分 Base 发布范围与 Operation 的 `validated:false`。
- 登记公共精确比较统计缺口 `OP-CHECK-001`，保留间歇 trace 限制与六组计数器 not-supported；不改写程序判定或历史证据。
- 说明仓库 Case 扩展与任意外部自定义 kernel 接入的区别；不增加新能力或宣称完成硬件验收。

## 2026-10-20 — P800 Operation 文档分层与责任说明（未发布）

- 厂商 README 保留运行入口和必要边界，机制、覆盖和历史失败迁入独立文档；保留失败与源码身份，不改写 evidence。
- 更正最新 div FP16 与历史 tanh FP16 缺事件记录的批次归属，说明计数器未接入不等于硬件不支持。
- 明确原生/FlagGems 错误的证据与归因边界，local 代表验证为七 case/14 组合；独占全量待资源和框架问题处理后再执行，本轮不安排 Ascend 实机回归。

## 2026-10-20 — Operation 各芯片最小运行说明（未发布）

- 入门指南补齐 Ascend、P800、NVIDIA 及四个旧厂商 local 兼容入口的预览/实际执行命令，明确镜像、解释器、设备预约与支持边界。
- 说明 P800 专用 runtime profile 与 workload/profiling 的区别，以及省略 profile 会选择旧昆仑芯入口。
- 对齐 Ascend/P800 厂商指南的最小原生案例，说明两者特权参数差异；不修改运行行为、已有证据或 validated 状态。

## 2026-10-15 — P800 Operation 公开契约与交付边界（未发布）

- 公开分发测试增加 P800 专用 profile 的 Docker/local 文档示例、全类型 728/308/420 分母和多设备/尺寸规划，纳入 vendor README 的链接与私有路径检查。
- 现有 CI 增加 P800 Operation 标准库门禁与负例测试；不要求设备、Docker 或 torch，不更改 Ascend 命令。
- 明确评估覆盖与全通过的区别；原生路由、共享性能、profiling 和已知算子失败仍按实际范围保留，Operation 保持 `validated:false`。

## 2026-10-14 — P800 Operation Day 08/09 评估与离线交付核对（未发布）

- 完成 52 case、308 个适用组合的 Docker daily 尝试，保留 275 partial、27 failed、6 blocked 及 420 个类型不适用项。
- 完成 7 个 local 代表 case、14 个双路径 smoke；local 结果独立列出，不与 Docker daily 分母合并。
- 按 Day 06/07/08 的三个源码身份分别重建离线报告，核对 728 个唯一组合、源 evidence 哈希、复放命令和确定性；Operation 继续保持 `validated:false`。
- 保留底层 kernel/编译/数值失败及两次 Docker 查询异常；不将评估覆盖写成 runtime 晋级，不重新解释 Base/Toolkit 历史资格。


## 未发布：模型分析与算子诊断更新

- 图导出的输入准备与执行均使用 CPU，宿主容器不再要求设备/驱动挂载；FX 重载核对原生输出一致。
- 配置 YAML 错误、推荐资产缺失及离线命令不适用参数提供明确提示；补齐 A100 虚拟环境调用与固定参考输入使用说明。
- Inference 新增 DeepFM、DLRM、OneRec-8B，采用模型、厂商、组件与注册描述分层；保留合成资产准备工具。
- 接入 A100 精度与 single/TP2 性能参考、schema 4 核心/附件、跨设备比较；NVIDIA 通用入口收敛为参考生产。
- 性能默认开启独立管理面监控；成功无异常的普通任务默认精简原始证据，支持显式完整保留。
- 新增 CPU 离线 analyze、历史参考转换、成本预检、分片明细和受监督 CUDA trace 分析。
- 补充四模型、参考包、监控、离线恢复与版本迁移的公开使用说明。

- 新增单卡/TP 逐层性能采集：独立基准、模块计时、显存、设备事件与路由证据。
- 新增 `report` 性能视图、层/rank/shape 筛选、portable 证据包和有界 profiler 重新分析；兼容旧报告重建入口。
- Preview 默认采用轻量证据、分组搜索和动态预算，续探可复制通过摘要校验的缓存组；执行升级需重新 preview。
- 补齐逐层使用、Preview 和指标来源指南；公开配置继续由使用者提供镜像、模型和编译器资产。

- Inference 提供 Qwen3-Embedding-0.6B 的模型/模块精度、单卡与 TP 整体性能、独立通信采样、三组件比较和图导出。
- Preview 使用 schema 3 策略，支持检查点续探与执行/分析身份区分；环境由用户配置，厂商编译器资产按实际来源封存。
- 整理模型、执行、分析和报告目录；新增面向首次使用的说明，旧 Inference 从工作树移除，提供历史恢复方式。
- Operation 增加独立显存与 profiling、双路径性能比较、公共诊断与显式 replay、进度及报告更新；保留 `--profile` 兼容别名。
- Base 的 ToolBox 路径改为通用示例，使用者通过自己的配置指定本机位置。
- Generate 原有设备监控脚本移入自身 `monitoring/`，消除对旧 Inference 目录的依赖，保持监控行为。

## 2026-10-15 — 平头哥 PPU Base 集成（待发布）

- 接入平头哥 PPU（ZW810E）Base runtime：非特权有界容器、显式物理选卡、UUID 绑定、逐卡监控与清理；统一 `run.py` 入口与 Ascend/昆仑芯共享资格审计。
- Base 覆盖 21 个 case×变体条目：18 项可执行（6 精度计算、H2D/D2H×锁页/非锁页×基线/跨 NUMA、带宽/容量、2–16 rank AllReduce 与恰好 2 rank P2P），3 项启动前跳过（FP8 算子路由失败、两个跨机 Case）。
- INT8 经 `torch._int_mm` K-major 前置进入调优内核；行主序回退证据保留在受控结果根并建议上游跟进，不作为对外数字。AllReduce 单迭代用时对 rank 数非单调，高 rank 资格须在各自窗口内重校 ITERS。
- 锁定镜像保持 `release_stage:candidate / validated:false`，每轮 run 显式 `--allow-candidate-runtime`；16 rank 资格与 validated 复评列为维护者后续动作，不自动晋级。
- 补齐中文使用与验证文档及全部 15 个 case 目录的芯片 README；站点信息不入公开文档，原始测量保留在受控结果根，不随源码分发。

本次文档整理与离线检查没有重跑硬件；历史测量、稳定性与项目例外见
[PPU 验证说明](thead/validation.md)。

## 2026-10-10 — 昆仑芯 P800 Base 与 Toolkit 集成（待发布）

- 接入 P800 runtime、显式物理选卡、PCI/UUID 绑定、监控和受限容器清理。
- Base 覆盖 10 个可执行 Case 与 5 个提前跳过 Case；支持单卡计算/传输/内存、2–8 rank AllReduce 和双 rank P2P。
- Toolkit 增加 12 个独立 XBLAS/XRE 测试，保留载荷、计时、正确性、监控与诊断合同。
- D2D 总览分为设备内存读写带宽与 runtime memcpy 拷贝吞吐两行，保持原摘要格式。
- 共享配置按 generic、vendor、chip、override 合并；旧 Ascend 入口、租约和历史报告读取继续兼容。
- 补齐中文使用与验证文档，公开模板移除站点路径，声明宿主 PyYAML 依赖；开发记录与原始证据不随源码分发。

锁定 runtime 经维护者确认设为 validated:true / partial，绑定明确验证范围与摘要哈希；
当前版本无需 candidate opt-in，历史失败和单次资格状态保留。历史测量、稳定性和项目例外见
[P800 验证说明](kunlunxin/validation.md)。本次文档整理与离线检查没有重跑硬件。

## 2026-10-19 — 平头哥 PPU Base 首次集成（待发布）

- 接入 PPU-ZW810E provider（16 卡候选 runtime）：显式物理选卡、UUID/BDF 绑定、`ppu-smi` 监控、有界容器与三层身份校验。
- Base 覆盖 12 个可执行 Case 与 3 个提前跳过 Case：单卡计算/传输/内存、AllReduce 2–16 rank 契约、双 rank P2P；共享 day-6 契约双芯片化，P800 行为不变。
- AllReduce 资格按部分完成条款以 8 rank 五次完成；16 rank 需独占窗口，迭代数不得跨 rank 数外推。
- P2P 对标 ascend `p2p-single-node-v1` 扫点协议：单卡双芯拓扑按同卡两芯/跨卡 staged 两对 × 4 规格建矩阵，校准钉扎 ITERS；配置 sha256 名单强制显式 `--case-config`，计划与名单一致性由守卫测试保障。
- 执行器 rank 证据按数字序收集，修复两位数 rank 运行的假失败；监控采样与 run 判定语义保持共享。
- 公开文档 `docs/thead/`、公开分发检查、FP8 唯一跳过与 staged 路径口径均有独立证据；站点信息不入源码分发。

## 2026-09-12 — Ascend Base 与 Operation 集成（待发布）

- 同步 Base 短时默认配置、容量测试结束等待配置及 `npu-smi` 进程占用检查；保留设备 lease 和独立状态。
- 同步单机双 rank FlagCX P2P 资格矩阵、校准、故障检查及失败会话恢复，正式协议命名为 `p2p-single-node-v1`。
- 将校准依赖和资格记录整理为可分发摘要；正式计划不依赖私有结果目录，绑定配置、范围与镜像身份。
- 接入 Operation 通用 CLI、52 个 Case、CPU 参考、路由取证、独立计时、失败诊断及多批次报告。
- 同步 add/sub/rsub 和 triu 工作量线性计数修正；保留原 Case 算子和其他公式，反向三倍仍为估算。
- 旧 SSH Operation 入口迁入 `operation/legacy/`；旧 schema 结果保留读取兼容，不提供重复的单算子执行入口。
- 补充公开文档导航、Ascend 环境与支持范围、P2P 协议、验证方法和公开覆盖摘要；清理本机路径与内部文档链接。
- 新增无需设备和私有镜像的公开分发检查，完整回归仍在锁定运行镜像执行。

此次更新没有重跑 NPU。历史实机记录与本次离线验证分别说明；镜像分发、完整硬件复验和远端 CI 状态
不由代码同步自动完成。详见 [验证与维护](ascend/validation.md)。

## 2026-09-02 — Ascend Base 首次集成

加入 CANN 9 / Torch-FL Base 适配、统一 Benchmark/Toolkit 入口、运行身份锁、设备选择与租约、
独立报告及测量窗监控。当前支持范围以本次更新后的使用指南和 runtime 记录为准。
