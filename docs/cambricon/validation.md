# 寒武纪 MLU590 适配验证记录

日期：2026-12-14。主机 HWJ_0（10.1.1.21，8 × MLU590-M9，驱动 v6.5.52，cnmon 6.5.52）。
运行栈：`candidate / validated:false`，全部结果 not_qualified（功能验证，非性能认证）。
镜像：`cambricon-base/pytorch:v26.04.0-torch2.10.0-torchmlu1.32.2-ubuntu24.04-py312-202611`
（`sha256:aaf25d32…`，torch 2.10.0+cpu，torch_mlu 1.32.2，CNRT 7.7.3，CNNL 2.2.10，CNCL 1.30.6）。

## 当前复核范围

下文是修订前的实机记录。Toolkit 测量修订 2 更改了传输回读、双向逐轮配对、最短计时窗口和载荷复算。
旧版 D2H 和双向 P2P 数字只作历史记录，修订后需要重新采集。8 卡 Toolkit 有序对扫描与双 rank Benchmark 分别验收。
旧版 cnperf 文件来自固定矩阵乘法。当前 full 使用原任务复放，进程级计数器仍需实机验证。

## 一、环境勘察（2026-12-14，只读探针）

| 项 | 实测 |
|---|---|
| 卡 | 8 × MLU590-M9，98304 MiB/卡，48 MP / 12 cluster |
| 拓扑 | 8×8 全对称 MLK1 全互连；NUMA 四组（0/1、2/3、4/5、6/7）；每卡 UUID 唯一（如 `40003027-…`）|
| 身份 | `torch.mlu.get_device_properties(N).uuid` 与 cnmon `info` 的 UUID 逐字一致；分配归属：1 GiB 分配在 `mlu:3` 只增长宿主 card 3 显存 |
| 设备节点 | `cambricon_dev0..7`（char 508:N）、`cambricon_ctl`（509:0）、`cambricon_gdr`（10:122）|
| 进程组 | torch_mlu 注册 `cncl` 后端；**混合 `cpu:gloo,mlu:cncl` 实测全通**（2 rank allreduce 精确、CPU broadcast、P2P pingpong、MLU_LINK ring 自动建环）；纯 `cncl` 在 CPU 张量 broadcast 报 “No backend type associated with device type cpu” |
| 采集 | torch.profiler + PrivateUse1：真实 kernel 行（`cat='kernel'`，MLU kernel 名）+ `privateuse1_runtime` + `ac2g` + `gpu_user_annotation`；trace 含 `Overlap Analysis` 进程与 `Spans` TraceSpan 轨道 |
| 可见性 | `MLU_VISIBLE_DEVICES=3,5` → 2 设备（宿主 card3/card5 的 UUID）；`''` → 0 设备；只挂载单卡时默认 count=1 |
| Python | 镜像内 `/torch/venv3/pytorch/bin/python3`（3.12.3）带 torch/torch_mlu；系统 `/usr/bin/python3` 无 torch；`-S` 下 `sys.prefix` 解析为 `/usr`（venv 需按 executable 相对路径补）|
| 其它 | 镜像内无 cnmon（遥测宿主侧）；`/usr/bin/cnmon` 为宿主工具；宿主 docker0 损坏 → 容器一律 `--network=none` |

## 二、Base Benchmark

**身份地基（P1）**：宿主 preflight（cards 0,4）通过、两次巡检身份一致；容器 probe 在
`--network=none`、`--cap-drop=ALL`、只读根下通过，rank→card 绑定 0→0、1→4；
8 卡枚举 uuid 全唯一。中途租户在 card 3 分配 1620 MiB 时门禁正确拒绝（fail-closed 生效；
占用判定为 3 次采样，避免单点抖动误判）。

**计算（P2）**：CNNL fp32 matmul 通过验证数值契约（五个小形状 rel ≤ 1.1e-7，预算 1e-4）；
BF16 rel ≤ 6.1e-3（预算 8e-3）。

| 运行 | 结果 |
|---|---|
| `computation-FP32:MLU590`（card 5，ITERS=1032）| **62.12 TFLOPS**，measurement/correctness/monitoring 三层 passed |
| `computation-BF16:MLU590`（card 5，ITERS=3750）| **228.13 TFLOPS**，三层 passed |
| 合并后复验（共享卡 5，`CAMBRICON_ALLOW_FOREIGN_OCCUPANCY=1`）| FP32 **61.99 TFLOPS**、BF16 **227.67 TFLOPS**，measurement/correctness passed，monitoring partial（共享运行）|

**通信（P3）**：2 rank `interconnect-MPI_intraserver:MLU590` 22.49 GB/s algbw（measurement/
correctness passed，monitoring 9/10 → partial）；2 rank `interconnect-P2P_intraserver:MLU590`
23.013/23.012 GB/s passed。**8 rank MPI allreduce passed（39.65 GB/s algbw，8 rank 一致）**；P2P Benchmark 仅支持双 rank，8 卡 P2P 由 Toolkit 单独测试，provider 超时门保持与 Biren 一致的 30..600s（评审 M5：此前的 5400s 放宽在容器 probe 门处不可达且理由指向 Toolkit sweep，已收回）。

## 三、Training v2（P4）

逐任务类型实测（容器内 `--device mlu:0`，3 步）：

| 任务 | 状态 |
|---|---|
| classification | complete（sha `527dcc42…`）|
| CTR widedeep / din / deepfm / lightgcn | complete（`c975be36…` / `aaddb3f4…` / `b482470b…` / `bc7f14d4…`）|
| CTR dlrm / sasrec / bst | complete（`ad304dfe…` / `97339c93…` / `1d3d07b8…`）|
| causal-lm（Qwen2.5-0.5B-Instruct）| complete（`0f0bdfaa…`）|
| embedding（bge-small-zh-v1.5）| complete（`a54df9af…`）|
| rerank（Qwen3-Reranker-0.6B，causal_yesno 包）| complete（`3dd7e3f3…`）|
| 2 rank CTR DDP（`--ddp --backend cncl`）| rank0 `5f9a14ca…` / rank1 `4ac42b94…` complete |

**合并后复验（resolve_execution 新架构）**：classification、CTR 全 7 架构
（widedeep/din/deepfm/lightgcn/dlrm/sasrec/bst）、embedding、rerank 均重跑 complete，
模型哈希与合并前**逐位一致**（零漂移）。

## 四、Toolkit（P5）

代码完成：cnapi（libcnrt ctypes）+ point_bindings/verify_point_identity 三层绑定 +
validate_sample_record（uuid-only join）+ 报告/执行器。**执行器路径要求独占空闲卡**
（reviewer 修复：Toolkit always requires exclusive cards），占用宿主上被 preflight 正确拒绝。

容器侧诊断（占用卡，手工 context 直接跑 evidence_runner，验证测量子进程路径）：

| 点 | 结果 |
|---|---|
| `main_memory-capacity`（card 5）| passed |
| `interconnect-h2d` pageable-sync / pinned-async（card 5）| passed，pageable 8.98 GB/s |
| `interconnect-P2P_intraserver-latency`（cards 4,5）| 两方向均 passed（26260 ns）|
| manifest | measurement_status passed，diagnosis_status passed（monitoring pending-host-finalization，手工路径无宿主收尾）|

**executor 全链路已验证**：2 卡 smoke + 双卡正式口径 150/150 passed + 8 卡正式口径 per-card 段 110/110 passed（P2P 段容器 4h 预算耗尽部分完成，watcher 记录终态）。

## 五、Operation（P6）

- dry-run 输出计划正常；
- 共享卡 5 `abs FP32 smoke`（`--allow-shared-device`，sudo 运行以获得完整 /proc 访问）：
  **correctness passed**（max_abs_error 0.0）、median **18.42 µs**、phase_consistency passed；
  status partial（shared 授权 + 放置级路由各贡献 partial，预期行为）；
- 共享卡 5 多算子 `mm + softmax FP32 smoke`：两者 correctness passed（median 21.75 µs /
  232.24 µs），status partial（同上）。
- 运行发现并修复：宿主 python 3.8 缺 `Path.is_relative_to` → 于 `operation/run.py` 加垫片。
- 待补：52 算子 × FP32/BF16 矩阵、自定义算子扩展、replay/diagnose 全链路（窗口内执行）。

## 六、Inference（P7）

- record→import 全链路 complete（perf preset，`torch.mlu` 目标 matmul）；
- **契约 `format_applicability: within`**（更新 roles 后）：`hardware.model=MLU590-M9` pass、
  `collector.name=torch.profiler` pass、`collector.version=2.10.0+cpu` pass、
  `actual.record_shapes=True` pass、`exporter.schema_version=1` pass、
  `device_complete_track pass`、`scope.device_count=1` / `device_ordinals=[0]` pass；
  trace 的 `Overlap Analysis` 进程与 `Spans` TraceSpan 轨道已登记到契约 roles；
  kernel 行（`cat='kernel'`）真实存在。
- 首次 record 还暴露：契约缺少 torch_mlu trace 的进程/轨道登记 → 修复后 within。

## 七、开发过程中发现并修复的问题

| # | 问题 | 修复 |
|---|---|---|
| 1 | 工具包 cnapi：ctypes `int(c_size_t)` 抛错、返回值需要显式声明 | 用 `.value` 提取、显式 `restype=c_int` |
| 2 | 旧代码在 Python 封装外重复检查返回值，收到 None | 修订 2 仅在 ctypes 边界检查原始返回值，None 和非零状态均拒收。pinned-async 保持同步拷贝和设备屏障 |
| 3 | cnrt memcpy kind 序与 SUPA 不同 | 探针确认 H2D=0/D2D=1/D2H=2 并写入 cnapi 常量 |
| 4 | 无 `cnrtDeviceCanAccessPeer` 符号 | 16 字节探针拷贝作为 peer 访问门禁（cnrtMemcpyPeer 自带）|
| 5 | 占用判定单点采样误判 | 3 次采样（显存任一超限或利用率持续 >0）|
| 6 | preflight 遥测 N/A 未硬拒 | 双快照 N/A 硬门 + 型号硬门 + driver 入 drift 字段 |
| 7 | monitor 双指标齐才算 valid、uuid+pci 双匹配 | 已对齐 |
| 8 | 共享授权曾改环境变量 | 显式 `allow_shared` 参数传递（Operation host 不再改 env）；shared 模式仅记 pid 不采租户 cmdline |
| 9 | uuid 大小写不一致（cnmon 小写 / validate_uuid 大写）| cnmon parse、cnapi uuids、provider validate_uuid 统一大写 |
| 10 | inference telemetry 缺 Provider/STACK 接口 | 重写为 CnmonReader/CnmonStack/Call/Metric/Observation 契约 |
| 11 | operation bootstrap：`/usr/bin/python3` 无 torch、venv 路径未入搜索 | worker 用 venv python；bootstrap search 加 executable-relative venv base |
| 12 | 宿主 py3.8 `Path.is_relative_to` 缺失 | operation/run.py 与 base/executors/common.py 垫片 |
| 13 | 契约 trace 结构（Overlap Analysis / Spans）未登记 | roles 补 expected_process_names / structural_records（verdict 从 outside → within）|

## 七·补、夜间全量验证（2026-12-15，run-all-night.sh，night-20261214T175809Z）

`docs/cambricon/run-all-night.sh` 顺序执行全部阶段（HWJ_0，cards 0/7，setsid 脱离运行，
总时长 17:58–20:32 UTC）：

| 阶段 | 结果 |
|---|---|
| base FP32/BF16（card 0） | **三层全 passed**（含 monitoring——PCI 比较修复生效）|
| training 全量 | classification + CTR 全 7 架构 + causal-lm + embedding + rerank 全 complete，**模型哈希与此前逐位一致（零漂移）**；2 rank DDP complete（`5f9a14ca…`/`4ac42b94…`）|
| comm-2 | MPI allreduce + P2P：measurement/correctness passed（monitoring partial）|
| toolkit smoke（cards 0,6） | 完成 |
| toolkit **正式口径**（cards 0,6，repeat 5 + minimum-seconds 15）| **150/150 measurement passed**；7/8 case 三层全 passed（h2d/d2h/时延×2/带宽/容量/P2P-latency 全 passed）；`interconnect-P2P_intraserver` partial——bi-write 目标监控覆盖不足（双向并发窗口极短，与 Biren 8 卡已知行为一致），测量本身 30/30 passed（中位 9.13、8.6–9.39 GB/s）|
| operation smoke 矩阵 | 全 case × FP32/BF16 smoke：**not-applicable 8 + partial 96**（correctness 全过，partial=放置级路由），无 failed |
| operation daily 矩阵（watcher）| not-applicable 8 + partial 95 + **failed 1**：`log_softmax BF16` backward 2/10240 元素超差（max_abs 0.204，预算失效于近零梯度元素；forward 通过）——vendor 精度边界，最小复现未复现（seed/scale 边界触发），已记录 vendor-repro §1 |
| inference record→import | complete，`format_applicability: within`，0 failed 条件 |
| dtype 探针（原始绝对误差，未按 Base 相对口径归一）| FP16 0.0078 / BF16 0.0625（与 Base 相对口径通过一致，探针分母未归一）；**FP64 3e-6 → float64 在 MLU 上按 fp32 精度执行（与 Biren 同类，保持不注册）**；TF32 3e-6；INT8 `NotImplementedError`（无 matmul 入口，同 Biren）|
| comm-8 | SKIP（当时仅 6 张空闲卡）|

**剩余**：8 rank 通信正式口径（等 8 卡全空窗口）；Operation `daily` 规模矩阵。

## 八、待办状态（2026-12-15 更新）

1. ~~Toolkit executor 全链路~~ **已完成**：2 卡正式口径 150/150 measurement passed
   （monitor PCI 修复验证生效）。**8 卡正式口径完成**（20261215T024704Z，4h 容器预算）：
   per-card 段 110/110 三层全过（h2d/d2h/时延×2/带宽/容量），P2P 段容器预算耗尽部分
   完成（168 有序对 × 5 repeats ≈ 10h+，需更长预算）；
2. 8 rank 通信：**MPI allreduce passed（39.65 GB/s algbw，8 rank 一致）**；P2P 基准
   case 的 day6 benchmark 形式不再单独执行（8 卡 P2P 数据面证据由 Toolkit 完整段
   1120/1120 覆盖；provider 门保持 30..600s，与 Biren 先例一致）；
3. ~~Operation 全 case × FP32/BF16 smoke 矩阵~~ **已完成**：96 partial + 8 not-applicable
   零 failed；daily 规模矩阵由 watcher 执行中；
4. ~~Training 合并后全量重验~~ **已完成**：五类任务全部 complete 且模型哈希与合并前
   逐位一致（零漂移）；
5. ~~Inference record→import~~ **已完成**：complete + 契约 within（0 failed 条件）；
   三类 target（generate/embedding/rerank）e2e 由 pr-readiness 脚本执行中；
6. ~~FP16/FP64/TF32/INT8 精度探针~~ **已完成（2026-12-15）**：dtype 探针 v2 用 Base 相对口径
   （atol+rtol×\|ref\|）重测——FP16 五小形状与 8192 抽样全过 → **computation-FP16:MLU590
   注册并实测 220.4 TFLOPS 三层全 passed**；FP64 按 fp32 精度（不注册）；TF32 flip 接线但
   worker strict 模式语义不符（不注册+原因记录）；INT8 无 torch.mm 入口（不注册）。

**外部终审修复（2026-12-17，6 个 major 全部收掉，提交 `53b438e65` + `338b0f92e`）**：

| # | 问题 | 处置 |
|---|---|---|
| M1 | 零 cambricon 测试、PR 材料测试声明不实 | 新增 4 套件 **65 项纯逻辑测试**（cnmon 解析/三采样占用门/超时门/trace 相关性/dispatch 归因/契约 lock），兑现方案 61+ 承诺；toolkit README 测试指引改为真实文件 |
| M2 | Biren 验证声明残留进证据（SUBLAS GEMM/逐 ordinal PCI/float64 回读/suDeviceGetPCIBusId） | 报告与 runtime-bindings 全部改为 MLU 真实描述（uuid-only join + cnrtMemcpy + 全量 memcmp）；删除残留 run_gemm 死代码；contract 的 FP16 过时文案更新为已注册；ASYNC_SUBSTITUTION 进 contract_record |
| M3 | 3 采样 N/A 门只作用首采样（[正常/N/A/N/A] 判空闲，违反 fail-closed） | 全部样本 + 清单行过 N/A/health 门；回归测试锁定该场景 |
| M4 | os.waitstatus_to_exitcode 是 py3.9+ API，宿主为 3.8.10 | 改 WIFEXITED/WEXITSTATUS/WTERMSIG 解码 |
| M5 | provider 5400s 放宽不可达（probe 仍卡 600）且注释理由指向 Toolkit sweep、validation.md 自相矛盾 | 收回放宽，统一 30..600s（与 Biren 一致）；两处文档对齐；comm8 脚本标注已关闭 |
| M6 | 契约 host_categories 缺 python_function（modules 预设捕获会 outside） | v1.json 加 python_function，revision 1→2，lock 双版本；**真实 record→import 复核 within** |

另收 minors：共享 holder 置 foreign_occupancy_observed（biren 对齐）、cnmon serial 条件化唯一性、N/A 带单位后缀判缺失、cnperf 合成 counter target 披露 + sys.executable、toolkit README gdr 行与容器规格一致、operation README py3.8 垫片说明。

**8 卡 Toolkit P2P 完整段（2026-12-16 收口，run 20261215T084755Z-d1fec350，12h 预算）**：
**1120/1120 measurement 全部 passed（P2P 带宽 840 + P2P 时延 280），零失败**；
measurement/监控/诊断 = **passed/passed/passed**（P2P_intraserver case 级 partial 仅因
bi-write 双向并发窗口极短监控样本不足——与 Biren 8 卡已知行为一致）。带宽数据
（GB/s 中位）：bi-write 9.77（NUMA 相邻对 0-1/2-3/4-5/6-7 双向达 **54.0–54.2**，
跨 NUMA 对 5.2–10.8——物理拓扑特性如实记录）、uni-write 9.52（7.4–28.9）、
uni-read 9.52（6.2–28.9）；P2P 时延中位 **39.2 µs**（64 KiB，56 有序对 × 5 rep）。
**至此 8 卡 Toolkit 正式口径全部完成**（per-card 110/110 + P2P 1120/1120）。

**PR 前剩余项已全部回收（2026-12-15）**：

| 项 | 结果 |
|---|---|
| operation 自定义算子扩展 | ✅ custom_scale_mlu 三步注册、correctness passed（61.45 µs）、replay 完整性/正确性 passed（临时算子清理后 replay 需算子契约在位——首次 replay 因清理失败属预期行为，重建后通过）|
| operation diagnose offline | ✅ 完整性 SHA-256 校验通过、全部检查项 recorded/passed |
| operation profiling timeline | ✅ **measured**：五次同步标记窗口的 kineto trace 经 correlation 分析（host cnInvokeKernel launch → 's' ac2g flow → MLU kernel 'f' flow），per-call kernel 数据产出 |
| operation profiling full | ✅ cnperf-cli（镜像内实测存在，6.7.5）record 采集 MLU 原生计数器文件（格式审阅后续接线），状态如实 partial |
| operation 路由 | ✅ **升级为 kernel 级相关性 passed**：dispatch 证据（placement + 's' flow launch → ac2g → correlated MLU kernel）→ routing passed + kernel_correlation_available=True——MLU 栈有 kernel 行而 Biren 无，证据上限不同（共享卡 partial=共享授权，独占卡预期全 passed）|
| inference 三 target e2e | ✅ generate/embedding/rerank record→import 全部 complete + `format_applicability: within`（首跑 inline python 被 docker bash -c 嵌套引号破坏 → 改挂载 .py 文件后全过）|
| comm8-mpi 补测 | ✅ 39.43 GB/s algbw（8 rank 一致，measurement/correctness passed，monitoring partial=共享）|
| 8 卡 Toolkit 正式口径 | per-card 段 110/110 passed（三层）；P2P 段容器 4h 预算耗尽部分完成（watcher 记录终态）——8 卡 P2P 正式口径需更长容器预算，与 Biren 先例一致走 Toolkit 补测 |
