# 壁仞 BR166 Base 适配验证记录

日期：2026-12-01。主机：BR_0（8 × Biren166M，驱动 1.12.0，Ubuntu 22.04）。
镜像：`biren-kernel-dev:torch-2.8.0-sdk-1.12.0.2-20261104`（`sha256:23f48926…`）。
范围：Base Benchmark 的身份预检查与 `computation-FP32:BR166` / `computation-BF16:BR166`；
Toolkit/Operation/Inference/Training 未纳入。运行栈保持 `candidate / validated:false`。

## 一、环境与身份事实（2026-12-01）

- `brsmi gpu --query-gpu=...` 提供与 nvidia-smi 同形的 CSV：index/name/uuid/serial/pci.bus_id/
  driver_version/memory.total/memory.used/utilization.gpu/temperature.gpu/power.usage/power.limit/
  clock.spc/clock.mem。UUID 形如 `AP0H4308011`/`RX000312074`，非 GPU- 前缀。
- 设备节点：`/dev/biren/card_0..7`（字符设备 508:N，minor=卡序号），`/dev/biren-m`（507,0）。
- torch.supa 无框架设备 UUID 属性；身份由 pybrml `brmlDeviceGetUUID` 读回，且 brml 与 supa
  枚举顺序一致（逐卡分配归属实验：1 GiB 在 supa:0 分配只抬高最低挂载卡的 memory.used）。
- **card_3 异常**：全部遥测字段为 N/A；单卡挂载时 torch.supa 报 `no device` 并崩溃。列为坏卡，
  预检拒绝。
- 镜像入口机制：torch-br 在 import 时注册 SUPA PrivateUse1 后端；`python3 -S` 下必须先
  `import torch_br` 再 `import torch`，否则 `torch.supa` 不存在。
- `brsw_set_env.sh` 在 `set -u` 下引用未定义变量（C_INCLUDE_PATH 等）并终止外层 shell；
  bootstrap 以 `set +u` 包住 source。

## 二、精度能力探针（worker 原样输入语义）

五个契约小案例（含 worker 的 `/sqrt(inner)` 输入缩放、16×16 恒等构造与 2×1024 边界构造）
加 8192 测量形状的固定行列叉积抽样：

| 精度 | 结果 | 代表数值 |
|---|---|---|
| FP32 | 5/5 + 8K 抽样全过 | 8192 抽样 max_abs 7.47e-05；五个小案例全部通过 1e-4 预算 |
| BF16 | 5/5 + 8K 抽样全过 | 8192 抽样 max_abs 6.52e-03（预算 8e-3） |
| FP16 | 不可用 | 任意形状 mm/linear/bmm 在 SUDNN 段错误：`Failed to finalize sudnn op descriptor … Sudnn Error` |
| FP64 | 不可用 | 恒等校验误差 6.08e-05，1e-12 契约 4/5 失败；误差与 FP32 逐位相同 |
| TF32 | 不可用 | `allow_tf32` off/on 的 512³ GEMM 误差同为 2.7389e-03，结果不变 |
| INT8 | torch 层不可用（库层支持） | `torch.mm` int8 SUDNN 段错误；`aten::_int_mm` 触发 `to_cpu_fallback` CPU 警告；但 SuBlas 官方 Supported List 含 `S8,S8,BF16,COMPUTE_32F`（见二·补二） |

早先一次探针未复刻 worker 的输入缩放，曾得出 FP32/BF16 超差的错误结论；按 worker 语义重测
后两者全部通过。该错误结论保留在此作为方法学记录，不进入注册依据。

计时（8192³，卡空闲时）：FP32 25.1 ms/次（43.8 TFLOPS），BF16 15.6 ms/次（70.3 TFLOPS）；
设备利用率实测 93%（brsmi 采样），CPU 基线仅 0.29 TFLOPS，确认 GEMM 在设备上执行。

## 二·补、健康卡复核（2026-12-01，回应"是否是坏卡导致"）

早期能力探针多在 card_1+card_2 双卡挂载的 `supa:0`（card_1）上执行，需排除卡级原因。
在 **card_2（与 FP32/BF16 benchmark 通过同一张卡）单卡**上重测四项，并在 card_6 交叉：

| 问题 | card_2 单卡结果 | card_6 交叉 | 结论 |
|---|---|---|---|
| FP16 mm 8192/256 | SUDNN ErrorCode 11 → abort | 同错误 | 栈缺陷，非卡 |
| FP64 五小案例 | 4/5 失败（误差 5.7e-05 量级，同 FP32） | — | 栈把 fp64 降为 fp32 |
| TF32 off/on | 4096³ 输出逐位相同（误差同为 8.47e-03） | — | flag 未接线 |
| INT8 `_int_mm` | 明确 to_cpu_fallback CPU 警告 | — | torch 层无入口；SuBlas 支持 S8,S8,BF16 |
| INT8 `torch.mm` | SUDNN ErrorCode 11 → abort | — | 同 FP16；桥接缺失 |

card_2 上同一容器内 FP32/BF16 GEMM 正常（43.89/72.15 TFLOPS、利用率 93%），说明卡本身健康；
四项缺陷在三张卡上一致复现，属 torch-br 1.8.7.20800 + SUBlas/SUDNN 1.12 栈的 dtype 路径缺失，
以及 SUDNN 建图失败时进程 abort 而非抛出可捕获异常。唯一确认坏卡为 card_3（遥测 N/A、no device），
未用于任何测量。

## 二·补二、栈层官方错误原文（2026-12-01，解决方式核查）

两个镜像（11-04 的 SDK 1.12.0.2.rc1 与 11-22 的 SDK 1.10.0.0.lkg）与三张卡上一致复现，
错误由厂商库直接给出：

- FP16：`[SUDNN] STATUS_NOT_SUPPORTED; Reason: For br10x, matmul input0 only support bf16 or fp32
  or s8 or u8 now!, br11x support fp16 additionally! input_tensor datatype: fp16` ——
  **BR166 属于 br10x 家族，硬件路径不支持 fp16 matmul**；fp16 要 br11x。SUDNN 返回该错误后
  torch-br 直接 abort（SIGSEGV），未抛可捕获异常。
- FP64：开启 SuBlas 后端（`BRTB_ENABLE_SUBLAS_API=1`）后错误为
  `sublasLtMatmul only support bf16 or fp32 now`；默认 SUDNN 路径返回 fp32 精度结果。
- INT8：`torch.mm` int8 在 SUDNN 建图阶段 abort；`aten::_int_mm` 明确 `to_cpu_fallback`。
  但 SUDNN 的 br10x 能力表 **支持 s8/u8**，SuBlas 亦注明支持 BF16 与 S8 ——
  **INT8 属 torch-br 算子桥接缺陷，硬件支持，可由厂商修复后注册**。
- TF32：BR10x 无 TF32 执行路径（该概念来自 NVIDIA），`allow_tf32` 未接线；不是缺陷而是平台差异。

对照：同一容器内纯 CPU torch 的 fp16/fp64/int8 matmul 全部正常，证明问题不在 PyTorch 本体；
`torch_br._C._supa_is_bf16_supported()` 为 True，与 BR10x 能力表一致。

**SuBlas Supported List（库自身打印，2026-12-01）**：`BF16,BF16,BF16` / `BF16,BF16,FP32` /
`FP32,FP32,FP32(COMPUTE_32F_FAST_TF32P)` / `FP32,FP32,FP32` / `BF16,S8,BF16` /
**`S8,S8,BF16,COMPUTE_32F`**；`libsublas.so` 内含 `S8orBF16_S8orBF16_BF16orFP32` kernel。
用 ctypes 直接调用 `sublasLtMatmul` 的能力探测中 handle/descriptor/转置属性创建均返回 0，
最终调用因布局参数仍为 `SUBLAS_STATUS_INVALID_VALUE`；该 C-API 桥接不属于 Base 标准执行协议，
不进入生产路径，仅作为“硬件/库支持 int8”的证据。

**可解决性结论**：fp16/fp64 需要换 br11x 硬件或等厂商扩展 matmul dtype，软件侧无解；
INT8 有明确解决路径（厂商修 torch-br 桥接）；abort 式错误处理应改为可捕获异常。

## 三、生命周期实跑（card_2）

| 步骤 | 结果 | 证据 |
|---|---|---|
| dry-run（静态计划） | passed | `static-plan.json` |
| standalone preflight | passed | `biren-preflight-20261201T115131Z` |
| FP32 benchmark | passed | `biren-fp32-card2-20261201T114938Z`：43.89 TFLOPS，720 次迭代 18.04 s |
| BF16 benchmark | passed | `biren-bf16-card2-20261201T115037Z`：72.15 TFLOPS，1200 次迭代 18.29 s |
| 正确性 | passed | 五小案例 + 测量形状抽样，FP32 atol/rtol=1e-4、BF16=8e-3 |
| 设备绑定 | passed | card_2 ↔ supa:0 ↔ UUID `RX000312074` ↔ PCI `00000000:63:00.0`，宿主与容器节点一致 |
| 节点监控 | passed | 每目标 18 个有效样本；brsmi CSV 采集，无 N/A 注入 |
| 清理与租约 | passed | cleanup/postflight passed，lease_released=true |
| 报告重建 | passed | `base/run.py report` 两次重建 passed |

## 四、失败过程与修复（保留原样）

同日实跑按顺序遇到并修复，全部保留为方法学记录：

1. 首跑 host-preflight 拒绝：`invalid utilization.gpu value: 'N/A'` → 认领 card_3 坏卡；解析改为
   可空字段保留 None，N/A 利用率按占用未知处理。
2. card_2 选卡后 `device minor must equal the card index` → parse_query 未设置 device_minor。
3. `an integer is required` → `stat.S_ISCHR(Path(...).lstat())` 漏 `.st_mode`（preflight 与
   container_probe 两处）。
4. `git: not a git repository` → 部署副本补本地快照提交（记录基准 `4a76d7790`）。
5. `container isolation policy drift` → 容器改为 `--network=none` 并显式加入参数。
6. 容器 0.28 s 静默退出 → `set -u` 下 `source brsw_set_env.sh` 自终止；bootstrap 以 `set +u` 规避。
7. `module 'torch' has no attribute 'supa'` → `-S` 下先 `import torch_br`。
8. `FP32 requires native XPYTORCH and CPU Gloo` → 共享契约扩展实现白名单，新增 `native-supa`。
9. `FP32 tolerance must be finite…` → YAML `1e-4` 被解析为字符串，改为 `0.0001`/`0.008`。
10. 首次成功：FP32 passed。

## 五、Toolkit 实测（2026-12-02，card_1）

实现：`base/toolkits/_common/biren/BR166/`（contract/evidence/suapi/measure_child/
evidence_runner/report）+ `base/executors/biren_toolkit.py`，8 个数据面/容量 Case，
隔离子进程 ctypes 直调 `libsupa-runtime`/`libsublas`，容量走容器内 `pybrml`，
身份门三层（宿主 brsmi UUID/PCI/minor → 挂载节点 → 子进程 `suDeviceGetPCIBusId`
+ `pybrml` 驱动序 UUID 对账）。

- 容量单卡全生命周期：`20261201T185740Z-89036e9d` passed（测量/监控/诊断三层
  全 passed；pybrml Total 65024 MiB 与 brsmi 一致；首次实现的 bytes→MiB 换算
  缺失已修）。
- 单卡 smoke 全量：`20261201T190335Z-1a52b44b` 测量层 6/6 Case passed——
  pageable H2D 2.7–7.2 GB/s、D2H 2.8–7.0 GB/s（64 MiB，含整包 memcmp 校验）、
  时延扫点 512 B–1 MiB 正常（~7–9 µs@512B）、D2D runtime memcpy 63–70 GB/s、
  Scopy 抽查校验通过；P2P 两 Case 单卡无点，按 resource-blocked 如实记录；
  监控层 partial（smoke 窗口短于 10 样本下限）。双卡全量已补（见下）。

**8 卡全量正式口径（2026-12-07/08，run `20261207T110037Z-96dd48be`，1230 目标）**：
传输/带宽/容量类按用户要求改为**只测首卡**（`case_points` 对数据搬运类取
首个选中卡；P2P 保持 8 卡全部有序对）。结果：6 个单卡 case 全部 passed；
**P2P 带宽 825/840 passed、P2P 时延 261/280 passed**——34 个失败目标全部是
环境瞬态（同一卡对多数重复 passed、失败 rep 为 `suErrorNoDevice` 驱动掉线
或瞬时 `peer access unavailable`，如 7→1 的 5 个 rep 集中在卡掉线时段），
非拓扑缺陷、非代码错误，失败证据原样保留。

**拓扑三档数据（8 卡，passed 重复的中位数）**：组内 / 对角直连 / 跨组
三条路径的**带宽几乎相同**——uni-write 4.08/4.01/4.01 GB/s、uni-read
29.54/29.53/29.46 GB/s。说明驱动的 peer-copy 路径（suMemcpyPeerAsync）
不区分 BRLINK 直连与主机桥，统一走同一条驱动实现；BRLINK 拓扑差异未体现
在该 API 的带宽上（如需拓扑敏感数据需用其他传输路径，记录为观察项）。

**审计中发现并修复的 bug**：`metric_from_record` 未处理 P2P 带宽模式，
把 uni-write/uni-read/bi-write 的指标错标为 `latency/ns`（tool_record 里的
GB/s 数据本身正确）。已修复（`aadb4b55a`）；对已完成 run 的派生层重算
（2332 个指标行单位修正，原始 samples/tool_record 未动）并重生成报告。
该 run 的 summary 因 P2P 失败点为 failed（measurement failed），符合门禁语义。

**双卡全量正式口径（repeat 5 + minimum-seconds 15 + 同窗监控）**：

- `20261203T000248Z-025e9a16`（cards 0+1，2026-12-03，~2.6 h）：
  7/8 Case 通过——P2P 双向全量 **30 目标 0 错误**（双向使能修复在全量尺度生效）：
  uni-write 4.1/3.6、uni-read 29.6/29.6、bi-write 8.2/8.1 GB/s（5 重复几乎无散布）；
  P2P 时延三层全 passed（25.4–26.1 µs 双向，64 KiB）；全部 H2D/D2H/时延/容量 passed。
  唯一 failed：main_memory-bandwidth 的 d2d-scopy 路径（10/20 目标 rc=719 启动失败，
  跑至 2.6 小时处）。
- **Scopy 路径排除（厂商缺陷，三形态证据）**：同一入口在隔离 smoke 通过、在长跑中
  依次呈现 ①rc=719 快速失败 ②静默驱动挂死 ③kill -9 杀不死的 99% CPU 自旋
  （卡死驱动上下文，card_0 被钉住直至租户周期恢复）。已从合同排除
  （runtime-copy 1×载荷保留），详见 contract excluded_capabilities。
- **带宽 Case 补跑**（`20261203T064754Z-28bd0366`，card_1，runtime 路径）：
  **case passed，测量/监控/诊断三层全 passed**，runtime-copy **62.9–63.0 GB/s**
  五连稳（512 MiB × 25 样本 × 5 重复）；run 级 postflight 因瞬时遥测 N/A 失败
  （与测量无关，原样记录）。
- **计算精度全部不注册（新增证据）**：ctypes 直调 `sublasGemmEx` FP32 rc=0 但
  256³ 输出错误（对照 float64 参考最大误差 34.2，65276/65536 元素超差；仅第 0 列
  正确；2..256 扫点误差 0.94→34.2 逐位确定；同一输入 `torch.mm` 最大误差 5e-4）；
  非方阵 ld 校验自相矛盾（lda=k 拒、(m,n,m) 收、(m,n,n) 拒）；2×2 恰好正确。
  "静默错误仍计时"比没有 Case 更糟，计算 Case 全部移入 excluded_capabilities，
  合同形状保留待厂商修复，见[复现包 §3b](vendor-repro-20261201.md)。

## 六、Operation 实测（2026-12-02，card_1）

实现：`operation/vendors/biren/`（adapter/bootstrap/host/dispatch/routing/
profiling/execution + profile `torch280-brn`），复用 Base 锁定镜像，
torch-br PrivateUse1 `torch.supa`，无 FlagGems（镜像未提供，flaggems 组合按
dependency-blocked 记录）。路由证据为放置级：TorchFunctionMode 通透捕获记录 torch-API 调用与设备 +
CPU 回退检测（不触碰 dispatch/autograd）；torch-br 无 kineto 设备事件，不做
kernel 关联，路由最高 partial，`--profiling` 返回 not-supported（不伪造计数器）。

- `abs/FP32` 全链路：reference/probe/measure/memory 全部 correctness passed
  （max err 0.0），中位 44.7 µs，allocator 内存 measured，
  phase-consistency passed，最终 partial（routing 边界）——即当前栈的预期终态。
- `mm/BF16` passed（中位 ~91 µs，partial/routing）。
- `mm/FP16` probe 阶段复现 SUDNN `br10x` 错误后 abort（与 Base 边界一致，
  阻断级失败，原样保留）。
- `mm/FP32` failed correctness：128³ 对照 float64 最大误差 1.31e-3、911/16384
  超 1e-5/1e-4 容差；k=32/64 分别 6.4e-4/8.7e-4，误差随 k 增大且与
  `allow_tf32` 翻转无关（逐位相同）→ SUDNN fp32 matmul 的实际累加精度低于
  本机 fp32 期望。mm/addmm/bmm 的 FP32 组合据此如实 failed；Base 8192 合同
  因输入 `/sqrt(k)` 缩放、绝对误差缩小而仍能通过。请厂商确认（复现包 §4）。
  - **51 算子 × {FP32, BF16} 逐 case smoke 矩阵已完成**（catalog 共 51 个 case；
  每 case 独立 run，避免厂商崩溃殃及后续 case；原始目录 `operation/result/matrix-fp32b`
  与 `matrix-bf16`，dispatch 修复后的复跑目录 `matrix-fix`；occupancy 撞车的中间目录
  `matrix-fp32` 与首轮 `operation-80465cfccc8c` 原样保留，不做结果改写）。
  最终状态（跨目录 best-of，occupancy 失败不计）：
  - **FP32：39 partial + 9 failed + 4 not-applicable**（bitwise×3 与 all 的 FP32 组合
    目录不适用）；partial 项全部 correctness 双相通过，中位 43–480 µs（激活类
    sigmoid/silu/tanh/relu 395–480 µs，逐元素类 43–122 µs）。
  - **BF16：43 partial + 5 failed + 4 not-applicable**；mm/addmm/bmm/linear BF16 全部
    correctness 通过（中位 92/398/177/111 µs）。
  - **dispatch 捕获方式修复（非厂商问题，2026-12-02）**：最初的 TorchDispatchMode
    捕获（自 PPU 移植）在本栈不穿透——模式内执行目标时 autograd 图被旁路，输出
    `requires_grad=False`，softmax/log_softmax/CE 的 probe 与 BF16 native_group_norm
    因此误报失败；脆弱内核在模式调用路径下也曾 abort。改为 torch.overrides 的
    TorchFunctionMode 通透捕获（记录 torch-API 调用与设备，不触碰 dispatch/autograd）
    后复跑：上述 7 项全部转为 partial 且 correctness 双相通过（softmax 432/450 µs、
    log_softmax 429/449 µs、CE 646/762 µs、native_group_norm BF16 659 µs）。
  - 剩余 FP32 failed 9 项（全部厂商侧）：①mm/addmm/bmm/linear correctness
    （SUDNN fp32 累加精度，见上）；②native_group_norm FP32（4D kernel 干净环境
    也崩：`strides() called on an undefined Tensor`，厂商提示
    `BRTB_ENABLE_SUPA_FALLBACK=1` CPU 回退，不采用）；③abort 类 4 项
    （dropout/native_dropout/layer_norm/mv，`BR TORCH INTERNAL`/`SUPA`，无模式
    的干净复现同样崩，属内核缺陷而非捕获方式）。
  - BF16 failed 5 项：abort 类 4 项（同上）+ rsqrt BF16 correctness（max_abs 83.3、
    14735/16384 超 2e-2/8e-2 容差——厂商 bf16 rsqrt 近似精度，FP32 同 case 通过；
    交算子团队确认）。
  - 全部失败原样保留目录、stdout/stderr 与 result.json；occupancy 失败不算数，
    自动补跑到齐。
- 宿主身份检查要求可读全部 /proc 句柄（共享宿主上以 sudo 运行规划进程；
  权限不足时按 fail-closed 拒绝，不把不可读占用当空闲）。

## 七·补、Training v2 与 Inference 适配（2026-12-02/03）

### Training v2（training/run.py → flagprof.training）

适配面（非厂商公共代码，两处小改 + 一处新增）：
- `engine.synchronize`：私有后端设备类型经 `torch.<type>.synchronize` 解析
  （torch_br 注册后设备类型为 supa）；
- `engine.ensure_backend` + `__main__.execute`：训练入口在解析设备串前按
  前缀导入厂商后端模块（supa→torch_br；设备串在 rename 前不可解析，这是
  首跑报 `Expected ... privateuseone device type ... : supa` 的根因）。

实测（card_0，镜像内 torch 2.8.0+cpu + torch_br 1.8.7.20800）：

| CTR 架构 | 结果 | 备注 |
|---|---|---|
| widedeep | complete（3 步） | training-result.json 协议字段完整（oracle id/sha256 链/observed numerics）|
| din | complete | 同上 |
| deepfm | complete | 同上 |
| lightgcn | complete | 同上 |
| dlrm / sasrec / bst | failed | SUDNN `Failed to finalize sudnn op descriptor, ErrorCode: 5`（厂商建图缺口，原样保留）|

- **多卡 DDP 走 sccl（2026-12-07 已打通）**：早先 gloo 配置报 `No backend type
  associated with device type supa`，正确后端是 torch_br 注册的 `sccl`
  （ProcessGroupSCCL）；混合后端 `cpu:gloo,supa:sccl` 下 2 rank CTR DDP 训练
  全步 complete（见七·补二）。FSDP 未在壁仞实测，机制同上（依赖 ProcessGroup）。

**8 rank 集合通信与 8 卡 DDP（2026-12-08）**：`interconnect-MPI_intraserver:BR166`
8 rank 正式窗口（ITERS=50000，~15 s）**三层全 passed**，8 个 rank 完全一致：
**algbw 9.1 GB/s、busbw 15.92 GB/s**；`torchrun --nproc_per_node=8` 的
CTR DDP（sccl 混合后端）**8 rank 全部 complete、各产出模型哈希**。BR166 的
BRLINK 拓扑（两组四卡全互连 + 4 对角直连）在 sccl 下可用，ring 覆盖全 8 卡。

**训练任务类型逐类型审计（2026-12-08，5 类全覆盖）**：
- classification ✅ complete（card_1，无需模型）；
- CTR widedeep/din/deepfm/lightgcn ✅ complete（上表）；
- **CTR dlrm/sasrec/bst ✗ SUDNN ErrorCode 5**：`bmm(stacked, stacked.transpose(1,2))`
  等特定 shape/layout 的 SUDNN plan builder 失败；同框架代码在 P800 上全部通过
  → 排除框架/接口问题，厂商 SUDNN 建图覆盖缺口；
- **embedding ✗ MemHandlingImpl.cpp:79**：bge-small-zh-v1.5 loss 中
  `anchor @ candidates.t()`（4×768 fp32，transformer 前向输出跨 UMA 池）触发
  `SimplyMemCpyAsync do not support coping from different mem_arch`；
  隔离实验证明 8×64 小 matmul fwd+bwd 正常（非接口误用）、`.t().contiguous()`
  预连续化不能绕过（错误在 torch_br 内部 autograd 保存路径）、cards 0/1/3 均复现；
- **rerank ✗ SUDNN ErrorCode 5（backward）**：Qwen3-Reranker-0.6B 前向正常，
  MatmulBackward0 触发建图失败；与 dlrm 同类（SUDNN backward plan 覆盖缺口）；
- **causal-lm ✗ 初始化 abort/段错误**：Qwen2.5-0.5B 加载后 torch_br 初始化
  "no device"（SUPAFunctions.cpp:84）abort、重试段错误；同 Operation 的
  abort 类（厂商初始化不稳定）。

**训练任务类型覆盖（2026-12-08，逐类型实测）**：
- classification ✅ complete（card_1，无需模型）；
- CTR：widedeep/din/deepfm/lightgcn ✅ complete（上表）；dlrm/sasrec/bst ✗
  SUDNN ErrorCode 5（厂商建图缺口）；
- causal-lm（Qwen2.5-0.5B）✗ torch_br 初始化 "no device" abort、重试段错误
  （厂商初始化不稳定，同 Operation 的 abort 类）；
- embedding（bge-small-zh-v1.5）✗ `MemHandlingImpl.cpp:79 SimplyMemCpyAsync
  do not support coping from different mem_arch`（转置操作数拷贝，厂商侧）；
- rerank（Qwen3-Reranker-0.6B + causal_yesno 包）✗ SUDNN ErrorCode 5
  （backward 建图，同 dlrm 类）。
- **根因深挖（2026-12-08）**：embedding loss 的最小复现确认——失败在 torch_br
  matmul 前端 autograd 保存路径（UpdateSavedTensorWithAfterMathTensor →
  MemHandlingImpl.cpp:79），操作数来自 transformer 前向、位于双 die 不同 UMA 池；
  8×64 隔离 matmul 正常（非接口误用）、`.t().contiguous()` 预连续化不能绕过、
  cards 0/1/3 均复现。修复需厂商改 MemHandling（复现包 §4b）。
- 单卡训练可用性本身已由 e2e 证明（Linear+backward+SGD、CTR 四架构、
  checkpoint/协议记录全链路）。

### Inference（flagprof vendor + 模型 e2e）

适配面（`inference/flagprof/vendors/biren/`，12 文件）：execution（supa:N 绑定）、
telemetry（brsmi CSV + pybrml 驱动序 UUID；容器内无 brsmi 时按标准降级语义
报 unavailable，监控回落 host/procfs）、session（CPU+PrivateUse1 activity，
显式记录捕获限制）、format/contracts（v1 合同，与 PPU 同修订）、
rules/memory/disposition/evidence/importer（瘦复用共享 kineto 语法层）。
registry + CLI choices 已接线（vendor + telemetry.biren）。

实测：
- **模型 e2e**：Qwen2.5-0.5B-Instruct（hf-mirror 下载 954 MB）在 supa:0 上
  transformers 生成 16 token 连贯中文（fp32/eager attention，首跑 40.5 s 含
  JIT）——模型推理在壁仞上可用。
- **kineto 探针**：SUPTI 1.10.0 可加载、PrivateUse1 activity 可开，但 trace
  仅 CPU op + Runtime + ac2g 流行，**设备内核行零**——与 Operation 的路由
  边界同源。session.validate 显式记录该捕获限制，不伪造设备证据。
- 遥测：容器内无 brsmi（镜像带 SDK 不带驱动工具）时按设计报 unavailable
  降级 host 采样。宿主侧可通过 [遥测检查](../../inference/docs/monitoring.md) 核对实际卡片清单。
- **record → import 全管道打通**（2026-12-03，Qwen2.5-0.5B）：record --preset
  perf 完成捕获（目标 rc=0，封存 207,939 条源记录 + 45.5MB vendor_raw）；
  `flagprof import` 完成入 run（ledger 27MB CPU 行、**native.jsonl 0 字节**、
  证据门接受 "Biren exporter 2.8.0+cpu"）。过程中修掉我方三处适配缺口：
  initialize 未引 torch_br（FLAGPROF_DEVICE 解析前需 rename）、缺
  analysis.py/native_rules.py（importer 的 vendor 模块解析面）、session.py
  的 Any 标注未导入。设备侧证据保持诚实空缺，待厂商 kineto 补齐。
- **CLI 全路径审计（2026-12-08）**：dry-run 矩阵（FP32/BF16、perf/timeline/full、
  execution docker/local、oplib both）全部 rc=0；`--oplib both` 的 flaggems
  侧清晰报 `No module named 'flag_gems'`（dependency-blocked）；共享模式
  `--allow-shared-device` 实测通过（修掉 host.py 静默忽略的适配缺口）；
- **diagnose/replay**（2026-12-08）：offline + replay 全链路通过（自定义算子
  custom_scale_abs 实测）；修复 adapter 对 diagnose args 的误拒（无
  runtime_profile 属性时不校验）；修复报告 replay 命令模板（Biren 曾误加
  `--allow-privileged-root`，改走共享旗标分支）；
- **windowed 捕获（2026-12-08）**：torchrun windowed 模式采集到 213K CPU
  事件（cpu_op/Runtime/ac2g）但窗口验证报 `empty_device_track` +
  `incomplete_step_window`——与 final 模式的 kineto 边界一致，非新缺陷；
  final 模式（perf preset）不受影响。
- **契约身份修正（2026-12-12，审查人发现）**：`contracts/v1.json` 曾逐字节
  复制自平头哥契约（硬件条件 PPU-ZW810E/驱动 1.5.1、collector 2.10.0、证据
  引用 validation:PPU-INF）。已建壁仞独立契约：`hardware.model Biren166M`、
  `collector 2.8.0+cpu`、revision 1（自有）；删除壁仞身份无法产出的
  `hardware.driver` 条件（缺口记入 `conditional_dependencies`）；
  `taxonomy_entries` 清空并把 kernel/gpu_memcpy/gpu_memset 列为 unobserved
  （实采 trace 无设备内核行）；`revisions.lock.json` 重新钉壁仞 revision 1
  的 sha256。真实封存捕获复导验证：5 个身份条件中 model/collector.name/
  collector.version/exporter.schema_version 全 pass，record_shapes 为
  unknown（trace 不带该旗标，如实标注）；`format_applicability: outside`
  由 `device_complete_track=false`（无设备事件，平台固有）导致，与契约
  身份无关，import 结果 status=complete。
- **embedding / rerank target e2e 全过**（2026-12-03，card_1）：
  - embedding：bge-small-zh-v1.5 + cls pooling，record --preset perf-lite
    **rc=0**（27.6s 全管道）；输出 shape [4,512] float32 向量、finite、
    sha256 落档；oracle_identity 完整（device supa:0、模型/输入 sha256）；
    稳态前向 17–21 ms（首次 13 s 含 JIT）。
  - rerank：Qwen3-Reranker-0.6B + causal_yesno 语义（yes/no token id
    2152/... 从 tokenizer 解析），包构建 rc=0（oracle_id `87bad9a9…`）、
    record **rc=0**（96 s）；输出 shape [2] 分数、finite、sha256；稳态
    前向 192–200 ms（首次 35.9 s 含 JIT）。
  - 过程中修掉我方两处 harness 缺口：target 子进程需在 `torch.device`
    解析前 import torch_br（加薄 wrapper，不改公共 target 脚本）、
    make_rerank_package 需 PYTHONPATH 指向 inference 根。
- **FlagGems 路径不可行（定论，2026-12-03/04，三层证据）**：
  ①BR_0 全部 23 个镜像（biren-kernel-dev 各版本、x-benchmark、smartinfer-vllm、
  pytorch 基础镜像等）逐个扫描 **均无 flag_gems**；
  ②pip 安装 flag-gems **5.0.2 成功**，但其后端注册表只有
  amd/ascend/cambricon/kunlunxin/metax/mthreads/nvidia/iluvatar/tsingmicro/
  enflame/hygon/aipu/arm/sunrise——**没有 biren/supa**，设备探测直接报
  `No device were detected on your machine`；
  ③ 镜像内 triton 3.6.0 只有 amd/nvidia 后端，壁仞无 triton supa 后端
  （SDK 的 `supy` 仅为驱动层 .so，非 triton 前端）——即使 FlagGems 补上
  壁仞后端，kernel 编译仍需 triton supa 后端。
  结论：Operation flaggems 维度与 Inference `--flaggems on` 在该栈不可用，
  解锁需要**双向补齐**（FlagGems 增加 biren 后端 + 壁仞提供 triton supa
  后端）；已列为厂商/社区方向性问询。

## 七·补二、集合通信：sccl 后端打通（2026-12-07，纠正 12-03 的错误结论）

**结论纠正**：12-03 的"libsuccl 不可用/无 ProcessGroup 后端"判断是**我们
的配置错误**——当时用 `gloo` 后端（不支持 supa 张量，报 "No backend type
associated with device type supa"），并直接用 ctypes 调 libsuccl 的 C API
（CommInitAll/CommInitRank 用法未成功）。实际上 **torch_br 在 import 时注册
了 `sccl`（ProcessGroupSCCL，devices supa+cpu）后端并 patch
torch.distributed**；正确配置是混合后端 `cpu:gloo,supa:sccl`。

实测（2026-12-07，服务混挂 cards 2/3 与空闲卡）：
- **2 rank 设备 allreduce**：数值精确（sum=3.0），algbw rank0 **12.24** /
  rank1 **12.45 GB/s**（1 MiB smoke 载荷），measurement passed；
- **2 rank P2P**：`dist.send/recv` 设备张量可用，单向 **1.73/1.67 GB/s**
  （1 MiB smoke）；
- **2 rank CTR DDP 训练**：rank-0/rank-1 全部 3 步 complete、各产出模型哈希；
  混合后端让 CPU 控制流量（DDP shape 校验 broadcast）走 gloo、设备集合通信
  走 sccl；
- 直接 ctypes 探针的失败保留原样（pipeline 用法未打通），但**集成路径已完全
  可用**；如需直接 C API 用法，交厂商问询（复现包 §5 已改写）。

## 六·补、算子模块全面审计（2026-12-08）

对 Operation 的适配做交付前审计（用户要求"没有错误和 bug"）：

**验证通过项**：
- CLI 全路径 dry-run：list（52 case）、run（FP32 smoke、mm BF16 both、profiling
  timeline/full、execution local）全部 rc=0；INT8 dtype 被 argparse 拒绝属全局
  catalog 设计（非 Biren 适配问题）；
- **自定义算子扩展路径实测**：自建 `custom_scale_abs`（fused |x|*2+1）——
  `benchmarks/<name>/main.py + case_config.yaml` 自动注册，correctness 双相
  passed（median 178 µs），验证后删除临时 case；
- diagnose offline + `--replay`：完整性校验通过、replay 正常执行；
- `--oplib both`：nativetorch partial / flaggems 清晰报 `No module named
  'flag_gems'`（dependency-blocked）；
- profiling timeline：`not-supported` + 原因（kineto 无设备事件），诚实降级；
- 51 算子矩阵复核：82 partial + 14 failed，median 43–735 µs，14 失败与厂商
  边界记录一致；1 个偶发（bmm BF16 memory 相看门狗超时）重跑 measured，非稳定 bug。

**审计中发现并修复的 4 个真 bug**（`ce778e804` + 前次 `aadb4b55a`）：
1. `--allow-shared-device` 被静默忽略（host.py 没有共享检查）→ 共享卡上
   "occupied" 失败。已实现 `inspect_shared_host`（记录持有者、临时授权占用、
   仅本次观察、资格 partial）；
2. diagnose/replay 的 args 无 runtime_profile 被 adapter 严格校验拒绝 →
   仅当属性存在时校验（adapter 已按源任务 profile 选择）；
3. 报告 replay 命令模板把 Biren 归入 Ascend 分支（加 `--allow-privileged-root`，
   Biren 会拒绝）→ 改走托管厂商分支（仅共享旗标）；
4. （Toolkit）P2P 带宽指标错标 latency/ns（`aadb4b55a`）。

**使用手册**：[operation-manual.md](operation-manual.md)（功能、用法、自定义算子
三步扩展、结果解读与已知边界）。

## 七、边界

- 性能结论为共享宿主上的单卡实测，不构成独占性能资格；同一卡其他租户的常驻显存会影响数字。
- 时间窗口只用单次运行 + 校准假设，未做五次独立重复（`qualification.py` 严格检查未执行）。
- Toolkit 已接入数据面/容量 8 项（2026-12-02）；计算精度全部不注册（SuBlas 入口缺陷）。
  `brsmi topo -m` 可给出 BR2/SYS 拓扑与每卡一张 zrdma 网卡，互联 case 仍待做。
- 多机与多卡集合通信未验证；双卡 P2P Toolkit Case 等双卡同时空闲窗口
  （2026-12-02 曾开窗一轮，因 P2P 使能与槽位匹配两个适配缺陷中止，已修复
  待重跑；断轮原样保留为 ...-broken-p2p-bug）。
- Training 单卡可用（CTR 4 架构 complete）；**多卡 DDP 已打通（sccl 混合后端，
  2 rank CTR complete）**；FSDP 未实测；dlrm/sasrec/bst 的 SUDNN 建图失败为
  厂商缺口。
- Inference 已适配到 vendor 执行/遥测/捕获声明层 + 模型 e2e；设备侧捕获
  证据待厂商 kineto 设备事件；完整 record 门禁在该栈只产出诚实空结果。
- Operation 路由证据为放置级（无 kineto 设备事件），性能资格保持 partial；
  FlagGems 路径未提供。
- INT8 保持不注册，等待厂商把 aten int8 matmul 桥接到 SuBlas 的 `S8,S8,BF16` 组合；
  修复后按预留合同（s8 输入、bf16 输出、CPU float64 参考、atol=0.02/rtol=8e-3）复测注册。
  最小复现与请求见 [交厂商复现包](vendor-repro-20261201.md)。
