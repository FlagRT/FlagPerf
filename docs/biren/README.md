# 壁仞 BR166 适配指南

本页是 FlagPerf 壁仞（Biren）BR166 适配的入口。所有命令从 FlagPerf 仓库根目录执行；
Base 的通用使用说明见 [Base 使用指南](../../base/README.md)。当前覆盖：Base Benchmark
（身份预检查与两项计算 case）、Base Toolkit（8 项数据面/容量微基准）、
Operation（算子评测，candidate，[使用手册](operation-manual.md)）、Training v2（单卡 CTR，candidate）与
Inference（vendor 适配 + **generate/embedding/rerank 三类 target e2e** + record→import 全管道打通，捕获层受限见下）。

## 入口和支持范围

| 能力 | 入口 | 当前边界 |
|---|---|---|
| Base Benchmark | `python3 base/run.py benchmark run ...` | 已注册 `computation-FP32:BR166` 与 `computation-BF16:BR166` 两项；FP16/FP64/TF32/INT8 在 provider 门禁前拒绝（原因见下表） |
| 身份预检查 | `python3 base/run.py benchmark preflight ...` | 单卡身份、四元素张量回读、监控和清理检查，不给出性能指标 |
| Base Toolkit | `python3 base/run.py toolkit run ...` | 8 项传输/时延/带宽/容量/P2P 微基准（ctypes 直调 `libsupa-runtime`/`libsublas` + `pybrml`）；计算精度全部不注册（SuBlas 入口缺陷，见下表与 [Toolkit 说明](../../base/toolkits/_common/biren/BR166/README.md)） |
| Operation | `python3 operation/run.py run --vendor biren --runtime-profile torch280-brn ...` | nativetorch 路径，公共 52 算子目录；FlagGems 不在镜像中；路由证据为放置级（torch-br 无 kineto 设备事件），见 [Operation 说明](../../operation/vendors/biren/README.md) |
| 报告重建 | `python3 base/run.py report ...` | 读取已有证据重建 Markdown，不重新测量硬件 |

厂商名为 `biren`，芯片名为 `BR166`。计算 case 为单 rank。运行栈保持 `candidate / validated:false`，
每次运行必须显式 `--allow-candidate-runtime`；授权不等于认证通过。

精度注册状态（2026-12-01 在 BR_0 上用 worker 原样输入语义实测；四项未注册项已在健康卡 card_2 单卡复核，并在 card_6 交叉复现，非卡级原因）：

| 精度 | 状态 | 依据 |
|---|---|---|
| FP32 | 已注册 | 五个小案例 + 8192 测量形状抽样全过（atol=rtol=1e-4）；720 次迭代 43.89 TFLOPS，设备利用率实测 93% |
| BF16 | 已注册 | 同上，误差预算 8e-3；1200 次迭代 72.15 TFLOPS |
| FP16 | 不注册 | 硬件能力边界：SUDNN 报 `For br10x, matmul … only support bf16 or fp32 or s8 or u8 now!, br11x support fp16 additionally!`；torch-br 在该错误后 abort（段错误） |
| FP64 | 不注册 | 库能力边界：SuBlas 报 `sublasLtMatmul only support bf16 or fp32 now`；默认 SUDNN 路径按 FP32 精度出结果（恒等误差 6e-05） |
| TF32 | 不注册 | 平台差异：BR10x 无 TF32 执行路径，`allow_tf32` 未接线（翻转后结果逐位不变） |
| INT8 | 不注册（待厂商桥接） | 硬件与 SuBlas 支持 `S8,S8,BF16,COMPUTE_32F` 组合，但 torch 层无可用入口（`torch.mm` abort、`_int_mm` CPU 回退、`torch.ops.supa` 各入口 no valid backend）。已按该组合预留注册形状并交厂商修复，见[复现包](vendor-repro-20261201.md) |
| SuBlas 旧 GEMM（Toolkit 视角） | 不注册（待厂商修复） | ctypes 直调 `sublasGemmEx` FP32 返回 rc=0 但写出错误结果：256³ 最大误差 34.2、仅第 0 列正确、跨调用逐位确定、非方阵 ld 校验自相矛盾；2×2 恰好正确。同输入上 torch.mm 正常。Toolkit 的计算精度全部不注册，见[复现包 §3b](vendor-repro-20261201.md) |

## 环境准备

### 宿主

Linux、Python 3.11 或更新版本、Git、Docker（当前用户需在 docker 组）。壁仞驱动提供
`brsmi`（nvidia-smi 风格的 CSV 查询）与 `/dev/biren/card_0..7`、`/dev/biren-m` 管理节点。
本次验证主机为 8 卡 BR166（`Biren166M`，驱动 1.12.0）；**单卡双 die 封装**（设备属性 `die_count: 2`，128 个多处理器/32 个计算单元合计，软件呈现单设备）；共享宿主，发车前必须逐卡确认空闲。

### 运行镜像

固定镜像 `biren-kernel-dev:torch-2.8.0-sdk-1.12.0.2-20261104`（镜像 ID `sha256:23f48926…`），
内含 Python 3.10.12、torch 2.8.0+cpu、torch-br 1.8.7.20800、biren-ml-py 1.12.0。
`torch.supa` 是 torch-br 注册的 PrivateUse1 后端，**必须先导入 torch_br 再使用 torch.supa**；
容器内 `bash -lc` 会通过镜像 bashrc 自动 source 环境脚本，而 bounded 探测以 `python3 -S`
启动，由 `base/vendors/biren/runtime_bootstrap.sh` 显式 source。
该厂商脚本在 `set -u`（nounset）下会因未定义变量自终止，bootstrap 已显式关闭 nounset。

容器以 `--network=none`、`--cap-drop=ALL`、只读根、`--shm-size=16g` 运行；宿主侧不要求特权。
`/dev/biren-m` 是必需的设备节点。

## 最小运行

```bash
# 1. 静态计划（不占设备）
python3 base/run.py benchmark run \
  --config base/configs/biren_brn_torch280.yaml \
  --case computation-FP32:BR166 --physical-device-ids 2 \
  --nproc-per-node 1 --timeout 300 --allow-candidate-runtime --dry-run

# 2. 身份预检查（单卡）
python3 base/run.py benchmark preflight \
  --config base/configs/biren_brn_torch280.yaml \
  --physical-device-ids 2 --timeout 120 --allow-candidate-runtime \
  --privilege-command 'sudo -n' \
  --reservation-end "$(date -u -d '+40 minutes' +%FT%TZ)" \
  --reservation-reference 'my authorized window'

# 3. 正式测量（FP32 或 BF16）
python3 base/run.py benchmark run \
  --config base/configs/biren_brn_torch280.yaml \
  --case computation-FP32:BR166 --physical-device-ids 2 \
  --nproc-per-node 1 --timeout 300 --allow-candidate-runtime \
  --privilege-command 'sudo -n' \
  --reservation-end "$(date -u -d '+40 minutes' +%FT%TZ)" \
  --reservation-reference 'my authorized window' \
  --result-dir base/result/my-run

# 4. 从证据重建报告
python3 base/run.py report --run-id my-run --result-root base/result
```

`--physical-device-ids` 是 `brsmi`/`/dev/biren/card_N` 的卡序号；容器内 torch.supa 按挂载卡的
序号升序枚举（`supa:0` 对应挂载的最小卡号），靶心身份由 pybrml `brmlDeviceGetUUID` 读回、
经 provider 的 UUID 连接绑定；多卡时会额外做逐卡分配归属自检，发现枚举顺序不符即失败。

主机预检会比较整机清单和单卡复查结果。所选卡的利用率、温度、功耗、功耗上限或任一时钟读数为
`N/A` 时，所有入口都会停止。设备身份不一致或无法检查持有进程时也会停止。

- Base 默认要求空闲。获得共享授权后，可为该次命令设置 `BIREN_ALLOW_FOREIGN_OCCUPANCY=1`。
- Toolkit 始终要求空闲，忽略 Base 的共享设置。
- Operation 只接受显式的 `--allow-shared-device`。共享时逐卡记录持有者 PID，性能资格为 `partial-shared-host`。

运行中，Base 监控按卡统计测量窗口内同时具有利用率与已用显存的有效样本。
利用率为零有效，缺失时保留其他读数和缺失原因，监控状态为 `partial`。

### 设备身份核验

Toolkit 按测量点的物理卡号选定源卡和目标卡。挂载序号用于 pybrml，运行时序号用于 SUPA。
例如请求物理卡 `6,2` 时，挂载顺序是 `2,6`。未重排可见卡时，物理卡 6 在两个接口中的序号都是 1。
若 `SUPA_VISIBLE_DEVICES=1,0`，同一张卡的运行时序号为 0，pybrml 序号仍为 1。

子进程记录 `identity.bindings`，包含物理卡号、挂载序号、运行时序号、UUID 和 PCI 地址。
父进程按原始测量点、挂载表与可见顺序复核。身份缺失、重复或不一致的测量点不生成有效指标。
[Inference 监控](../../inference/docs/monitoring.md) 以相同的 `chip:<UUID>` 标识关联设备。
Base 的资源租约继续使用 `biren/<UUID>`。

## 已知边界

1. **FP16 需要 br11x**：SUDNN 明确报 `For br10x, matmul input0 only support bf16 or
   fp32 or s8 or u8 now!, br11x support fp16 additionally!` —— BR166 属 br10x，硬件路径
   不支持 fp16 matmul；torch-br 在该错误后 abort（段错误）而非抛异常。
2. **FP64 无设备路径**：SuBlas 报 `sublasLtMatmul only support bf16 or fp32 now`；
   默认 SUDNN 路径返回 fp32 精度结果（恒等误差 6e-05）。需要硬件/库扩展，软件侧无解。
3. **TF32 是平台差异**：BR10x 没有 TF32 执行路径，`allow_tf32` 未接线；不是缺陷。
4. **INT8 待厂商桥接（可修）**：SuBlas 官方 Supported List 含 `S8,S8,BF16,COMPUTE_32F`，
   硬件与库支持；但 torch 层无入口（`torch.mm` abort、`_int_mm` CPU 回退、
   `torch.ops.supa` 各 matmul 入口 no valid backend）。已按该组合预留注册形状并交厂商，
   见[交厂商复现包](vendor-repro-20261201.md)。
5. **SuBlas 旧 GEMM 入口损坏（Toolkit 计算全部不注册）**：ctypes 直调 `sublasGemmEx`
   FP32 rc=0 但结果错误（256³ 最大误差 34.2、仅第 0 列正确、逐位确定、非方阵 ld 校验
   自相矛盾、2×2 恰好正确）；`sublasLtMatmul` 连 FP32 启发式结果也拒绝。测量协议不得
   把"静默错误仍计时"的入口当作测量通过，计算 Case 全部不注册；同输入 torch.mm 正常，
   属库缺陷，见[复现包 §3b](vendor-repro-20261201.md)。
6. **SUDNN fp32 matmul 内部精度**：`allow_tf32=False` 时 128³ fp32 mm 对照 float64
   最大误差 1.31e-3（911/16384 元素超 Operation 的 1e-5/1e-4 容差；k=32/64 分别为
   6.4e-4/8.7e-4，误差随 k 增大，与标志位无关）。mm/addmm/bmm 的 FP32 组合在 Operation
   严格正确性合同下如实判 failed；Base 的 8192 合同因输入按 `/sqrt(k)` 缩放、绝对误差
   随之缩小而仍能通过。请厂商确认该路径的实际累加精度。
7. **卡异常**：BR_0 的 card_3 全部遥测 N/A 且挂载后 torch.supa 报 `no device`，视为坏卡；
   预检会拒绝，不用于任何测量。遥测 N/A 的卡一律按"占用未知"拒绝（card_1 在 2026-12-02
   租户压力下也曾出现 N/A，恢复后可通过）。
8. **共享宿主**：该机有其他团队的长跑租户，空闲卡与显存占用随时间变化；结果按共享条件记录，
   不宣称独占性能。
9. **brsw_set_env.sh 与 nounset**：该脚本引用未定义变量，`set -u` 下会终止外层 shell；
   bootstrap 与 worker 命令已规避，其他工具复用同一脚本时需注意。
10. **kineto 设备事件缺失（Operation 与 Inference 共有边界）**：torch-br 不为
    PrivateUse1 输出 kineto 设备内核行（SUPTI 可加载、PrivateUse1 activity 可开，
    但 trace 只有 CPU op 与 ac2g 流行）。Operation 路由最高 `partial`，
    `--profiling timeline/full` 返回 not-supported；Inference 捕获记录 CPU 行 +
    显式 capture_limitation，设备侧证据不伪造。FlagGems 不在镜像中，flaggems
    组合按依赖缺失记录。
11. **多卡通信走 torch-br 的 sccl 后端**：torch_br 在 import 时注册
    `sccl`（ProcessGroupSCCL，devices supa+cpu）并 patch torch.distributed；
    正确配置是混合后端 `cpu:gloo,supa:sccl`（CPU 控制流量走 gloo、设备集合
    通信走 sccl）。2026-12-07/08 实测：2 rank 设备 allreduce 数值精确
    （12.24/12.45 GB/s）、P2P send/recv 可用（1.73/1.67 GB/s）、2 rank CTR
    DDP 训练全步完成；**8 rank 正式窗口三层全 passed（algbw 9.1、
    busbw 15.92 GB/s，8 rank 一致）、8 rank CTR DDP 8 rank 全部 complete**。此前"无 ProcessGroup 后端"的结论来自 gloo 误配，
    已纠正。
12. **直接 ctypes 调用 libsuccl 的用法未打通**：单进程 CommInitAll 相邻对
    InvalidUsage(5)、跨根对段错误、多进程 bootstrap 挂死——但通过 torch_br
    的集成路径（sccl 后端）通信完全可用；如需直接使用 succl C API，请厂商
    提供受支持用法，详见[复现包 §5](vendor-repro-20261201.md)。
13. **训练任务类型覆盖**（逐类型实测）：classification ✅、CTR
    widedeep/din/deepfm/lightgcn ✅（多卡 DDP 2/8 rank ✅）；dlrm/sasrec/bst
    ✗ SUDNN ErrorCode 5、causal-lm ✗ 初始化 abort/段错误、embedding ✗
    MemHandlingImpl 转置拷贝（隔离 matmul 正常、contiguous 不能绕过）、
    rerank ✗ SUDNN ErrorCode 5（backward）——均厂商侧，复现包 §4b。

## 验证记录

2026-12-01 于 BR_0（card_2）实测：dry-run、standalone preflight、FP32 与 BF16 benchmark、
监控（每目标 18 个有效样本）与报告重建全部 passed。四项未注册精度已在健康卡 card_2 单卡
复核并在 card_6 交叉复现，非卡级原因。逐项证据、官方错误原文与失败过程见
[验证记录](validation.md)，交厂商的最小复现见[复现包](vendor-repro-20261201.md)。

2026-12-02 Toolkit 与 Operation 实测：Toolkit 容量单卡 passed、smoke 全 6 个
数据面 Case 测量层 passed（pageable H2D/D2H 2.7–7.2 GB/s、D2D runtime 63–70 GB/s、
Scopy 数据校验通过、时延扫点正常），监控层按 smoke 窗口如实 partial；P2P 需双卡，等
空闲窗口。**Operation 51 算子 × FP32/BF16 smoke 矩阵全量完成**（card_1/2/4，守护式
补跑；dispatch 捕获修复后复跑）：FP32 39 partial + 9 failed + 4 not-applicable，
BF16 43 partial + 5 failed + 4 not-applicable；全部 partial 项 correctness 双相
通过；failed 全部厂商侧：SUDNN fp32 matmul 精度（mm/addmm/bmm/linear FP32）、
native_group_norm FP32 4D kernel 崩溃、abort 类（dropout×2/layer_norm/mv）与
rsqrt BF16 近似精度，逐项原样保留见[验证记录](validation.md)。

后续：INT8 的修复点在壁仞 torch-br 的算子桥接（SuBlas 已有 S8 组合）；fp16/fp64 需
br11x 硬件或库扩展；Toolkit 计算精度与 Operation 的 FP32 矩阵乘偏差等 SuBlas/SUDNN
修复；P2P 与双卡 toolkit 全量待双卡空闲窗口；厂商修复后重跑探针即可按预留合同注册，
无需改契约设计。
