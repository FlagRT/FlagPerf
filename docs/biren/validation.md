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

## 五、边界

- 性能结论为共享宿主上的单卡实测，不构成独占性能资格；同一卡其他租户的常驻显存会影响数字。
- 时间窗口只用单次运行 + 校准假设，未做五次独立重复（`qualification.py` 严格检查未执行）。
- Toolkit 未接入：brsmi 提供的静态容量/温度/功率/链路信息尚未形成 Toolkit case；`brsmi topo -m`
  可给出 BR2/SYS 拓扑与每卡一张 zrdma 网卡，供后续互联 case 使用。
- 多机与多卡集合通信未验证。
- INT8 保持不注册，等待厂商把 aten int8 matmul 桥接到 SuBlas 的 `S8,S8,BF16` 组合；
  修复后按预留合同（s8 输入、bf16 输出、CPU float64 参考、atol=0.02/rtol=8e-3）复测注册。
  最小复现与请求见 [交厂商复现包](vendor-repro-20261201.md)。
