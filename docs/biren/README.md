# 壁仞 BR166 适配指南

本页是 FlagPerf Base 壁仞（Biren）BR166 适配的入口。所有命令从 FlagPerf 仓库根目录执行；
Base 的通用使用说明见 [Base 使用指南](../../base/README.md)。本次适配只覆盖 Base Benchmark
的身份预检查与两项计算 case；Toolkit、Operation、Inference、Training 均未纳入。

## 入口和支持范围

| 能力 | 入口 | 当前边界 |
|---|---|---|
| Base Benchmark | `python3 base/run.py benchmark run ...` | 已注册 `computation-FP32:BR166` 与 `computation-BF16:BR166` 两项；FP16/FP64/TF32/INT8 在 provider 门禁前拒绝（原因见下表） |
| 身份预检查 | `python3 base/run.py benchmark preflight ...` | 单卡身份、四元素张量回读、监控和清理检查，不给出性能指标 |
| 报告重建 | `python3 base/run.py report ...` | 读取已有证据重建 Markdown，不重新测量硬件 |

厂商名为 `biren`，芯片名为 `BR166`。计算 case 为单 rank。运行栈保持 `candidate / validated:false`，
每次运行必须显式 `--allow-candidate-runtime`；授权不等于认证通过。

精度注册状态（2026-12-01 在 BR_0 上用 worker 原样输入语义实测）：

| 精度 | 状态 | 依据 |
|---|---|---|
| FP32 | 已注册 | 五个小案例 + 8192 测量形状抽样全过（atol=rtol=1e-4）；720 次迭代 43.89 TFLOPS，设备利用率实测 93% |
| BF16 | 已注册 | 同上，误差预算 8e-3；1200 次迭代 72.15 TFLOPS |
| FP16 | 不注册 | br10x 硬件 matmul 不支持 fp16（SUDNN 原话 `only support bf16 or fp32 or s8 or u8`）；torch-br 异常未捕获导致段错误 |
| FP64 | 不注册 | br10x 不支持 fp64 matmul；实测按 FP32 精度给出（恒等校验误差 6e-05） |
| TF32 | 不注册 | br10x 无 TF32 模式；`allow_tf32` 可读写但结果逐位不变 |
| INT8 | 不注册（硬件支持 s8，软件待接线） | `aten::_int_mm` 未桥接设备、回退 CPU（to_cpu_fallback 警告）；`torch.mm` int8 前端不支持。厂商补齐桥接后可重新评估 |

## 环境准备

### 宿主

Linux、Python 3.11 或更新版本、Git、Docker（当前用户需在 docker 组）。壁仞驱动提供
`brsmi`（nvidia-smi 风格的 CSV 查询）与 `/dev/biren/card_0..7`、`/dev/biren-m` 管理节点。
本次验证主机为 8 卡 BR166（`Biren166M`，驱动 1.12.0）；共享宿主，发车前必须逐卡确认空闲。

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

主机侧预检会拒绝三类卡：显存/利用率超过空闲阈值、设备节点有未授权的持有进程、
遥测字段为 N/A（驱动无法读取，按“占用未知”处理）。共享宿主机上经显式
`BIREN_ALLOW_FOREIGN_OCCUPANCY=1` 可记录授权后继续，性能结论按共享条件记录。

## 已知边界

1. **BR166（br10x）的 matmul dtype 规格**：硬件只支持 bf16/fp32/s8/u8 输入；fp16 不在其中，
   fp16 GEMM 会先在 SUDNN 报 `not_supported`，随后 torch-br 异常未捕获导致 SIGSEGV（软件缺陷，
   根因是硬件规则）；fp64 与 TF32 同理不在支持列表。该结论在 kernel-dev 与 x-benchmark
   两种镜像、两张健康卡上一致，与卡片健康无关。
2. **FP64 名为 FP64**：结果按 FP32 精度产生，恒等校验误差 6e-05。
3. **TF32 开关无效**：`allow_tf32` 可读写但结果不变（BR166 上没有可用的 TF32 路径）。
4. **INT8 软件接线缺口**：硬件支持 s8 matmul，但 `_int_mm` 回退 CPU、`torch.mm` int8 前端不支持；
   厂商补齐设备桥接后可重新评估。
5. **卡异常**：BR_0 的 card_3 全部遥测 N/A 且挂载后 torch.supa 报 `no device`，视为坏卡；
   预检会拒绝。
6. **共享宿主**：该机有其他团队的长跑租户，空闲卡与显存占用随时间变化；结果按共享条件记录，
   不宣称独占性能。
7. **brsw_set_env.sh 与 nounset**：该脚本引用未定义变量，`set -u` 下会终止外层 shell；
   bootstrap 已规避，其他工具复用同一脚本时需注意。

## 验证记录

2026-12-01 于 BR_0（card_2）实测：dry-run、standalone preflight、FP32 与 BF16 benchmark、
监控（每目标 18 个有效样本）与报告重建全部 passed。逐项证据与失败保留见
[验证记录](validation.md)。
