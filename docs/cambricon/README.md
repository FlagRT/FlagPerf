# 寒武纪 MLU590 适配指南

本页是 FlagPerf 寒武纪（Cambricon）MLU590 适配的入口。所有命令从 FlagPerf 仓库根目录执行；
Base 的通用使用说明见 [Base 使用指南](../../base/README.md)。当前覆盖：Base Benchmark
（身份预检查与三项计算 case）、Base Toolkit（8 项数据面/容量微基准）、Operation
（算子评测，candidate）、Training v2（五类任务全量）与 Inference（vendor 适配 +
record→import 管道）。

## 入口和支持范围

| 能力 | 入口 | 当前边界 |
|---|---|---|
| Base Benchmark | `python3 base/run.py benchmark run ...` | 已注册 `computation-FP32/FP16/BF16:MLU590` 三项；FP64/TF32/INT8 未注册（依据见精度表） |
| Base 通信 | `base/benchmarks/interconnect-{MPI,P2P}_intraserver/cambricon/MLU590/` | day-6 合同：`cpu:gloo,mlu:cncl` 混合后端（`native-mlu`）；2 卡实测通过（22.49/23.01 GB/s），8 rank MPI allreduce 39.65 GB/s passed；P2P Benchmark 仅支持两个 rank，8 卡有序对扫描使用 Toolkit |
| 身份预检查 | `python3 base/run.py benchmark preflight ...` | 三层身份（cnmon UUID ↔ torch.mlu `device_properties.uuid`），四元素张量回读、监控和清理检查 |
| Base Toolkit | `python3 base/run.py toolkit run ...` | 8 项传输/时延/带宽/容量/P2P 微基准（ctypes 直调 `libcnrt` + `torch.mlu` 容量/身份）；无厂商 BLAS 入口（计算精度由 Base torch 路径认证） |
| Operation | `python3 operation/run.py run --vendor cambricon --runtime-profile torch210-mlu ...` | nativetorch 路径，公共算子目录；flaggems 路径在锁定主镜像中 dependency-blocked（备用 flagos-runtime 镜像含 flag_gems 5.3.5 且 MLU 探针可用）；路由为 kernel 级相关性证据 |
| Training v2 | `python3 training/run.py --task ... --device mlu:0` | 五类任务（classification / CTR 7 架构 / causal-lm / embedding / rerank）全部实测 complete；DDP 走 `--backend cncl`（混合后端） |
| Inference | `python3 inference/run.py record --vendor cambricon ...` | vendor 适配 + record→import 管道；契约 `contracts/v1.json`（`format_applicability: within`，kernel 行识别） |
| 报告重建 | `python3 base/run.py report ...` | 读取已有证据重建 Markdown，不重新测量硬件 |

厂商名为 `cambricon`，芯片名为 `MLU590`。运行栈保持 `candidate / validated:false`，
每次运行必须显式 `--allow-candidate-runtime`；授权不等于认证通过。

## 环境准备

### 宿主

Linux、Python 3.8 或更新（HWJ 宿主为 3.8.10，路径校验使用局部兼容函数）、
Git、Docker（当前用户需在 docker 组）。寒武纪驱动提供 `cnmon`（文本 `label : value` 输出，
无 CSV 模式）与 `/dev/cambricon_dev0..7`（字符设备 508:N）、`/dev/cambricon_ctl`（509:0）、
`/dev/cambricon_gdr` 节点。验证主机为 HWJ_0 / HWJ_1：8 × `MLU590-M9`（96 GiB/卡，48 计算单元/12 cluster，软件呈现单设备——telemetry 无 die 边界暴露），
驱动 v6.5.52，cnmon 6.5.52（两台一致）；拓扑为 8×8 全对称 MLK1 全互连，NUMA 四组 × 每卡对。
**共享宿主**：多租户常驻，发车前必须逐卡确认空闲（cnmon 遥测 N/A 按“占用未知”处理，fail-closed）。
`MLU_VISIBLE_DEVICES` 取逗号分隔的可见卡序号（按挂载枚举 0 起；`''` 表示对 device 不可见，
用于 CPU 阶段隔离）。

### 运行镜像

固定镜像 `cambricon-base/pytorch:v26.04.0-torch2.10.0-torchmlu1.32.2-ubuntu24.04-py312-202611`
（镜像 ID `sha256:aaf25d32…`），内含 Python 3.12.3（`/torch/venv3/pytorch/bin/python3`，
系统 `/usr/bin/python3` 无 torch）、torch 2.10.0+cpu、torch_mlu 1.32.2、NeuWare
（CNRT 7.7.3 / CNNL 2.2.10 / CNCL 1.30.6）。`torch.mlu` 是 torch_mlu 注册的 PrivateUse1 后端，
**必须先导入 torch_mlu**，设备串 `mlu:N` 才能被解析。

兼容性要求（实测，2026-12-14）：
- 进程组：torch_mlu 注册 `cncl` 后端（仅 mlu+cpu）；**必须用混合后端 `cpu:gloo,mlu:cncl`**
  （纯 `cncl` 在 DDP 形状校验的 CPU 张量广播处报 “No backend type associated with device type cpu”）；
- 容器：`--network=none`（宿主 docker0 bridge 损坏，需绕过）、`--cap-drop=ALL`、只读根、
  `--shm-size=16g`；设备挂载 `cambricon_devN` + `cambricon_ctl` + `cambricon_gdr`；
- 容器内无 `cnmon`（遥测必须宿主侧；monitor 通过宿主 cnmon info 采样）。

## 最小运行

```bash
# 1. 静态计划（不占设备）
python3 base/run.py benchmark run \
  --config base/configs/cambricon_mlu_torch210.json \
  --case computation-FP32:MLU590 --physical-device-ids 5 \
  --allow-candidate-runtime --privilege-command 'sudo -n' --timeout 600 --dry-run

# 2. FP32 基准（空闲卡；共享窗口加 CAMBRICON_ALLOW_FOREIGN_OCCUPANCY=1）
python3 base/run.py benchmark run \
  --config base/configs/cambricon_mlu_torch210.json \
  --case computation-FP32:MLU590 --physical-device-ids 5 \
  --allow-candidate-runtime --privilege-command 'sudo -n' \
  --reservation-end "${RESERVATION_END:?请设置已预约时段的 UTC 结束时间}" --reservation-reference 'FP32 qualification' \
  --result-dir "base/result/cambricon-fp32-$(date -u +%Y%m%dT%H%M%SZ)" --timeout 600 --monitor on

# 3. Toolkit smoke（需独占空闲卡；被占用卡一律拒绝）
python3 base/run.py toolkit run \
  --config base/configs/cambricon_mlu_torch210.json \
  --physical-device-ids 4,5 --allow-candidate-runtime --privilege-command 'sudo -n' \
  --result-root base/result/cambricon-toolkit --smoke

# 4. Operation smoke（共享设备显式授权）
python3 operation/run.py run --vendor cambricon --runtime-profile torch210-mlu \
  --device-ids 5 --case abs --dtype FP32 --workload smoke \
  --allow-candidate-runtime --allow-shared-device

# 5. Training（容器内）
python3 training/run.py --task classification --device mlu:0 --steps 3 --outputs /tmp/out
```

全量批量验证（Base / Training / Toolkit / Operation / Inference）见
[validation-batch.sh](validation-batch.sh)。

## 回收历史残留容器

夜间脚本、批量验证和重试入口自动运行回收检查。也可在宿主机从仓库根目录手动运行。

```bash
# 只列出候选与跳过原因，不获取设备锁
sudo -n python3 -I -B base/vendors/cambricon/recovery.py
# 持锁复查并回收
sudo -n python3 -I -B base/vendors/cambricon/recovery.py --apply
```

新容器记录发起用户、项目、宿主进程和物理卡 UUID。历史容器通过已有运行标签、挂载和宿主证据核对归属。
只有同一用户、同一项目、原宿主进程已退出且全部资源锁可获取时，才按完整容器 ID 清理，包括仍在运行的孤儿容器。
旧任务缺少归属信息（例如由 sudo 创建而没有记录发起用户）、原进程仍存在或租约被占用时会跳过并说明原因。
锁文件保留并复用。容器日志、清理结果与设备复查记录保存在命令输出的独立目录中，原任务结果保持不变。
清理或设备复查失败时脚本停止。确认设备空闲且健康后再重试。

`comm8-p2p-retry.sh` 保留原入口名，调用时显式传入一对物理卡，例如 `bash docs/cambricon/comm8-p2p-retry.sh 4,5`。
8 卡全覆盖使用 `p2p-8card-full.sh`。后者按轮次保存结果，长时间运行前需确认可用时段。

### 验证脚本的设备和结果约束

批量验证和 PR 就绪检查默认要求空闲卡。通过 `--shared` 授权共享时（批量验证也支持原有的 `SHARED=1`），Base、Operation 和独立探针仍需获得设备租约，Toolkit 始终要求独占。独立探针经 `base/vendors/cambricon/validation.py` 检查镜像、卡状态和 UUID，持锁复查，按卡映射设备并在清理后复查。探针输出目录单独挂载，仓库只读。

批量验证在硬失败时停止。夜间脚本保留独立阶段，汇总时失败优先。退出码 0 表示成功，1 表示失败，2 表示部分完成或参数错误。双卡重试仅在设备占用或租约冲突时继续等待。过往报告生成失败或运行记录缺失时不会返回成功。

当前候选栈可以统计五次独立测量的稳定性，性能资格保持 `not-qualified`。测量期间若设备或驱动报告异常，会记录原始状态，相关窗口不能通过健康检查。

## 精度注册状态（2026-12-14/15，HWJ_0）

| 精度 | 状态 | 依据 |
|---|---|---|
| FP32 | 已注册 | 当前 Base 校验三个小形状及 8192 测量形状的行列交叉抽样，历史独立探针记录五个小形状（rel ≤ 1.1e-7，预算 1e-4）；8192³ 62.12 TFLOPS（ITERS=1032） |
| BF16 | 已注册 | 误差预算 8e-3（rel ≤ 6.1e-3）；8192³ 228.13 TFLOPS（ITERS=3750） |
| FP16 | 已注册 | 五个小形状 + 8192 抽样对角全过（atol=rtol=1e-3，max abs 7.8e-3 @ \|ref\|~8）；8192³ 220.4 TFLOPS（ITERS=3750）；fp16 matmul 在本栈按 fp32 累加 |
| FP64 | 不注册 | 精度探针：fp64 matmul 误差 3e-6，远超 1e-12 预算——本栈 fp64 按 fp32 精度执行（与 Biren 同类） |
| TF32 | 不注册（语义原因） | `torch.backends.mlu.matmul.allow_tf32` **是接线的**（翻转后 fp32 结果改变，与 Biren 不同）；但 bounded worker 固定 strict fp32（`allow_tf32=False`），TF32 case 会实际测量 fp32 路径——语义不符，保持不注册并在 provider 记录原因 |
| INT8 | 不注册 | `torch.mm` 对 int8 抛 `NotImplementedError`（"MLU mm" not implemented for 'Char'）——无 torch 层入口（与 Biren 同类） |

## 已知边界（见 [validation.md](validation.md)）

1. 运行栈 candidate，全部结果 not_qualified（功能验证，非性能认证）；
2. 共享宿主：多租户占用，遥测 N/A 按占用未知 fail-closed；共享窗口需显式授权（Base 用
   `CAMBRICON_ALLOW_FOREIGN_OCCUPANCY=1`，Operation 用 `--allow-shared-device`），
   资格标 partial；Toolkit 始终要求独占卡；
3. Toolkit 在 ctypes 边界校验 CNRT 原始状态码，拒绝缺失或非零状态。pinned-async 点使用同步拷贝和设备屏障。
4. 工具包不注册厂商 BLAS 计算入口（CNNL 精度经 Base torch 路径认证）；d2d-scopy 无注册路线；
5. 8 rank MPI allreduce 已通过（39.65 GB/s algbw）。P2P Benchmark 固定 rank 0 发送、rank 1 接收。
   Toolkit 第 3 版逐次重置、回读完整载荷，保留双向配对及宿主复算。历史传输数据需在 MLU590 上重测。
6. Operation 不指定 profile 时保留原 local 入口。torch210-mlu 的 full 采集使用原任务的输入、算子和设备，
   cnperf 原始记录包含初始化与预热，尚不能用于逐调用计数器归因。

## 入口索引

- 验证记录：[validation.md](validation.md)
- 厂商问题记录：[vendor-repro-20261214.md](vendor-repro-20261214.md)
- Toolkit 说明：[base/toolkits/_common/cambricon/MLU590/README.md](../../base/toolkits/_common/cambricon/MLU590/README.md)
- 批量验证脚本：[validation-batch.sh](validation-batch.sh)
