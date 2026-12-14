# 壁仞 BR166 算子评测

BR166 使用公共 Operation catalog、输入生成、CPU 参考、容差、前反向协议和报告。
`--vendor biren --runtime-profile torch280-brn` 选择 torch-br 注册的 PrivateUse1
后端 `torch.supa`；容器内 `supa:0` 是本次所选卡的可见编号，不是 NVIDIA 硬件。
Docker 的 `--device-ids` 是宿主物理卡编号。torch-br 不暴露设备 UUID 属性，
身份以 pybrml 的驱动序 UUID 读回并与宿主 brsmi 记录对账。

**验收状态：适配器接口与 CPU 侧回归已实现并验证；实机矩阵以
[BR166 Operation 验收记录](../../../docs/biren/operation.md) 为准（随实跑更新）。
FlagGems 不在本镜像中：`--oplib flaggems` 的组合会在依赖检查处失败并如实记录，
nativetorch 结果不受影响。运行栈保持 `candidate / validated:false`，
每次 `run` 必须显式带 `--allow-candidate-runtime`，运行不会自动晋级。

路由证据边界：torch-br 1.8.7.20800 不为 PrivateUse1 提供 kineto 设备事件，
也没有 Asight 等价计数器工具。适配器能证明输出放置与 CPU 回退检测
（TorchDispatch 行级记录），不能证明 host-launch 到 device-kernel 的关联，
因此路由状态最高 `partial`；`--profiling timeline/full` 明确返回
not-supported，不伪造设备计数器。

## 1. 运行栈准备

规划入口需要 Linux、Python 3.10+，不要求 PyTorch；Docker 宿主身份检查还需
Base 的 Python 3.11+、[host 依赖](../../../base/requirements-host.txt)、Docker、
brsmi 与能读取全部进程句柄的已授权账号。

Operation 直接复用 Base 的锁定镜像 `biren-kernel-dev:torch-2.8.0-sdk-1.12.0.2-20261104`
（Python 3.10.12、torch 2.8.0+cpu、torch-br 1.8.7.20800+br1xx、numpy 1.26.0），
不另建镜像、不装 FlagGems。完整身份在 [profile](profiles/torch280-brn.json)。
运行前核对镜像 ID 与 profile 一致：

```bash
docker image inspect biren-kernel-dev:torch-2.8.0-sdk-1.12.0.2-20261104 --format '{{.Id}}'
```

本仓库不分发厂商镜像，也未验证匿名 registry pull。card_3 是坏卡
（遥测 N/A，驱动联系不上），预检按占用未知拒绝，任何命令都不要选它。

## 2. 最小运行

命令从 **FlagPerf 仓库根目录** 执行；真实运行前确认 `brsmi` 中所选卡空闲。

```bash
# 预览：不启动 Docker 或设备。
python3 operation/run.py run --vendor biren --runtime-profile torch280-brn \
  --device-ids 2 --case abs --dtype FP32 --workload smoke \
  --allow-candidate-runtime --dry-run

# 实际执行（nativetorch 默认路径）。
python3 operation/run.py run --vendor biren --runtime-profile torch280-brn \
  --device-ids 2 --case abs --dtype FP32 --workload smoke \
  --allow-candidate-runtime
```

默认要求可检查全部设备句柄且所选卡空闲；未获授权的系统服务持有者也会拒绝。
`--allow-shared-device` 仅在已获共享授权时使用，预检按卡记录持有者 PID，性能资格保持 partial。
请先取消 Base 的 `BIREN_ALLOW_FOREIGN_OCCUPANCY=1` 设置。共享授权仍要求健康遥测完整且进程句柄可检查。
它不会停止外部进程，也不能把共享性能标成独占性能。

local 模式要求当前解释器就是镜像内解释器（或等价环境）：`--execution local` 的
`--device-ids` 是当前环境可见编号，需自行预约设备并设置 `SUPA_VISIBLE_DEVICES`。

## 3. 边界与已知事实（继承 Base 适配结论）

- FP16/FP64/TF32/INT8 的设备 GEMM 在 torch-br 1.8.7.20800 上不可用
  （SUDNN br10x 只支持 bf16/fp32/s8/u8、SuBlas 旧 API 仅 fp32、tf32 开关未接线、
  int8 无 torch 入口）；对应 dtype 的算子组合会按失败/不适用如实记录，
  证据与厂商请求见 [复现包](../../../docs/biren/vendor-repro-20261201.md)。
- `--oplib flaggems`：镜像未提供 FlagGems，不注册为可用路径；运行会得到
  dependency-blocked 诊断，原样保留。
- profiling 计数器：not-supported（见上），不影响 correctness/测量/内存采集。
- 共享宿主：BR_0 有其他租户长跑；独占资格只在预检确认空闲的窗口成立。
