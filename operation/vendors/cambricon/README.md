# 寒武纪 MLU590 算子评测

MLU590 使用公共 Operation catalog、输入生成、CPU 参考、容差、前反向协议和报告。
`--vendor cambricon --runtime-profile torch210-mlu` 选择 torch_mlu 注册的 PrivateUse1
后端 `torch.mlu`；容器内 `mlu:0` 是本次所选卡的可见编号，不是 NVIDIA 硬件。
Docker 的 `--device-ids` 是宿主物理卡编号。torch_mlu 的 `device_properties(N).uuid`
与宿主 cnmon 记录的卡 UUID 逐字一致（分配归属探针验证），身份以此对账，
无需厂商管理库。

**验收状态：适配器接口与 CPU 侧回归已实现并验证；实机矩阵以
[MLU590 Operation 验证记录](../../../docs/cambricon/validation.md) 为准（随实跑更新）。
FlagGems 不在锁定主镜像中：`--oplib flaggems` 的组合会在依赖检查处失败并如实记录，
nativetorch 结果不受影响（备用 flagos-runtime 镜像含 flag_gems 5.3.5 且 MLU 探针通过，
见 [验证记录](../../../docs/cambricon/validation.md)）。运行栈保持 `candidate / validated:false`，
每次 `run` 必须显式带 `--allow-candidate-runtime`，运行不会自动晋级。

路由证据边界：torch_mlu 输出真实 kineto 设备 kernel 行，且 trace 含
launch → ac2g flow → kernel 的完整关联链（cnInvokeKernel / CNNL 调用带
correlation，'s' 流在宿主启动侧，'f' 流在设备 kernel 侧）——适配器据此提供
**逐算子 kernel 关联证据**，路由可达成 `passed`（与 Biren 的放置级上限不同）。
`kernel_correlation_available` 为 True；trace 中未归因到已记录调用的 kernel
会使 dispatch 证据保持 partial（如实暴露，不静默吞掉）。

## 1. 运行栈准备

规划入口只用 Python 标准库，路径检查使用兼容 Python 3.8 的 `Path.relative_to`。
Docker 宿主身份检查还需
Base 的 Python 3.11+、[host 依赖](../../../base/requirements-host.txt)、Docker、
cnmon 与能读取全部进程句柄的已授权账号。

Operation 直接复用 Base 的锁定镜像
`cambricon-base/pytorch:v26.04.0-torch2.10.0-torchmlu1.32.2-ubuntu24.04-py312-202611`
（Python 3.12.3、torch 2.10.0+cpu、torch_mlu 1.32.2、numpy 1.26.4），
不另建镜像、不装 FlagGems。完整身份在 [profile](profiles/torch210-mlu.json)。
运行前核对镜像 ID 与 profile 一致：

```bash
docker image inspect cambricon-base/pytorch:v26.04.0-torch2.10.0-torchmlu1.32.2-ubuntu24.04-py312-202611 --format '{{.Id}}'
```

本仓库不分发厂商镜像，也未验证匿名 registry pull。共享宿主上被租户占用的卡
（cnmon 遥测缺失或显存/利用率超阈值）预检按占用未知拒绝，任何命令都不要选它。

## 2. 最小运行

命令从 **FlagPerf 仓库根目录** 执行；真实运行前确认 `cnmon` 中所选卡空闲。

```bash
# 预览：不启动 Docker 或设备。
python3 operation/run.py run --vendor cambricon --runtime-profile torch210-mlu \
  --device-ids 2 --case abs --dtype FP32 --workload smoke \
  --allow-candidate-runtime --dry-run

# 实际执行（nativetorch 默认路径）。
python3 operation/run.py run --vendor cambricon --runtime-profile torch210-mlu \
  --device-ids 2 --case abs --dtype FP32 --workload smoke \
  --allow-candidate-runtime
```

默认要求可检查全部设备句柄且所选卡空闲；未获授权的系统服务持有者也会拒绝。
`--allow-shared-device` 仅在已获共享授权时使用，预检按卡记录持有者 PID（不采集
租户命令行），性能资格保持 partial。请先取消 Base 的
`CAMBRICON_ALLOW_FOREIGN_OCCUPANCY=1` 设置。共享授权仍要求健康遥测完整且进程句柄可检查。
它不会停止外部进程，也不能把共享性能标成独占性能。

local 模式要求当前解释器就是镜像内解释器（或等价环境）：`--execution local` 的
`--device-ids` 是当前环境可见编号，需自行预约设备并设置 `MLU_VISIBLE_DEVICES`。

省略 `--runtime-profile` 时，`--vendor cambricon` 沿用旧版 [local 兼容入口](../../README.md)，
不会自动选择 MLU590 镜像。MLU590 Docker 失败任务的诊断命令由报告生成，
复放时从原任务读取 profile。共享任务会保留 `--allow-shared-device`，复放前请确认共享授权仍然有效。

## 3. 边界与已知事实（继承 Base 适配结论）

- FP64 的设备 GEMM 在本栈按 fp32 精度执行（探针 3e-6，远超 1e-12 预算）；
  INT8 的 `torch.mm` 抛 `NotImplementedError`（"MLU mm" not implemented for 'Char'）；
  对应 dtype 的算子组合按不注册如实记录，证据见
  [复现记录](../../../docs/cambricon/vendor-repro-20261214.md)。
- `--oplib flaggems`：锁定主镜像未提供 FlagGems，不注册为可用路径；运行会得到
  dependency-blocked 诊断，原样保留。备用 flagos-runtime 镜像含 flag_gems 5.3.5，
  第二 profile 注册为后续工作。
- `--profiling timeline` 通过 correlation 与 ac2g 关联每次调用的 kernel。
  `--profiling full` 另用 `cnperf-cli record` 独立复放原任务，按原设备绑定、
  输入、模块状态和算子库执行预热及五次同步调用。采集前后核对测量身份和卡 UUID。
  进程级记录包含初始化与预热，原始文件保存在 `profiling/cnperf/`，逐 kernel
  归因仍为 `partial`。缺失工具、启动检查失败、身份不符或记录为空时会显示具体原因。
  旧版固定矩阵乘法探针仅验证工具能否启动。新复放路径尚待 MLU590 实机验证。
- 共享宿主：HWJ_0 有其他租户长跑；独占资格只在预检确认空闲的窗口成立。
  共享授权通过 `--allow-shared-device` 显式传参（预检按卡记录持有者 PID，
  不采集租户命令行，也不修改进程环境变量）。

路由核验会排除嵌套的拷贝、分配和填充操作。张量形状、类型、设备、梯度标志及元素数量等已知元数据读取无需计算 kernel。未知属性仍需提供计算证据。探测、测量、显存采集和复放共同核对完整任务 JSON 的摘要，预热参数也参与比对。候选运行栈可产出功能测试和性能数据，`performance_qualification` 保持 `not-qualified`。
