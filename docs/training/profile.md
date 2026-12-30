<!-- Copyright 2026 Suscom Lab, The Hong Kong University of Science and Technology (Guangzhou) -->
# 训练 Profile：选择更新并对照算子与设备

适用于本分支源码。已发行的 0.3.1 提供 `ObservationSession`，不含下面的 `profile`、`schedule`。两个入口各自拥有采集器；不要叠加使用，也不要再用 `flagprof record` 包裹这个脚本。需要原有 Store、分段、检查点与对比时用 [v2](v2.md)。

[FlagScale 原包实战与复跑脚本](examples/flagscale-sar/README.md) · [文档入口](README.md)

## 模型组五项反馈：先选要解决的问题

| 需求 | 在哪里改 | 如何确认生效 |
|---|---|---|
| ① 低侵入，不维护工具内部脚本 | 直接包住训练循环，或在固定原包上运行实战脚本；`phase` 可选 | 原程序能单独训练，采集时自动产生算子表 |
| ② 指定起止、预热和间隔 | `schedule(start, stop, warmup, active, period)` | 在 `manifest.json` 对照实际窗口和步号，不能只看参数 |
| ③ CPU/设备双榜、调用数和占比 | 无须手工声明每个算子 | 先看 `summary.json`，再分别看 `cpu.csv` 和 `device.csv` |
| ④ 控制额外开销 | 形状、栈、内存默认关闭，每次只增加一个变量 | 比对同输入的关采集基线，核实 `coverage`，不要只看开关 |
| ⑤ 同步号跨 rank 看计算、通信和重叠 | 各训练进程独立采集，结束后离线汇总 | 比较 `steps.csv` 中相同步号各 rank 的时长；单卡不能验证多卡通信 |

## ① 一分钟 CPU 示例

从 FlagPerf 根目录进入装有 PyTorch 的环境，把以下内容保存为 `example.py`。每次运行换空目录，工具拒绝覆盖已有 rank。

```python
import torch
from flagprof.training import profile, schedule

model = torch.nn.Linear(4, 1)
opt = torch.optim.SGD(model.parameters(), lr=0.01)
x = torch.ones(8, 4)
with profile(out="run-01", vendor="cpu",
             schedule=schedule(start=5, stop=18, warmup=2, active=2, period=5)) as prof:
    for step in range(18):
        opt.zero_grad()
        loss = model(x).square().mean()
        loss.backward()
        opt.step()
        prof.step()
```

```bash
export PYTHONPATH="$PWD/inference${PYTHONPATH:+:$PYTHONPATH}"
python -c 'from flagprof.training import profile; import flagprof; print(flagprof.__file__)'
python example.py
python -m flagprof.training.profile_report run-01
```

应得到 `run-01/rank-0` 的 3 个窗口，`run-01/steps.csv` 有 6 条数据，步号为 5、6、10、11、15、16。CPU 示例未采集设备，设备列为空是预期行为。建议用 Linux；Windows 上若报 `expected one exported trace`，把输出改到本地可写的纯英文短路径并换新目录重试（实测含中文路径失败、英文临时目录通过）。完整 Store 等模块还依赖 Linux 的 `fcntl`。

确认导入的是工作树里的包。接入已有模型只加 import、上下文和 `prof.step()`；保留原训练循环、输入、优化器、精度和同步方式。初始化后再进入上下文。一次完整更新含所有梯度累积 microstep，末尾只调一次 `prof.step()`；若需标记阶段，可用 `with prof.phase("backward"):` 包住原有代码。`enabled=False` 不启动 SDK、不创建文件。

## ② 选择更新

零基全局步 `[start, stop)`。上述例子预热 3/4、8/9、13/14，只记录 5/6、10/11、15/16。`period` 留空只采一个窗口；`active` 默认覆盖整个范围；最后一窗截到 stop。要求 `start >= warmup`、`period >= warmup + active`。断点恢复传 `initial_step=下一更新号`，换新目录；错过预热的窗口跳过并标 partial。提前停止、异常或缺步不能当作完整分布式结果。每窗单独导出，启停和文件写入会带来开销。

## ④ 诊断与开销

`record_shapes`、`with_stack`、`profile_memory` 分别控制形状、栈和内存，默认全关。按需在 `profile(...)` 里传 `True`。形状开启后按输入尺寸拆分。`manifest.json` 记录请求、实际步号和 trace；`summary.json` 的 `coverage` 逐窗列出观测到的字段和请求但未观察到的字段。没有样本不等于 SDK 支持或不支持。`invalid_python_frames` 是导入时遇到的损坏 Python 栈帧标签数；这类标签仅在分析副本中替换，原始文件保留。提前退出时应检查 `excluded_partial_events`，只用完整窗口做多卡对比。详细 trace 可能包含路径和模型信息，交付前先检查。

## 换到训练设备

程序先按原项目完成设备绑定和进程组初始化，再选择 `vendor`：`nvidia` / `thead` 用 CUDA 活动，`kunlunxin` 用 XPyTorch（先做健康检查，启动进程前设 `XPU_ENABLE_PROFILER_TRACING=1`、`XPU_CUPTI_ENABLE_DEVICE` 为当前逻辑卡号），`cambricon` 和 `biren` 走 PrivateUse1，`ascend` 走 torch_npu。厂商 SDK 版本和活动种类决定可用字段；Biren 已知栈缺设备内核，CANN 的专用设备轨道暂不能作为 Kineto kernel 解读。没有有效设备证据时只使用 CPU 部分。不要将旧版验证矩阵外推到本 API。

## ⑤ 多卡：先对齐更新，再找慢卡

多卡使用同一空输出目录、同一计划、同一唯一 `group_id`（或 `FLAGPROF_GROUP_ID`）和本次启动的 `RANK/WORLD_SIZE`。每卡一进程；分机运行后将各 `rank-N` 放入同一目录，再运行上述汇总命令。重试换目录。汇总检查 rank、尝试编号、窗口和设备；设备无 UUID 时退回主机名与逻辑号，隔离容器需另外核实物理绑定。工具不额外发起集合通信。

在原有 DDP 启动脚本里，所有进程共享一个本次运行专用的目录，例如先在启动端 `export PROFILE_ROOT=/shared/run-001` 和 `export FLAGPROF_GROUP_ID=run-001`。不要在各 worker 内分别创建随机组号。以下代码放在原程序绑定卡、初始化进程组之后，`train_update` 表示你原来的一次完整更新：

```python
import os
from flagprof.training import profile, schedule

with profile(out=os.environ["PROFILE_ROOT"], vendor="nvidia",
             group_id=os.environ["FLAGPROF_GROUP_ID"],
             schedule=schedule(start=8, stop=20, warmup=2, active=3, period=6)) as prof:
    for batch in loader:
        train_update(batch)
        prof.step()
```

收齐所有进程输出后，由一个进程运行 `python -m flagprof.training.profile_report "$PROFILE_ROOT"`。上例应按 rank 对齐 8–10、14–16。先核实各 rank 的状态和设备活动，再比较同一步。例如两个 rank 步长为 12、18 ms，先查较慢一侧计算区间是否更长，再查通信暴露、复制及未知区间；若较快一侧通信等待更长，也可能是它更早到达集合通信。只凭一帧或设备端通信时长无法判定网络或具体慢卡。需要连续多个更新和各 rank 原始时间线佐证。不要直接相减跨机时间戳。

## ③ 阅读输出

- `rank-N/cpu.csv` 按同线程 CPU self 降序，`cpu_total_ns` 为 inclusive；self 扣除嵌套子调用的区间并集。CPU 区间包括等待，不能当作 CPU 利用率。`device.csv` 按内核和复制时长之和降序。两表共享 `operators.json` 行，按 `name` 和可选 `shapes` 分组。`calls` 是主机调用次数，`device_events` 是设备事件数。主机与设备百分比分母分别是 self 总和和含 `[unattributed]` 的全部有效设备工作量，不可相加。无可确认归属保留空值。检查 `summary.json` 的覆盖率和未归属数。
- `steps.csv` / `steps.json` 按全局更新和 rank 列出本地步长、相对该步中位数的偏差、计算 C、通信 M、复制、等待和未知区间。仅计算同一 trace 同设备时钟内与主机步相交的区间，跨流分别合并。重叠 O 为 C 与 M 交集，`hidden_pct=100*O/M`，`overlap_pct=100*O/步长`，`exposed_comm_ns=M-O` 不代表等量阻塞；零分母或证据不足显示空值。不同卡的绝对时间戳不可相减。通信依据设备内核名称识别，需结合厂商时间线核实。算子工作量按发起调用归属，设备占用按实际执行切片，异步跨步时两者可以不同。
- 离线复用旧 `result.json`：`python -m flagprof.training.profile_report /path/result.json --out old-tables`。保留 `perf.op` 的来源、类别和行粒度。旧表 CPU 为原 `host_ns`，不是 self；缺失时留空。仅添加四个 phase 无法恢复旧数据中缺失的逐算子 CPU 时间。
