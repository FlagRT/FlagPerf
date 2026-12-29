<!-- Copyright 2026 Suscom Lab, The Hong Kong University of Science and Technology (Guangzhou) -->
# 训练 Profile：选择更新并对照算子与设备

适用于本分支源码。已发行的 0.3.1 提供 `ObservationSession`，不含下面的 `profile`、`schedule`。两个入口各自拥有采集器；不要叠加使用，也不要再用 `flagprof record` 包裹这个脚本。需要原有 Store、分段、检查点与对比时用 [v2](v2.md)。

## 一分钟 CPU 示例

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

确认导入的是工作树里的包。接入已有模型只加 import、上下文和 `prof.step()`；保留原训练循环、输入、优化器、精度和同步方式。初始化后再进入上下文。一次完整更新含所有梯度累积 microstep，末尾只调一次 `prof.step()`；若需标记阶段，可用 `with prof.phase("backward"):` 包住原有代码。`enabled=False` 不启动 SDK、不创建文件。

零基全局步 `[start, stop)`。上述例子预热 3/4、8/9、13/14，只记录 5/6、10/11、15/16。`period` 留空只采一个窗口；`active` 默认覆盖整个范围；最后一窗截到 stop。要求 `start >= warmup`、`period >= warmup + active`。断点恢复传 `initial_step=下一更新号`，换新目录；错过预热的窗口跳过并标 partial。提前停止、异常或缺步不能当作完整分布式结果。每窗单独导出，启停和文件写入会带来开销。

`record_shapes`、`with_stack`、`profile_memory` 分别控制形状、栈和内存，默认全关。按需在 `profile(...)` 里传 `True`。形状开启后按输入尺寸拆分。`manifest.json` 记录请求、实际步号和 trace；`summary.json` 的 `coverage` 逐窗列出观测到的字段和请求但未观察到的字段。没有样本不等于 SDK 支持或不支持。`invalid_python_frames` 是导入时遇到的损坏 Python 栈帧标签数；这类标签仅在分析副本中替换，原始文件保留。提前退出时应检查 `excluded_partial_events`，只用完整窗口做多卡对比。详细 trace 可能包含路径和模型信息，交付前先检查。

## 换到训练设备

程序先按原项目完成设备绑定和进程组初始化，再选择 `vendor`：`nvidia` / `thead` 用 CUDA 活动，`kunlunxin` 用 XPyTorch（先做健康检查，启动进程前设 `XPU_ENABLE_PROFILER_TRACING=1`、`XPU_CUPTI_ENABLE_DEVICE` 为当前逻辑卡号），`cambricon` 和 `biren` 走 PrivateUse1，`ascend` 走 torch_npu。厂商 SDK 版本和活动种类决定可用字段；Biren 已知栈缺设备内核，CANN 的专用设备轨道暂不能作为 Kineto kernel 解读。没有有效设备证据时只使用 CPU 部分。不要将旧版验证矩阵外推到本 API。

多卡使用同一空输出目录、同一计划、同一唯一 `group_id`（或 `FLAGPROF_GROUP_ID`）和本次启动的 `RANK/WORLD_SIZE`。每卡一进程；分机运行后将各 `rank-N` 放入同一目录，再运行上述汇总命令。重试换目录。汇总检查 rank、尝试编号、窗口和设备；设备无 UUID 时退回主机名与逻辑号，隔离容器需另外核实物理绑定。工具不额外发起集合通信。

## 阅读输出

- `rank-N/cpu.csv` 按同线程 CPU self 降序，`cpu_total_ns` 为 inclusive；self 扣除嵌套子调用的区间并集。CPU 区间包括等待，不能当作 CPU 利用率。`device.csv` 按内核和复制时长之和降序。两表共享 `operators.json` 行，按 `name` 和可选 `shapes` 分组。`calls` 是主机调用次数，`device_events` 是设备事件数。主机与设备百分比分母分别是 self 总和和含 `[unattributed]` 的全部有效设备工作量，不可相加。无可确认归属保留空值。检查 `summary.json` 的覆盖率和未归属数。
- `steps.csv` / `steps.json` 按全局更新和 rank 列出本地步长、相对该步中位数的偏差、计算 C、通信 M、复制、等待和未知区间。仅计算同一 trace 同设备时钟内与主机步相交的区间，跨流分别合并。重叠 O 为 C 与 M 交集，`hidden_pct=100*O/M`，`overlap_pct=100*O/步长`，`exposed_comm_ns=M-O` 不代表等量阻塞；零分母或证据不足显示空值。不同卡的绝对时间戳不可相减。通信依据设备内核名称识别，需结合厂商时间线核实。算子工作量按发起调用归属，设备占用按实际执行切片，异步跨步时两者可以不同。
- 离线复用旧 `result.json`：`python -m flagprof.training.profile_report /path/result.json --out old-tables`。保留 `perf.op` 的来源、类别和行粒度。旧表 CPU 为原 `host_ns`，不是 self；缺失时留空。仅添加四个 phase 无法恢复旧数据中缺失的逐算子 CPU 时间。
