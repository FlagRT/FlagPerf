# 寒武纪 MLU590 Toolkit 使用说明

MLU590 Toolkit 提供 8 项独立微基准，直接调用锁定镜像内的 `libcnrt`（`cnrtMemcpy`/
`cnrtMemcpyPeer`、`cnrtHostMalloc`），另含容器内 `torch.mlu` 首卡静态容量
查询与 UUID 身份对账。它不运行 Base workload，也不读取 Base 或历史性能值。环境与镜像准备见
[MLU590 指南](../../../../../docs/cambricon/README.md)，统一入口见
[Base 使用指南](../../../../README.md)。

## 从宿主运行

所有命令从 FlagPerf 仓库根目录执行，先安装 `base/requirements-host.txt`。
物理 ID 4、5 仅为示例；真实执行前确认本轮预约、空闲、UUID/PCI、目录权限和存储空间。
Toolkit 以非 privileged 宿主进程运行，Docker 需要的前缀用 `--privilege-command 'sudo -n'` 显式给出。

```bash
# 只生成计划，不启动设备负载。
python3 base/run.py toolkit run \
  --config base/configs/cambricon_mlu_torch210.json \
  --physical-device-ids 4,5 --dry-run

# 独立容量查询，不分配显存。
python3 base/run.py toolkit run \
  --config base/configs/cambricon_mlu_torch210.json \
  --physical-device-ids 4 --case main_memory-capacity \
  --allow-candidate-runtime --privilege-command 'sudo -n' \
  --result-root base/result/cambricon-toolkit

# 双卡全量：五次独立重复，监控默认同窗开启。
python3 base/run.py toolkit run \
  --config base/configs/cambricon_mlu_torch210.json \
  --physical-device-ids 4,5 \
  --allow-candidate-runtime --privilege-command 'sudo -n' \
  --repeat 5 --minimum-seconds 15 \
  --compute-monitor on --data-movement-monitor on \
  --result-root base/result/cambricon-toolkit
```

真实命令也可先加 `--dry-run`。不指定 `--case` 选择全部 8 项；`--case` 可重复指定。
`--smoke` 使用 64 MiB 传输、25/5/5 采样与 minimum-seconds 0，仅用于边界冒烟，不是参考规模。

当前锁定镜像 `release_stage: candidate / validated: false`，因此每轮真实运行都必须
显式携带 `--allow-candidate-runtime`；这不改变发布声明，也不把候选镜像当作已验证 runtime。
宿主执行者须能读写本轮结果目录与共享租约文件。容器丢弃全部 capabilities
（`--cap-drop=ALL`）且 `--read-only`、无网络（`--network=none`）、私有 IPC/PID、
非 privileged；只挂载选中卡的 `/dev/cambricon_devN` 节点与 `/dev/cambricon_ctl`
（`/dev/cambricon_gdr` 是宿主侧 preflight 的节点存在性检查项，不挂进 Toolkit 容器）。
每轮退出码：0=passed，1=failed，2=partial。

## 参数与默认值

| 参数 | 默认值 / 范围 | 含义 |
|---|---|---|
| `--config` | 必须选择 MLU590 host profile | 默认通用入口为 Ascend，MLU590 示例始终显式指定配置 |
| `--physical-device-ids` | 必填，唯一的 0–7 卡 ID，支持逗号和范围 | 不接受 Ascend 的 NPU/logical Device 别名 |
| `--case` | 全部 8 项 | 选择唯一、已注册 Case；P2P 至少两卡才有 pair 测量点 |
| `--allow-candidate-runtime` | 默认关闭 | 候选镜像必选；不改变 release 声明或验证范围 |
| `--privilege-command` | 空，或 `sudo -n` | 宿主 Docker/cnmon 前缀 |
| `--repeat` | 5；1–20 | 每个逻辑点独立子进程次数 |
| `--payload-mib` | 512；1–32768 | H2D/D2H/D2D 缓冲（MiB） |
| `--p2p-bytes` | 40000000；1 MiB–1 GiB | P2P 传输字节数 |
| `--matrix-size` | 8192；64–8192，8 的倍数 | 方阵 M=N=K（本栈无 BLAS 入口，不参与测量） |
| `--compute-samples` | 50；25–100000 | 计算计时调用次数（保留参数，无计算路线） |
| `--transfer-samples` | 25；5–1000 | 带宽/每点迭代数 |
| `--latency-samples` | 50；5–1000 | 时延扫点每档迭代数（cambricon 新增旗标） |
| `--p2p-samples` | 15；5–1000 | P2P 每点迭代数 |
| `--warmup` | 5；0–100 | 计时外预热次数 |
| `--minimum-seconds` | 0；0–120 | 每个计时点的窗口下限；参考监控范围用 15 秒 |
| `--command-timeout` | 600；5–1800 秒 | 每个测量子进程上限 |
| `--timeout` | 3600 秒 | 整个宿主执行预算；全量运行须显式增大 |
| `--compute-monitor` / `--data-movement-monitor` | `on`，可选 `off` | 计算/数据搬运的同窗监控 |
| `--result-root` | host config 的 result_root | 每轮在该根下生成唯一 run ID |
| `--smoke` | 默认关闭 | 64 MiB 传输、25/5/5 采样、minimum-seconds 0；无正式资格 |
| `--dry-run` | 默认关闭 | 只输出静态 JSON 计划 |

P800/Ascend/PPU 专属参数（`--samples`、`--payload-bytes`、`--p2p-payload-bytes`、`--pinned-api`、
`--async-chunk-bytes`、`--allow-busy-devices`、`--latency-sizes`、HCCL 范围、legacy、privileged
或 DMI 开关）对 MLU590 无效，显式给出即报错，不静默忽略。
被占用卡一律拒绝（cnmon 遥测 N/A 按“占用未知”处理，fail-closed）；
Toolkit 始终要求独占设备，Base 的 `CAMBRICON_ALLOW_FOREIGN_OCCUPANCY` 设置不影响此检查。

## Case、载荷与公式

| Case | 每卡 / pair 逻辑点 | 测量方式 |
|---|---:|---|
| interconnect-h2d / interconnect-d2h | 每方向首卡 2 | `cnrtMemcpy`（pageable 同步）与 pinned 路径（`cnrtHostMalloc` + 同步拷贝 + 设备屏障），GB/s |
| interconnect-h2d-latency / interconnect-d2h-latency | 每方向首卡 8 | 两路径 × 512 B、4 KiB、64 KiB、1 MiB，API 完成时延 ns |
| main_memory-bandwidth | 首卡 1 | runtime `cnrtMemcpy` D2D（1×载荷）；d2d-scopy 无注册路线 |
| main_memory-capacity | 首卡 1 | 容器内 `torch.mlu` 首卡容量查询，MiB；静态查询 |
| interconnect-P2P_intraserver | 每有序 pair 3 | `cnrtMemcpyPeer` 单向写/单向读/双向并发，GB/s |
| interconnect-P2P_intraserver-latency | 每有序 pair 1 | 64 KiB `cnrtMemcpyPeer` 完成时延，ns |

传输/容量/带宽类按首个选中卡测量（数据搬运路径特征）；P2P 覆盖 8 卡全部有序对。
载荷与点结构以 [contract.py](contract.py) 为准。
完整计划的逻辑点数是 `22*1 + 4*n*(n-1)`（首卡 22 点 + 每有序 pair 4 点）；目标数再乘 repeat。

### 第 3 版测量合同

新运行的 `toolkit-contract.json` 写入 `measurement_revision: 3`。第 2 版只验证最后一次传输的结果。更早版本的 D2H 目标缓冲区
可能已含期望数据，双向 P2P 的两组样本可能被分别排序。引用这两项结果前需重测。
离线重建保留原始状态与数值。

- `pinned-async` 沿用公共模式名称。实际路径为 `cnrtHostMalloc`、同步 `cnrtMemcpy`、
  `cnrtSyncDevice`，单次耗时包含设备屏障。每个原始 CNRT 调用必须返回整数 0。
- H2D、D2H、D2D、P2P 的带宽和时延都使用全量载荷校验。源数据由 0–250 的字节组成，
  每次正式拷贝前将目标填为 255，完成后读回并逐字节比对。任一方向异常或校验失败即丢弃该点指标。
- P2P 先在实际源卡和目标卡上分别分配探针缓冲区并验证两个方向的 16 字节拷贝。
  双向写使用四个独立缓冲区和两种源数据。两线程每轮同步起跑，均完成后取该轮较大耗时。
  双向提交的实际重叠程度需结合设备跟踪核验。
- 每个计时点同时满足采样次数与 `--minimum-seconds` 后才结束，监控窗口包含重置和校验，排除预热和分配。各次拷贝单独计时，耗时不含重置和校验。时延取 API 提交至完成的耗时中位数。带宽用
  `multiplier × payload_bytes / median_ns` 得十进制 GB/s，双向写倍率为 2，其他路径为 1。
  父进程按原始样本复算指标并核验倍率、单位和窗口下限。

## 排除能力（原样保留证据）

- **computation-*（全部精度）**：工具包不注册计算精度测量点：CNNL 算子精度经 Base torch
  路径认证（FP32 五个小形状 rel ≤ 1.1e-7、8192³ 62.12 TFLOPS；BF16 rel ≤ 6.1e-3、
  228.13 TFLOPS，FP16 220.4 TFLOPS）。FP64/TF32/INT8 的限制见 Base 厂商指南。
  排除项进入计划的 `excluded_capabilities`，报告原样引用。
- **interconnect-MPI_***：可选多进程集合通信 Case；本工具包未注册（Base day6 合同另行测量）。

## 工具来源与实现范围

以下路径均在锁定镜像内；每轮 `provenance.json` 保存实际路径与 SHA-256。

| 实现 | 来源 | 范围 |
|---|---|---|
| 传输/时延/P2P | `libcnrt.so` 的 `cnrtMemcpy`/`cnrtMemcpyPeer`/`cnrtHostMalloc` | 独立 ctypes 子进程加设备屏障完成等待 |
| 容量 / 身份 | 容器内 `torch.mlu`（`device_properties(N).uuid`、`mem_get_info`） | 首卡容量查询；UUID 全表与宿主记录对账 |
| 同窗监控 | 宿主 `cnmon info`、`monitoring/cambricon_usage.py` | 所选卡利用率、显存、温度、功耗原值；共享卡数值不能全归因本测试 |

设备身份门：宿主 cnmon 的 UUID/PCI/健康快照 → 只挂载选中节点 → 子进程
`torch.mlu device_properties(N).uuid` 与宿主 cnmon UUID 逐 ordinal 对账（libcnrt 7.7.x
无 PCI 查询符号，身份以 UUID 为准），点级三层绑定（宿主槽 → 挂载序 → runtime ordinal）
一致才计 passed。N/A 遥测的卡按占用未知拒绝。

## 证据、状态和重建

每个 run 保存 summary、resolved-plan、code/image identity、源码快照、pre/postflight、
cleanup、lease、报告、SVG 和 SHA-256 索引。`toolkit-evidence/` 包含 manifest、
合同、工具来源、身份、健康/拓扑/诊断、监控 JSONL，以及每个目标的 command、
stdout/stderr、samples 和 metrics。

- 测量层：子进程成功、身份一致、正值有限样本、数据校验符合合同；容量按静态查询检查。
- 监控层：每个计时目标、每张参与卡至少 10 个完整位于真实测量窗内的有效样本，
  不把启动或预热算入窗口；容量单独观察（静态查询，无并发负载要求）。
- 诊断层：子进程数据校验 + 契约覆盖率校验 + cnmon 健康观测组成合规校验；
  该工具链没有 DMI 等价阈值诊断。
- 三层全部 passed 才为 Case passed；partial/failed 保留，缺失监控不填零。
- 五次独立重复按完整测量点、字段与单位分组，样本 CV（ddof=1）>5% 标记 unstable。

Toolkit 结果保持 not-qualified；当前锁定 runtime 为 candidate 且未验证。
报告读取该 run 保存的排除策略，缺失则标“未记录”，不借当前配置推断历史。

```bash
python3 base/run.py report --result-root base/result/cambricon-toolkit --run-id RUN_ID
python3 -B -m unittest discover -s base/tests -p 'test_cambricon_toolkit*.py'
```

诊断状态由宿主机在核对退出码、用例、测点、重复次数、原始样本和后检后写入。中断的原始清单另存为 `manifest.incomplete.json`。显存容量、已用和剩余显存分别统计。

重建先核对原 SHA-256 索引。原始证据缺失、变更或出现未登记文件时停止。允许重新生成报告和 SVG。冻结结果先复制再重建，
记录生成器版本。同一证据与生成器的重复渲染保持确定性。
完整限制及验证范围见 [MLU590 验证说明](../../../../../docs/cambricon/validation.md)。
