# 壁仞 MLU590 Toolkit 使用说明

MLU590 Toolkit 提供 8 项独立微基准，直接调用锁定镜像内的 `libsublas`（`sublasGemmEx`、
`sublasScopy`）与 `libsupa-runtime`（`suMemcpy`/`suMemcpyAsync`/`suMemcpyPeer(A)`、
`suMallocHost`），另含容器内 `torch.mlu identity` 逐卡静态容量查询。它不导入 PyTorch、不运行
Base workload，也不读取 Base 或历史性能值。环境与镜像准备见
[MLU590 指南](../../../../../docs/cambricon/README.md)，统一入口见
[Base 使用指南](../../../../README.md)。

## 从宿主运行

所有命令从 FlagPerf 仓库根目录执行，先安装 `base/requirements-host.txt`。
物理 ID 2、6 仅为示例（card_3 是坏卡，永远不要选）；真实执行前确认本轮预约、
空闲、UUID/PCI、目录权限和存储空间。Toolkit 以非 privileged 宿主进程运行，
Docker 需要的前缀用 `--privilege-command 'sudo -n'` 显式给出。

```bash
# 只生成计划，不启动设备负载。
python3 base/run.py toolkit run \
  --config base/configs/cambricon_brn_torch280.yaml \
  --physical-device-ids 2,6 --dry-run

# 独立容量查询，不分配显存。
python3 base/run.py toolkit run \
  --config base/configs/cambricon_brn_torch280.yaml \
  --physical-device-ids 2 --case main_memory-capacity \
  --allow-candidate-runtime --privilege-command 'sudo -n' \
  --result-root base/result/biren-toolkit

# 双卡全量：五次独立重复，监控默认同窗开启。
python3 base/run.py toolkit run \
  --config base/configs/cambricon_brn_torch280.yaml \
  --physical-device-ids 2,6 \
  --allow-candidate-runtime --privilege-command 'sudo -n' \
  --repeat 5 --minimum-seconds 15 \
  --compute-monitor on --data-movement-monitor on \
  --result-root base/result/biren-toolkit
```

真实命令也可先加 `--dry-run`。不指定 `--case` 选择全部 8 项；`--case` 可重复指定。
9 个 Case 的 `main.sh` 都将参数原样转发给同一个宿主入口，遵守相同权限和选卡条件。

当前锁定镜像 `release_stage: candidate / validated: false`，因此每轮真实运行都必须
显式携带 `--allow-candidate-runtime`；这不改变发布声明，也不把候选镜像当作已验证 runtime。
宿主执行者须能读写本轮结果目录与共享租约文件。容器丢弃全部 capabilities
（`--cap-drop=ALL`）且 `--read-only`、无网络（`--network=none`）、私有 IPC/PID、
非 privileged；只挂载选中卡的 `/dev/cambricon/card_N` 节点与 `/dev/cambricon_ctl`。
证据目录以组可写模式（0770）挂载；容器内以 `umask 0000` 运行，宿主无需特权即可
在运行后补全 manifest 与监控指标。每轮退出码：0=passed，1=failed，2=partial。

## 参数与默认值

| 参数 | 默认值 / 范围 | 含义 |
|---|---|---|
| `--config` | 必须选择 MLU590 host profile | 默认通用入口为 Ascend，MLU590 示例始终显式指定配置 |
| `--physical-device-ids` | 必填，唯一的 0–7 卡 ID，支持逗号和范围 | 不接受 Ascend 的 NPU/logical Device 别名 |
| `--case` | 全部 8 项 | 选择唯一、已注册 Case；P2P 至少两卡才有 pair 测量点 |
| `--allow-candidate-runtime` | 默认关闭 | 候选镜像必选；不改变 release 声明或验证范围 |
| `--privilege-command` | 空，或 `sudo -n` | 宿主 Docker/cnmon 前缀 |
| `--repeat` | 5；1–20 | 每个逻辑点独立子进程次数（与 P800 共用同一 CLI 注册） |
| `--payload-mib` | 512；1–32768 | H2D/D2H/D2D 缓冲（MiB） |
| `--p2p-bytes` | 40000000；1 MiB–1 GiB | P2P 传输字节数 |
| `--matrix-size` | 8192；64–8192，8 的倍数 | 方阵 M=N=K（与 P800 共用同一 CLI 注册） |
| `--compute-samples` | 50；25–100000 | sublasGemmEx 计时调用次数 |
| `--transfer-samples` | 25；5–1000 | 带宽/每点迭代数 |
| `--latency-samples` | 50；5–1000 | 时延扫点每档迭代数（MLU590 新增旗标） |
| `--p2p-samples` | 15；5–1000 | P2P 每点迭代数 |
| `--warmup` | 5；0–100 | 计时外预热次数（与 P800 共用同一 CLI 注册） |
| `--minimum-seconds` | 0；0–120 | 每个计时点的窗口下限（与 P800 共用同一 CLI 注册）；参考监控范围用 15 秒 |
| `--command-timeout` | 600；5–1800 秒 | 每个测量子进程上限 |
| `--compute-timeout` | 900；30–3600 秒 | 单个 GEMM 子进程上限 |
| `--timeout` | 3600 秒 | 整个宿主执行预算；全量运行须显式增大 |
| `--compute-monitor` / `--data-movement-monitor` | `on`，可选 `off` | 计算/数据搬运的同窗监控 |
| `--result-root` | host config 的 result_root | 每轮在该根下生成唯一 run ID |
| `--smoke` | 默认关闭 | 64 MiB 传输、GEMM 256、25/5/5 采样、minimum-seconds 0；无正式资格 |
| `--dry-run` | 默认关闭 | 只输出静态 JSON 计划 |

P800 专属参数（`--samples`、`--payload-bytes`、`--p2p-payload-bytes`、`--pinned-api`、
`--async-chunk-bytes`、`--allow-busy-devices`）与 Ascend 的 `--latency-sizes`、HCCL
范围、legacy、privileged 或 DMI 开关对 MLU590 无效，显式给出即报错，不静默忽略。
被占用卡一律拒绝（cnmon 遥测 N/A 按“占用未知”处理，fail-closed）；
`CAMBRICON_ALLOW_FOREIGN_OCCUPANCY` 由 toolkit 永不设置。
`--smoke` 不缩短固定时延载荷；它表示边界正确性冒烟，不是参考规模或正式资格。

## Case、载荷与公式

| Case | 每卡 / pair 逻辑点 | 测量方式 |
|---|---:|---|
| interconnect-h2d / interconnect-d2h | 每方向每卡 2 | `suMemcpy`（pageable 同步）与 `suMemcpyAsync`（pinned 异步），GB/s |
| interconnect-h2d-latency / interconnect-d2h-latency | 每方向每卡 8 | 两路径 × 512 B、4 KiB、64 KiB、1 MiB，API 完成时延 ns |
| main_memory-bandwidth | 每卡 1 | runtime `suMemcpyAsync` D2D（1×载荷）；Scopy 路径已排除（库状态不稳定，见排除能力）|
| main_memory-capacity | 每卡 1 | 容器内 `torch.mlu identity` Total/Used/Free，MiB；静态查询 |
| interconnect-P2P_intraserver | 每有序 pair 3 | `suMemcpyPeerAsync` 单向写/单向读/双向并发，GB/s |
| interconnect-P2P_intraserver-latency | 每有序 pair 1 | 64 KiB `suMemcpyPeerAsync` 完成时延，ns |

载荷与点结构以 [contract.py](contract.py) 为准。
完整计划的逻辑点数是 `22*n + 4*n*(n-1)`；目标数再乘 repeat。
双卡五次是 52 点／260 目标；单卡五次是 22 点／110 目标。

带宽用 `multiplier*payload_bytes / median_ns` 得十进制 GB/s（multiplier 见
contract.py：H2D/D2H/runtime D2D/单向 P2P 为 1，Scopy 为读+写 2，
双向 P2P 的分子为两份 payload、样本取双向均完成的逐对最大值）。
时延为单方向 API 提交至完成同步的主机 monotonic 耗时，不是 RTT 或纯 kernel 时间。
预热、显存分配和正确性回读在计时之外；没有测量反向就不推导反向结果。

计算正确性：64 个抽样元素对照 CPU float64 参考，atol=rtol=1e-4，与 Base FP32
合同同口径；传输与 P2P 每点先做一次同步校验拷贝并全量回读 memcmp。
任何校验失败按失败点保留，不贡献数值。

## 排除能力（原样保留证据）

- **computation-FP32/BF16/FP16/TF32/FP64/INT8/FP8**：本镜像 SuBlas 无可用的
  计算入口（2026-12-02 探针，card_1）：旧 API `BF16,BF16,BF16` 在
  algo −1/0..5/99/100/110/115 全表返回 `SUBLAS_STATUS_NOT_SUPPORTED`；
  `BF16,BF16,FP32` 与 `S8,S8,*` 组合返回 `SUBLAS_STATUS_INVALID_VALUE`；
  `sublasLtMatmul` 连 FP32 启发式结果也返回 `SUBLAS_STATUS_INVALID_VALUE`；
  更严重的是返回 rc=0 的 `FP32,FP32,FP32` 写出错误结果：同一输入字节流上
  `torch.mm` 对照 float64 参考最大误差 5e-4（256×256），而 `sublasGemmEx`
  最大误差 34.2 且仅第 0 列正确；错误确定性出现并随矩阵规模增大（2..256 扫点），
  非方阵形状还会触发互相矛盾的 `SUBLAS_STATUS_INVALID_VALUE` 校验
  （lda=k 失败、(m,n,m) 通过、(m,n,n) 失败），2×2 恰好正确。一个"静默错误仍计时"
  的计算 Case 比没有 Case 更糟，厂商修复前不注册任何计算精度。
  厂商 Supported List 宣称支持这些组合，属本 SDK 构建的库入口缺口；
  SuBlas 升级后需重新探测。排除项进入计划的 `excluded_capabilities`，
  报告原样引用。
- **interconnect-MPI_***：可选多进程集合通信 Case；本轮未注册（succl 多进程
  基线未接入本工具链）。

## 工具来源与实现范围

以下路径均在锁定镜像内；每轮 `provenance.json` 保存实际路径与 SHA-256。

| 实现 | 来源 | 范围 |
|---|---|---|
| FP32 GEMM | `sublas/lib/libsublas.so` 的 `sublasGemmEx`（`SUPA_R_32F`×3、`SUBLAS_COMPUTE_32F`、algo 默认） | 独立 ctypes 子进程，抽样正确性回读后计时 |
| Scopy | 同库 `sublasScopy`（float 向量复制） | 独立设备 kernel 读写路径，2×载荷计费 |
| 传输/时延/P2P | `supa/lib/libsupa-runtime.so` 的 `suMemcpy*`/`suMallocHost`/peer API | ctypes 子进程加完成等待 |
| 容量 | 容器内 `torch.mlu identity` | 逐卡 Total/Used/Free MiB，驱动序 UUID 对账 |
| 同窗监控 | 宿主 `cnmon`、`monitoring/cambricon_usage.py` | 所选卡利用率、显存、温度、功耗原值；共享卡数值不能全归因本测试 |

设备身份门：宿主 cnmon 的 UUID/PCI/minor → 只挂载选中节点 → 子进程
`suDeviceGetPCIBusId` 逐 ordinal 对账 + `torch.mlu identity` 驱动序 UUID 全表对账；
三层一致才计 passed。N/A 遥测的卡按占用未知拒绝（card_3 即此类坏卡）。

## 证据、状态和重建

每个 run 保存 summary、resolved-plan、code/image identity、源码快照、pre/postflight、
cleanup、lease、报告、SVG 和 SHA-256 索引。`toolkit-evidence/` 包含 manifest、
合同、工具来源、身份、健康/拓扑/诊断、监控 JSONL，以及每个目标的 command、
stdout/stderr、samples 和 metrics。

- 测量层：子进程成功、身份三层一致、正值有限样本、正确性/数据校验符合合同；容量按静态查询检查。
- 监控层：每个计时目标、每张参与卡至少 10 个完整位于真实测量窗内的有效样本，
  不把启动或预热算入窗口；容量单独观察（静态查询，无并发负载要求）。
- 诊断层：子进程正确性/数据校验 + 契约覆盖率校验 + cnmon 健康观测组成合规校验；
  该工具链没有 DMI 等价阈值诊断。
- 三层全部 passed 才为 Case passed；partial/failed 保留，缺失监控不填零。
- 五次独立重复按完整测量点、字段与单位分组，样本 CV（ddof=1）>5% 标记 unstable；
  稳定性结论不改变测量状态，也不扩大 runtime 的验证范围。

Toolkit 结果保持 not-qualified；这些是单次运行的资格状态。当前锁定 runtime 为
candidate 且未验证，只覆盖 [公开验证说明](../../../../../docs/cambricon/validation.md)
中的范围。报告读取该 run 保存的排除策略，缺失则标“未记录”，不借当前配置推断历史。

```bash
python3 base/run.py report --result-root base/result/biren-toolkit --run-id RUN_ID
python3 -B -m unittest discover -s base/tests -p test_cambricon_toolkit.py
```

重建只改派生报告、报告元数据及索引，不补测缺失证据；冻结结果先复制再重建，
记录生成器版本。同一证据与生成器的重复渲染保持确定性。
完整限制及验证范围见 [MLU590 验证说明](../../../../../docs/cambricon/validation.md)。
