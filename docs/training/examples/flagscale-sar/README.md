# 从 FlagScale 原包采集 LightGCN 和 DIN 的训练算子

© 2026 Suscom Lab, The Hong Kong University of Science and Technology (Guangzhou)

目标是回答“训练更新里哪些算子花时间、开采集要付出多少成本”。完成后，在 `tables/LightGCN` 和 `tables/DIN` 分别得到 CPU 与设备算子表、逐内核明细、窗口、逐步时序、loss 和三轮开关对照。固定方案是单卡短跑，不进行评估或收敛验证。**实测平台为 PPU-ZW810E；A100 提供同口径入口，尚待实机验收。**

只接入自己的训练循环、按需开形状或做多卡，请读[训练 Profile API](../../profile.md)。已有完整 results 的用户可以直接看第 6 节。下列命令按顺序在同一个 Linux Bash 会话运行；切换机器时从第一节重新建目录。

## 1. 固定工具版本和环境

准备 Git、Bash、tar、curl、sha256sum、Python 3.10 以上、至少 60 GiB 空闲盘、能容纳完整预处理和训练的主存、一张已分配的空闲卡。不要在旧实验目录重跑。模型 ZIP 和数据需要自行取得；这里不分发模型代码、数据或运行镜像。已有离线仓库时，可直接设置 `P0_HOME`、`FLAGPERF`、`REPLAY` 到本地对应目录。

```bash
set -euo pipefail
mkdir -p "$HOME/flagprof-work"
export P0_HOME="$HOME/flagprof-work"
cd "$P0_HOME"
git clone --single-branch --branch feat/training-profile-1229 https://github.com/FlagRT/FlagPerf.git FlagPerf
export FLAGPERF="$P0_HOME/FlagPerf"
export REPLAY="$FLAGPERF/docs/training/examples/flagscale-sar"
git -C "$FLAGPERF" rev-parse HEAD
```

记录输出的完整版本。`prepare.sh` 用 `git archive` 从仓库的 `d13246dbf9b61cf95502798ae770e39127b1df8d` 导出 `inference/flagprof` 到独立的 `observer/` 并核对逐文件哈希，不使用已有全局包。不要只下载 GitHub 网页 ZIP 或浅克隆。安装包版本号相同也可能缺少 `profile`。操作系统跨平台拷贝时保留 LF。

## 2. 核对模型包和数据

将 `MODEL_ZIP` 换成收到的文件绝对路径，文件名中的空格保留引号。若数据已有本地副本，用复制代替下列下载，目录及文件名不变。Gowalla 用 LightGCN-PyTorch 已切分的两份文本；MovieLens 要 GroupLens 的 **20M** 原始压缩包。所有输入以哈希为准；网络异常或上游文件变动时索取同版数据。

```bash
MODEL_ZIP='/absolute/path/to/flagscale-sar-dev (1)(1).zip'
echo "c5f9e0b9c629ac3b47344a40b2032ff4bcdef2da3d1416d2e2bfd20863462b30  $MODEL_ZIP" | sha256sum -c -
WORK=$(mktemp -d "$P0_HOME/p0.XXXXXXXX")
python3 -m zipfile -e "$MODEL_ZIP" "$WORK"
cd "$WORK/flagscale-sar-dev"
mkdir gowalla0
for f in train test; do
  curl -fL --retry 3 "https://raw.githubusercontent.com/gusye1234/LightGCN-PyTorch/master/data/gowalla/$f.txt" -o "gowalla0/$f.txt"
done
curl -fL --retry 3 https://files.grouplens.org/datasets/movielens/ml-20m.zip -o ml-20m.zip
sha256sum -c "$REPLAY/raw.sha256"
bash "$REPLAY/prepare.sh"
test -f flagscale/train/train_ads.py
test -f flagscale/train/train_rec.py
pwd
```

`pwd` 应以 `/flagscale-sar-dev` 结尾。保留这里作为工作目录。预处理由下一节自动完成：`prepare_lightgcn.py` 读 `gowalla0`，输出 `data/gowalla_lightgcn`；`prepare_movielens20m_din.py` 读 `raw/ml-20m`，输出 `data/movielens_20m_din`。两目录均含 `meta.json`、`train.npz`、`test.npz`。核对 Gowalla 810,128/217,242 行、DIN 39,446,554/276,986 行（训练池/测试集）。只使用前 70 次更新，不把训练池行数当成本次训练样本数。复用数据时整份复制 `data/`，仍保留原始输入；不要预建空 `data/`。脚本核验四个 NPZ 指纹。

## 3. 选择一个单卡入口

### PPU-ZW810E

实测镜像 `flagrt/thead-ppu-runtime:1.0.0-ppu3.6-py312-torch2.10.0-flagtree0.7.0-triton3.6.0-x86_64`。`ppu.sh` 固定本地镜像 ID；先由环境管理员准备同一镜像、设备映射权限和 Docker。实测 SDK 2.1.0、CUDA Wrapper 13.0、Python 3.12.3、torch 2.10.0、NumPy 1.26.0、pandas 3.0.5、OmegaConf 2.3.0、PyYAML 6.0.2。

```bash
ppu-smi
docker image inspect --format '{{.Id}}' "$(sed -n 's/^image=//p' "$REPLAY/ppu.sh")"
read -rp '输入已分配且空闲的 PPU 编号: ' PPU_CARD
export PPU_CARD
bash "$REPLAY/ppu.sh"
```

脚本仅按实测 `ppu-smi` 格式检查瞬时 2 MiB、0% 用量，不能替代调度预约。容器无网络，挂载当前目录为 `/w`、脚本为只读 `/replay`，共享内存 16 GiB。使用镜像内置 Python，不要覆盖厂商 torch。生成的文件可能属于容器用户。使用 CUDA 兼容接口、`vendor=thead`，不要改成 `nvidia`。

### A100 基线（待验证）

用新的工作目录完成第 1、2 节，激活原生 CUDA 训练环境，确认 `python3` 是目标解释器，具备 PyTorch、Kineto 设备采集权限、NumPy、pandas、OmegaConf、PyYAML 和模型依赖。优先对齐上述数据处理包版本。保留调度器分配的单卡绑定；未设置时手动指定已分配卡。不要在 torchrun 下再启动本脚本。

```bash
: "${CUDA_VISIBLE_DEVICES:?请先绑定单张已分配的 A100}"
nvidia-smi --query-gpu=name,driver_version --format=csv
python3 -c 'import torch,numpy,pandas,omegaconf,yaml; print(torch.__version__,torch.version.cuda,torch.cuda.get_device_name(0)); assert torch.cuda.device_count()==1'
bash "$REPLAY/a100.sh"
```

`run.sh` 核对可见设备、源码导入位置、数据和精度参数。用日志核对 matmul 精度、TF32 和运行时；若异于基准，先标记环境差异，不擅自改变精度。无设备事件的输出不能作为 A100 基线。

## 4. 采集到底做了什么

> **反馈 ① 低侵入**：不修改工具内部文件，也不写回模型源码。[p0.py](p0.py) 载入原包的 `train_rec.py` 或 `train_ads.py`，在内存中对唯一的 `steps += 1` 增加回调，调用原 `train(cfg)`，在第 70 次更新后退出。它依赖这一版源码结构，并非能自动识别任意训练脚本的通用启动器。

将 `examples/{rec,ads}/conf/train.yaml` 中的 train 与对应 `lightgcn.yaml` 或 `din_ml20m.yaml` 合并，解析数据路径后保存 `config.yaml`。LightGCN 使用三层、COO sparse、batch 2048；DIN 使用完整训练池、batch 1024；均为 FP32、seed 42。直接启动训练进程，无需外层 launcher、`flagprof record` 或另一层 profiler。

> **反馈 ② 起止、预热和间隔**：`schedule(start=16, stop=70, warmup=2, active=6, period=24)` 用零基更新编号；每个窗口开始前预热两步。`period` 是两次开始的间隔。

| 预热（不入榜） | 实际记录（含两端） | 按人习惯从 1 开始计数 |
|---|---|---|
| 14–15 | 16–21 | 第 17–22 次 |
| 38–39 | 40–45 | 第 41–46 次 |
| 62–63 | 64–69 | 第 65–70 次 |

每个模型三对独立进程，编号 2、3、4，每对先 prof 后 base。`base` 也走相同回调，关闭采集。第 10 次和第 70 次更新后同步计时，差值除以 60；末次 `prof.step()` 及最终报告写盘在停表之后。日志中应有 12 条 `DONE`，最终还必须确认汇总无错误。

## 5. 看表与验收

```bash
for m in LightGCN DIN; do
  head -4 "tables/$m/runs.csv"
  head -6 "tables/$m/operators.csv"
  head -6 "tables/$m/cpu.csv"
done
```

> **反馈 ③ 自动算子统计和双向排序**：先在 `runs.csv` 检查 `events`、`kernels`、`unattributed`、`status`。再读 `operators.csv` 的 `calls`、`device_events`、`device_ms_step`、`device_pct`，以及 `cpu.csv` 的 `cpu_self_ms`、`cpu_total_ms`、`cpu_pct`。每轮原生榜在 `results/lc2-prof/capture/rank-0/{cpu,device}.csv`，DIN 将前缀换成 `din2`。原生表以 ns 为主，汇总表按列名标注单位。

1. 每模型应有 3 对运行、9 个完整窗口、54 个采样更新、210 对有限 loss。`loss.csv` 的 `abs_diff` 与 `runs.csv` 的 `max_diff` 应逐轮审查；有差异时，即便脚本已出表也先排查确定性、数据与精度，不要放宽容差。跨硬件不要求逐位相同。
2. `windows.csv` 每窗必须有 kernel。`steps.csv` 是按更新区间裁剪、同类合并的时间；`kernels.csv` 和 `operators.csv` 是同一批设备工作的两种视角，不相加。一个主机调用可发起多个内核，CPU self 与包含子调用的 total 不能混用。设备占比分母含复制、置零及 `[unattributed]`，累计时长可能超过墙钟。没有关联的 0 或空值不能证明设备没有工作。
3. `parents.csv` 给出 CPU 嵌套关系，`DIN/unlinked.csv` 帮助排查未归属的内核。`partial` 时对照 `summary.json` 的 `coverage` 和各窗时间线，不能把未知事件直接归给热点。完整窗口与完整归属是两个条件。

> **反馈 ④ 默认基本项、独立开关和开销**：固定脚本关闭 `profile_memory`、`with_stack`、`record_shapes`。做额外诊断时用独立目录，按 API 指南在 `profile(...)` 加其中一个参数，如 `record_shapes=True`。形状会拆分相同名字的行，不套用本例按名称合并的汇总器。用三对 `100 × (profile_ms / base_ms − 1)` 的中位数描述本次开销；报告吞吐用关采集的 `examples_s` 中位数。

> **反馈 ⑤ 同一更新跨 rank 对比**：此处只跑单卡，不能用 `comm_ns=0` 证明多卡没有通信。多卡请在每个 worker 使用[多卡示例](../../profile.md)，同组、同计划、同更新号，比较各 rank 的 `compute_ns`、`comm_ns`、`overlap_ns`、`hidden_pct` 和 `overlap_pct`。本例 `run.sh` 会清理 rank 环境，不可用作 DDP 启动器。

## 6. 无卡复算与回传

有完整 `results/`（包含各次运行的配置、run.json、capture 和原始 trace）时，可在装好 Python 和 PyYAML 的环境重新生成表。只有 CSV 的交付件可以复核比例和样本计数，不能重建 trace。

```bash
SOURCE_RESULTS="$PWD/results"
CHECK_DIR=$(mktemp -d "$P0_HOME/check.XXXXXXXX")
(cd "$CHECK_DIR" && bash "$REPLAY/summarize.sh" "$SOURCE_RESULTS")
```

每个平台保存 `results/`、`tables/`、`data/*/meta.json`、源码提交号、模型 ZIP 与原始输入指纹、启动命令、容器或依赖版本、驱动版本。原始 trace 留在受控环境。对外回传两个模型的 tables、脱敏后的配置、数据统计、设备型号与版本信息、精度设置和检查结论，先检查路径、标识符和日志。配对比较前确认数据、模型、batch、dtype、窗口与计时方式一致。报告时分别比较关采集步长、每步设备工作量和归属覆盖；不同平台不按 kernel 名硬匹配。

## 7. 失败时从这里查

| 现象 | 操作 |
|---|---|
| `profile` 导入失败或 `typing._ClassVar` | 检查 `flagprof.__file__` 和 `dataclasses.__file__`。使用本例源码路径，避免将整个 site-packages 放在标准库之前。 |
| `prepare.sh` 缺提交或文件哈希失败 | 获取完整分支历史，确认 Git 工作树和原始输入版本，不用编辑器重存哈希文件。换空目录重建。 |
| `meta.json` 找不到或 NPZ 摘要不同 | 核对当前目录和数据层级、压缩包、依赖版本；保留失败文件，不能改摘要绕过验证。 |
| 锚点断言或 `train` 参数异常 | 确认模型 ZIP 指纹。新模型用通用 API 在完整更新后调用一次 `prof.step()`，不要猜测替换位置。 |
| 只看到 CPU 或无 kernel | 确认可见设备、厂商 SDK 与采集权限。检查 `manifest.json` 的设备和实际步号，保留失败日志，不能报告设备性能。 |
| `partial` 且窗首有未关联事件 | 另起诊断轮，在第 16、40、64 次更新完成后、`prof.step()` 前同步，验证是否为预热异步尾部；同步会改变排队，不覆盖基准。 |
| 中断或文件已存在 | 检查 `results/console.log` 和容器外层错误；保留现场，新建工作目录。不要用 Python `-O` 跳过检查。 |
