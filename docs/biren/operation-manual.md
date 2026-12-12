# 壁仞 BR166 算子评测使用手册（Operation）

本手册面向使用 FlagPerf Operation 在壁仞 BR166 上评测算子的人：功能范围、常用命令、
自定义算子扩展、结果解读与已知边界。架构与验证细节见 [适配指南](README.md) 与
[验证记录](validation.md)。

## 1. 这是什么

Operation 在指定设备上跑一个算子（或一批算子），回答三个问题：

- **对不对**：与 CPU FP64 参考比较，按 dtype 容差判定（探测相 + 测量相双相校验）；
- **多快**：同步主机批次耗时/调用次数的中位数（含提交与同步开销），以及等效 TFLOPS；
- **走了哪条路**：设备放置与 CPU 回退检测（BR166 为放置级证据，见 §8）。

内置 52 个算子 case（abs/mm/addmm/bmm/linear/softmax/layer_norm/CTR 系列算子等），
支持 nativetorch 与 FlagGems 两条实现路径（BR166 上 FlagGems 不可用，见 §8）。

## 2. 前置条件

- 代码仓库：`https://github.com/FlagRT/FlagPerf`，分支 **`zhiyu/biren-base`**（head `f8c9f1cb7`，
  基于 dev-1.0 `4a76d779`）；
- 主机 BR_0（8 × Biren166M），账号可 `sudo -n docker`；所选卡空闲（共享须显式授权，见 §5）；
- 锁定镜像：`biren-kernel-dev:torch-2.8.0-sdk-1.12.0.2-20261104`（torch-br 1.8.7，candidate）；
- 命令全部从 **FlagPerf 仓库根目录** 执行；`--runtime-profile torch280-brn` 必填
  （裸 `--vendor biren` 会被拒绝，因为没有锁定运行栈）。

## 3. 快速开始

```bash
# 列出所有算子与可用输入类型（无需设备）
python3 operation/run.py list
python3 operation/run.py list --names-only
python3 operation/run.py list --case mm

# 先预览计划（不启动 Docker、不占卡）
python3 operation/run.py run --vendor biren --runtime-profile torch280-brn \
  --device-ids 2 --case abs --dtype FP32 --workload smoke \
  --allow-candidate-runtime --dry-run

# 实际跑一个算子（默认 nativetorch 路径）
python3 operation/run.py run --vendor biren --runtime-profile torch280-brn \
  --device-ids 2 --case abs --dtype FP32 --workload smoke --allow-candidate-runtime

# 看报告：终端会打印 Report/Summary/Results 三个路径
# Report: operation/result/operation-<id>/report.md
```

`--device-ids` 是宿主物理卡号；`--allow-candidate-runtime` 每次真实运行必带
（运行栈 candidate，不改变发布状态）。共享宿主上换空闲卡再跑。

## 4. 常用场景

```bash
# 多个算子 + 多个 dtype
python3 operation/run.py run --vendor biren --runtime-profile torch280-brn \
  --device-ids 2 --case mm --case abs --dtype FP32 BF16 --workload smoke --allow-candidate-runtime

# 指定规模（覆盖 case 默认形状）
python3 operation/run.py run ... --case mm --size M=512,N=512,K=512

# 采样参数
python3 operation/run.py run ... --warmup 10 --iters 200 --rounds 5

# 比较 nativetorch 与 FlagGems（BR166 上 flaggems 侧会报 dependency-blocked）
python3 operation/run.py run ... --oplib both

# 从已有结果重建报告（不重新测量）
python3 operation/run.py report --run-dir operation/result/operation-<id>
```

参数速查：`--workload smoke|daily`（规模档位）、`--oplib nativetorch|flaggems|both`、
`--profiling off|timeline|full`（BR166 返回 not-supported，见 §8）、
`--execution docker|local`（local 用当前解释器环境，需自行准备依赖与设备可见性）。

## 5. 共享设备（BR_0 租户常驻时）

BR_0 是共享宿主，常有其他团队占用。默认预检会拒绝被占用的卡（fail-closed）。
获得共享授权后显式声明：

```bash
python3 operation/run.py run ... --allow-shared-device
```

共享模式下：其他进程原样保留、持有者会被记录、**性能资格标记 partial**
（无独占资格），功能与正确性结论仍然有效。不要用该参数掩盖独占性问题。

## 6. 自定义算子（扩展路径）

新增一个自定义算子 case 只需三步，无需改框架：

1. **建目录** `operation/benchmarks/<你的算子名>/`（目录名即 `--case` 名）；
2. **写 `main.py`**：实现 `build_case(config, case_config)`，返回
   `(execute, inputs, bp, op2flops)`：
   - `execute(*inputs)` 在给定设备上执行算子（必须是可被 CPU FP64 独立复算的
     确定性实现，不能把同一被测实现同时当参考）；
   - `inputs` 是 CPU 张量（框架负责搬到设备）；
   - `bp` 是否需要反向（False 表示前向 only）；
   - `op2flops(x)` 计算工作量（用于等效算力）；
3. **写 `case_config.yaml`**：`Melements`/`WARMUP`/`ITERS`/`KERNELWARMUP`/`KERNELITERS`。

示例（完整可用，已在 BR_0 实测通过：correctness 双相 passed）：

```python
# operation/benchmarks/custom_scale_abs/main.py
import torch

def execute(x):
    return torch.abs(x) * 2.0 + 1.0

def build_case(config, case_config):
    dtype = {'FP32': torch.float32, 'FP16': torch.float16, 'BF16': torch.bfloat16}
    m = case_config.Melements
    a = torch.randn(m, getattr(case_config, "ELEMENT_UNIT", 1024),
                    dtype=dtype[config.dataformat]).to(config.device)
    op2flops = lambda x: x * m * getattr(case_config, "ELEMENT_UNIT", 1024) * 2
    return execute, (a,), False, op2flops
```

```yaml
# operation/benchmarks/custom_scale_abs/case_config.yaml
Melements: 1024
WARMUP: 100
ITERS: 50000
KERNELWARMUP: 10
KERNELITERS: 1000
```

然后 `python3 operation/run.py list | grep custom_scale_abs` 即能发现，按 §3 运行。
注意：参考实现由框架在 CPU FP64 上执行同一 `execute` 得到（对量化后的输入），
所以 `execute` 中不要使用设备专属 API，全部用 torch 公共算子。

## 7. 结果解读

每个组合（case/dtype/oplib/device）三层状态：

- **测量层**：进程成功、设备身份一致、样本正且有限、correctness 通过、内存采集；
- **监控层**：同期资源采样覆盖；
- **诊断层**：前置/环境检查。

三层全 passed 才是 passed。**partial 是"证据不完整"而不是"结果错误"**——最常见
两类原因：①路由为放置级（BR166 无 kineto 设备事件，见 §8）；②共享设备无独占资格。
报告 `report.md` 里有每个组合的：正确性（探测/测量两相、最大误差、容差）、
性能（主机 µs/调用、cold/warm、调用/s、等效算力）、失败任务的可复制 replay 命令。

## 8. 已知边界（BR166）

- **路由证据为放置级**：torch-br 不为 PrivateUse1 输出 kineto 设备内核事件，
  因此组合最高 partial（报告措辞"目标执行路径待确认"），`--profiling timeline/full`
  返回 not-supported——这是如实声明，不是失败；
- **FlagGems 不可用**：镜像无 flag_gems、triton 无 supa 后端（三层证据见
  [验证记录](validation.md)），`--oplib flaggems/both` 的 flaggems 侧报
  `No module named 'flag_gems'`（dependency-blocked）；
- **厂商算子缺陷**（我们的矩阵中如实 failed，非框架问题）：mm/addmm/bmm/linear
  FP32 精度（SUDNN fp32 累加）、cross_entropy_loss/log_softmax/softmax/
  native_group_norm 的 backward probe、dropout/native_dropout/layer_norm/mv
  崩溃、rsqrt BF16 近似超差、bmm BF16 偶发 memory watchdog（重跑 measured）——
  详见[复现包](vendor-repro-20261201.md)；
- **共享模式**：`--allow-shared-device` 实测可用（持有者记录 + 资格 partial）；
  性能数字按共享条件标注，不代表独占性能；
- **共享宿主**：第三方占用会被记录，性能资格 partial；卡遥测 N/A 时按占用未知拒绝。

## 9. 验证与测试

```bash
# 厂商适配回归（不需要设备）
python3 -B -m unittest operation.tests.test_biren_operation
# 全量回归
python3 -B -m unittest discover -s operation/tests -p "test_*.py"
```

52 算子 × FP32/BF16 的实测矩阵结果与逐项归因见 [验证记录 §六](validation.md)；
本手册的共享设备、自定义算子、replay 路径均在 2026-12-08 的审计中实机复核
（修复了共享检查缺失、replay 的 profile 校验与报告命令模板三个缺陷）。
