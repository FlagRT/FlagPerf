# 壁仞 BR166 交厂商复现包（2026-12-01）

设备：`Biren166M` ×8，驱动 1.12.0，镜像 `biren-kernel-dev:torch-2.8.0-sdk-1.12.0.2-20261104`
（torch 2.8.0+cpu / torch-br 1.8.7.20800+br1xx / SDK 1.12.0.2.rc1；另测 11-22 镜像与 SDK
1.10.0.0.lkg，现象一致）。所有命令在 `--device=/dev/biren/card_N` 的容器内执行，
`source /usr/local/birensupa/sdk/latest/scripts/brsw_set_env.sh` 后运行。以下现象在
card_1/card_2/card_6 三张健康卡上一致复现；同容器内 fp32/bf16 GEMM 正常。

## 1. fp16 matmul：硬件能力声明（非缺陷，请确认文档）

```python
import torch, torch_br
a = torch.randn(512, 512, dtype=torch.float16).to("supa:0")
print((a @ a).dtype)
```

期望（厂商日志原文）：

```
[SUDNN] STATUS_NOT_SUPPORTED; Reason: For br10x, matmul input0 only support bf16 or
fp32 or s8 or u8 now!, br11x support fp16 additionally! input_tensor datatype: fp16
```

随后 torch-br 直接 abort（SIGSEGV），不抛可捕获异常。**请求**：在文档中标注 BR10x 不支持
fp16 matmul；并（见第 3 条）把不支持组合改为可捕获异常。

## 2. int8 matmul：torch 桥接缺失，但 SuBlas 支持（请修桥接）

`torch.mm` int8 在 SUDNN 建图阶段 abort；`aten::_int_mm`：

```
Warning: CAUTION: The operator 'aten::_int_mm' is not currently supported on the SUPA
backend and will fall back to run on the CPU. (function to_cpu_fallback)
```

`torch.ops.supa` 的其他入口均被拒：

| 入口 | 结果 |
|---|---|
| `br_matmul_transpose(i8, i8, False, False)` | SUDNN `output_tensor datatype:int8` 不支持 → abort |
| `br_matmul_with_output(i8, i8, out=bf16/int32)` | `BROpDispatcher: no valid backend was found for op: Matmul` |
| `supa_out_matmul_transpose(out=bf16/int32)` / `_fp32_acc(out=fp32)` | 同上 `no valid backend` |
| `br_qmatmul_infer` / `supa_qmatmul_infer`（量化路径） | `no valid backend` / `matmul dim is not support` |

**但 SuBlas 的 Supported List 明确包含 S8 组合**（库自身打印）：

```
Supported List: Input A, Input B, Output C/D, ComputeType
BF16, BF16, BF16, COMPUTE_32F
BF16, BF16, FP32, COMPUTE_32F
FP32, FP32, FP32, COMPUTE_32F_FAST_TF32P
FP32, FP32, FP32, COMPUTE_32F
BF16, S8, BF16, COMPUTE_32F
S8, S8, BF16, COMPUTE_32F
```

`libsublas.so` 内也存在 `S8orBF16_S8orBF16_BF16orFP32` 与 `BF16_S8_FP32` kernel 名。
**请求**：把 `aten::mm`/`aten::_int_mm` 的 int8 路径桥接到 `sublasLtMatmul` 的
`S8,S8,BF16,COMPUTE_32F` 组合（与昆仑芯 P800 的 `xtorch_ops.gemm_I8_I8_bf16_nt` 同型）。
我们已按该组合预留 INT8 case：s8 输入、bf16 输出、CPU float64 参考、atol=0.02/rtol=8e-3。
修复后即可复测注册。

## 3. 不支持组合的失败方式：abort → 请求改为异常

fp16/int8 触发 SUdNN 的 `STATUS_NOT_SUPPORTED` 后，进程被 `terminate()`/SIGSEGV 终止，
Python 侧无法捕获，只能靠库日志定位。**请求**：把不支持组合改为抛出可捕获异常
（如现有 `RuntimeError: ERROR (SUDNN) …` 的正常路径），不要 abort。

## 3b.（2026-12-02 追加）sublasGemmEx FP32 返回成功但结果错误 — 请求修复

直接 ctypes 调用 `libsublas.so` 的旧 API `sublasGemmEx`（`SUPA_R_32F`×3、
`SUBLAS_COMPUTE_32F`、`SUBLAS_GEMM_DFALT`，`SUBLAS_OP_N/N`）：

- **256×256 FP32**：rc=0，但对照同一输入字节流的 float64 参考，最大误差 **34.2**
  （65276/65536 个元素超差）；同一输入上 `torch.mm`（SUDNN 路径）最大误差 5e-4，
  说明输入本身没有问题，是 SuBlas 旧 GEMM 入口的实现错误。错误只出现在第 0 列以外
  （第 0 列全部正确），跨重复调用逐位确定，且随矩阵规模增大（2..256 扫点：
  0.94/2.49/4.76/10.4/13.1/21.6/34.2）。
- **2×2** 恰好完全正确——小型 kernel 走了不同实现。
- **非方阵** 触发互相矛盾的参数校验：`(m=64,k=32,n=48)` 时 `lda=32` 失败、
  `lda=64,ldb=64,ldc=64` 通过、`lda=64,ldb=48,ldc=64` 通过、`lda=64,ldb=48,ldc=48`
  失败（同一组合法 ld 组合部分接受部分拒绝）。

该入口是 Toolkit 的 FP32 计算测量路径；在修复前任何基于它的测量都会"静默错误仍计时"。
**请求**：修复 `sublasGemmEx` 大于 2×2 的 tile 实现与 ld 校验。修复后重跑探针即可按
预留合同注册计算精度。

## 4. 附：fp64 / TF32 / SUDNN fp32 内部精度（按平台边界记录，不请求修复）

- fp64 matmul：SuBlas `sublasLtMatmul only support bf16 or fp32 now`；默认 SUDNN 路径给出
  fp32 精度结果（恒等误差 6e-05）。已标注不支持。
- TF32：BR10x 无 TF32 执行路径，`torch.backends.supa.matmul.allow_tf32` 翻转后结果逐位不变
  （2026-12-02 在 k=32/64/128 的 fp32 mm 上再次确认逐位相同）；
  SuBlas 的 `COMPUTE_32F_FAST_TF32P` 组合存在但 torch 未接线。按平台差异标注，不注册。
- SUDNN fp32 matmul 的内部精度：`allow_tf32=False` 时 128³ fp32 mm 对照 float64
  参考的最大误差 1.31e-3（911/16384 元素超 Operation 的 1e-5/1e-4 容差），误差随 k
  增大（32→6.4e-4、64→8.7e-4、128→1.31e-3），且与标志位翻转无关——该路径的实际
  累加精度低于本机 fp32 期望。此偏差使 mm/addmm/bmm 的 FP32 组合在 Operation 的
  严格正确性合同下如实判 failed；是否属预期行为请厂商确认（如确为 fp32 累加，
  请解释该误差量级）。

## 4b.（2026-12-08 追加）transformer 输出上的 matmul 触发 MemHandling 崩溃 — 训练 embedding/rerank 受阻

bge-small-zh-v1.5 在 supa 上前向后，loss 中的 `anchor @ candidates.t()`（4×768 fp32，
操作数来自 transformer 输出、位于双 die 的不同 UMA 池）在 torch_br 的 matmul 前端
崩溃：`_br_matmul_identify_backend` → `MemHandlingWithWS` → `MemHandlingImpl.cpp:79
SimplyMemCpyAsync do not support coping from different mem_arch with split other
than dim=0`。已排除的因素：

- 操作数布局：`.t().contiguous()` 预先连续化**不能绕过**（错误在 torch_br 内部的
  autograd 保存路径 UpdateSavedTensorWithAfterMathTensor，非操作数布局）；
- 小张量：8×64 的隔离 matmul fwd+bwd 正常——仅 transformer 前向输出的大张量触发；
- 卡：cards 0/1/3 均复现，非单卡问题。

同类失败：Qwen3-Reranker-0.6B 训练 backward（SUDNN ErrorCode 5）、Qwen2.5-0.5B
causal-lm 训练（初始化 abort/段错误）。这组缺陷使 Training 的 embedding/rerank/
causal-lm 任务与部分 Operation 算子在 BR166 上不可用。**请求**：修复 torch_br
matmul 前端对跨 UMA 池操作数的 MemHandling（或提供受支持的布局约束说明）。

## 5.（2026-12-08 改写）直接 ctypes 调用 succl C API 的用法 — 请提供示例

**重要更正**：2026-12-07 发现 torch-br 已注册 `sccl`（ProcessGroupSCCL，
devices supa+cpu）后端并 patch torch.distributed，混合后端
`cpu:gloo,supa:sccl` 下设备 allreduce/P2P 与 2 rank DDP 训练**全部实测通过**
（12.24/12.45 GB/s allreduce、1.73/1.67 GB/s P2P、CTR DDP 全步 complete）。
此前"集合通信不可用"的结论来自我们的 gloo 误配，已纠正。

以下直接 C API 探针（不经 torch 集成）的失败仍保留供参考，请厂商确认
SCCL C API 的受支持用法（或提供官方示例）：

1. 单进程 `succlCommInitAll`（init rc=0、UserRank 正确）→ 相邻卡对上
   `succlAllReduce`（Float32/Sum/in-place，设备流）返回
   `SUCCL_INVALID_USAGE(5)`，输出缓冲不变；
2. 同序列换跨根卡对 → 进程段错误（SIGSEGV）；
3. 多进程（GetUniqueId 文件交接 + CommInitRank×2，`SUPA_VISIBLE_DEVICES`
   各限一卡）→ bootstrap 无限期挂死（>5 分钟无返回）。

**请求**：给出一段可直接跑通的 C API 示例（初始化 + allreduce），或说明
上述用法错在哪里（是否需要多线程初始化、特殊 topo config 或环境变量）。
torch 集成路径已可用，此项仅影响绕过 torch 的直接调用场景。
