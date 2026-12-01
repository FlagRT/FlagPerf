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

## 4. 附：fp64 / TF32（按平台边界记录，不请求修复）

- fp64 matmul：SuBlas `sublasLtMatmul only support bf16 or fp32 now`；默认 SUDNN 路径给出
  fp32 精度结果（恒等误差 6e-05）。已标注不支持。
- TF32：BR10x 无 TF32 执行路径，`torch.backends.supa.matmul.allow_tf32` 翻转后结果逐位不变；
  SuBlas 的 `COMPUTE_32F_FAST_TF32P` 组合存在但 torch 未接线。按平台差异标注，不注册。
