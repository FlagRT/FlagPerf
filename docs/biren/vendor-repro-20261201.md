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

## 5.（2026-12-03 追加）libsuccl 集合通信不可用 — 请提供受支持的用法或修复

直接 ctypes 调用 `libsuccl.so.1.13.2`（API 按 `succl.h`，枚举值头文件一致），
三种独立尝试全部失败：

1. **单进程 `succlCommInitAll` + `succlAllReduce`（相邻对 cards 1+2）**：
   init 成功（rc=0，UserRank 正确 0/1），但 `succlAllReduce`（Float32/Sum/in-place）
   返回 `SUCCL_INVALID_USAGE(5)`，输出缓冲不变；128 MiB "median 0.057 ms" 为
   未执行假象。
2. **同一调用序列（跨根对 cards 1+3）**：进程段错误（SIGSEGV）。
3. **标准多进程路线**：rank0 `succlGetUniqueId` 写文件、rank1 读入，
   双进程各自 `succlCommInitRank(comm, 2, uid, rank, NULL)`（SUPA_VISIBLE_DEVICES
   各限一卡、Float32 求和 AllReduce）：**bootstrap 无限期挂死**（>5 分钟无任何
   返回，rank 进程无法结束）。

复现要点：容器内 source `brsw_set_env.sh` 后
`LD_LIBRARY_PATH` 追加 `succl/lib/x86_64-linux-gnu`；
API 绑定：`succlAllReduce(send, recv, count, 9, 0, comm, stream, NULL)`，
stream 为 `suStreamCreate` 的设备流。

**请求**：提供 libsuccl 受支持的用法说明（单进程多卡是否支持？
多进程 bootstrap 需要哪些环境变量/网络配置？），或修复上述三个路径。
在该栈上集合通信无法测量，Toolkit 未注册任何 succl Case。
