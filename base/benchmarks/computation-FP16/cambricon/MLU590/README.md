# Cambricon MLU590 · computation-FP16

Bounded single-rank `torch.mm` (8192³, float16) qualification on torch_mlu
1.32.2 / NeuWare. Correctness is checked against a CPU float64 reference on
five small shapes and on the fixed row/column cross-product of the
measurement shape; the run measures synchronized per-iteration GFLOPS
through the shared bounded lifecycle.

- Device path: `torch.mlu` (PrivateUse1 registered by the torch_mlu plugin),
  device `mlu:0`, one mounted `/dev/cambricon_devN` per rank plus the
  `/dev/cambricon_ctl` and `/dev/cambricon_gdr` nodes.
- Probe (2026-12-15, HWJ_0): the five Base small shapes pass the 1e-3 budget
  (max abs err 7.8e-3 on |ref| ~ 8, i.e. within atol+rtol*|ref|); the 8192
  measurement-shape sampled diagonal passes as well (max abs 4.2e-2 on
  |ref| ~ 256). fp16 matmul accumulates in fp32 on this stack.
- Evidence boundary: this case certifies the measured GEMM path on this
  stack, not internal accumulator behaviour.
