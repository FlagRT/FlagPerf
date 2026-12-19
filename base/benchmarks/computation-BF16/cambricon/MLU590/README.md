# Cambricon MLU590 · computation-BF16

Bounded single-rank `torch.mm` (8192³, bfloat16) qualification on torch_mlu
1.32.2 / NeuWare. Correctness is checked against a CPU float64 reference on
five small shapes and on the fixed row/column cross-product of the measurement
shape; the run measures synchronized per-iteration GFLOPS through the shared
bounded lifecycle.

- Device path: `torch.mlu` (PrivateUse1 registered by the torch_mlu plugin),
  device `mlu:0`, one mounted `/dev/cambricon_devN` per rank plus the
  `/dev/cambricon_ctl` and `/dev/cambricon_gdr` nodes.
- Calibration (2026-12-14, HWJ_0 card 0): 4.80 ms per 8192³ iteration,
  229.08 TFLOPS steady; `ITERS=3750` targets ~18 s, above the 15 s floor.
- Correctness probe (2026-12-14): all five small shapes pass the 8e-3 budget
  with relative error ≤ 6.1e-3.
- Evidence boundary: this case certifies the measured GEMM path on this stack,
  not internal accumulator behaviour; adjacent precisions are registered
  separately only after passing their own probe (docs/cambricon/validation.md).
