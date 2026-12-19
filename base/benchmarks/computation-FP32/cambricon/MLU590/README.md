# Cambricon MLU590 · computation-FP32

Bounded single-rank `torch.mm` (8192³, float32) qualification on torch_mlu
1.32.2 / NeuWare (CNToolkit 6.x, CNNL 2.2.x). Correctness is checked against a
CPU float64 reference on three small shapes and on the fixed row/column
cross-product of the measurement shape; the run measures synchronized
per-iteration GFLOPS through the shared bounded lifecycle.

- Device path: `torch.mlu` (PrivateUse1 registered by the torch_mlu plugin),
  device `mlu:0`, one mounted `/dev/cambricon_devN` per rank plus the
  `/dev/cambricon_ctl` and `/dev/cambricon_gdr` nodes.
- Calibration (2026-12-14, HWJ_0 card 0): 17.43 ms per 8192³ iteration,
  63.09 TFLOPS steady; `ITERS=1032` targets ~18 s, above the 15 s floor.
- Correctness probe (2026-12-14): all three small shapes pass the 1e-4 budget
  with relative error ≤ 1.1e-7 — the CNNL fp32 matmul passes the verified
  numerical contract (contrast: the Biren SUDNN fp32 path failed it at
  1.3e-3 and stays unregistered there).
- Evidence boundary: this case certifies the measured GEMM path on this stack,
  not internal accumulator behaviour; adjacent precisions are registered
  separately only after passing their own probe (docs/cambricon/validation.md).
