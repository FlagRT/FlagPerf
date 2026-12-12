# Biren BR166 · computation-FP32

Bounded single-rank `torch.mm` (8192³, float32) qualification on torch-br
1.8.7.20800 / SUPA 1.12.0.2. Correctness is checked against a CPU float64
reference on five small shapes and on the fixed row/column cross-product of the
measurement shape; the run measures synchronized per-iteration GFLOPS through
the shared bounded lifecycle.

- Device path: `torch.supa` (PrivateUse1), device `supa:0`, one mounted
  `/dev/biren/card_N` per rank.
- Calibration (2026-12-01, BR_0 card_1): 25.1 ms per 8192³ iteration,
  43.8 TFLOPS steady; `ITERS=720` targets ~18 s, above the 15 s floor.
- Evidence boundary: this case certifies the measured GEMM path on this stack,
  not internal accumulator behaviour; adjacent precisions are registered
  separately only after passing their own probe (docs/biren/validation.md).
