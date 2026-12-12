# Biren BR166 · computation-BF16

Bounded single-rank `torch.mm` (8192³, bfloat16) qualification on torch-br
1.8.7.20800 / SUPA 1.12.0.2. Correctness uses the shared verified-case contract
(CPU float64 reference, `atol=rtol=8e-3`), and the run measures synchronized
per-iteration TFLOPS through the bounded lifecycle.

- Device path: `torch.supa` (PrivateUse1), device `supa:0`.
- Calibration (2026-12-01, BR_0 card_1): 15.6 ms per 8192³ iteration,
  70.3 TFLOPS steady; `ITERS=1200` targets ~18.8 s, above the 15 s floor.
- Evidence boundary: measured GEMM path only; fp16/fp64/tf32/int8 remain
  unregistered on this stack (docs/biren/validation.md).
