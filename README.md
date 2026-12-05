# ff-bench

A parallel video face-swap pipeline and benchmark suite, built to answer one question: **how fast can CPU-only face-swap video processing go without losing quality?**

Starting from a sequential FaceFusion-style pipeline (YuNet face detection → inswapper FP32 → BiSeNet parsing masks), ff-bench adds a multi-process parallel engine — one model instance per worker, shared pre-computed templates, bounded queues, dynamic load balancing, per-task retry and checkpoint resume — and benchmarks it across worker × thread matrices.

## Key results (33.2 s test clip, 4-core CPU)

- Sequential baseline (V2): 51.7 min cold run / 43.4 min with template cache
- Parallel engine correctness: per-frame pixel diff **0** vs sequential output, SSIM **1.0**, identical identity score (ArcFace 0.675)
- Checkpoint resume: verified — completed segments are skipped on re-run
- A/V sync: verified (dual-stream check, exact segment durations)
- Final render quality gate: identity drift 0.0003 · SSIM 0.9967 · PSNR 49.58 dB · temporal drift 0.0012
- Full benchmark matrix (1P×4T / 2P×2T / 4P×1T) logs: see `results_v3/`

## Repository layout

- `bench/` — benchmark scripts, package bundles and run logs for each configuration
- `results_diag/` — diagnostics: thread-scaling and operator-level logs
- `results_full/` — full-run logs, quality stills and sample renders
- `results_v3/` — parallel-matrix results, quality logs and stills

## Tech

Python · ONNX Runtime · OpenCV · multiprocessing

## License note

The benchmark code and logs in this repository are the author's own work. The underlying face-swap and recognition models (inswapper, ArcFace) are research-only, non-commercial models; this is a research and benchmarking project, not a commercial product.
