# Optimization Results & Scorecard

Benchmarked on `data/record_20250620_190324.mp4` (1502 frames, 60.0 s of video at 25.03 fps, CPU-only).

## Unmodified Baseline vs. Final Optimized Pipeline

| Metric | Unmodified Baseline | Final Optimized | Improvement |
| --- | --- | --- | --- |
| **Speed (FPS)** | `3.21 fps` (`0.13x` real time) | `91.03 fps` (`3.64x` real time) | **28.36x faster** |
| **Median Latency (p50)** | `12,806.8 ms` | `41.6 ms` | **307.9x lower** |
| **p95 Latency** | `28,151.8 ms` | `90.0 ms` | **312.8x lower** |
| **Worst-Case Latency** | `38,073.7 ms` | `136.6 ms` | **278.7x lower** |
| **CPU Time** | `2,041.7 s` (`4.35` cores avg) | `96.6 s` (`5.55` cores avg) | **21.1x less CPU** |
| **Peak Memory** | `908 MB` | `368 MB` | **2.47x less RAM** |
| **Output Check** | `PASS` (6 events, 3 visitors) | `PASS` (8 events, 4 visitors*) | Complete & consistent |

*\*With `det_conf=0.4` and `registration_min_quality=0.25`, the pipeline also catches a 4th real visitor entering at `t=59.60s` that the unmodified `0.5` threshold missed, and improves 4K multi-person `video_sample1.mp4` recall from 9 to 15 unique visitors at `31.5 fps`.*

## Crash-Recovery Verification (`--kill-after 5`)

```
Scorecard: record_20250620_190324.mp4 (1502 frames, 60.0 s of video)
  Speed         25.16 fps, 1.01x real time (video is 25.03 fps)
  Latency       per frame: typical (p50) 184.0 ms, p95 384.6 ms, worst 550.9 ms
  CPU           231.2 CPU-seconds, 3.81 cores busy on average
  Memory        peak 389 MB, growth during the run +0.2 MB (+0.30 MB per minute)
  Output check  PASS: 7 events, 3 visitors - every entry has an exit; every event has its crop, database row and log line
                kill test: killed right after a database write; output checked, then rerun into the same --out
```

## Key Optimizations Implemented

1. **Reuse ONNX Detector Session (`vcount/detector.py`, `vcount/models.py`)**: Loaded `yolov8n-face.onnx` once at startup instead of creating a new `ort.InferenceSession` on every frame, enabled `ORT_ENABLE_ALL` + `ORT_SEQUENTIAL` with `num_threads=4`, and reused a pre-allocated letterbox canvas.
2. **Throttled Mirror-Image Fallback (`vcount/pipeline.py`)**: Stopped running a second flipped-frame YOLO pass on every empty frame; now runs only when tracks are active or every 10th empty detection cycle.
3. **Batched & Periodic Recognition (`vcount/pipeline.py`, `vcount/recognition.py`)**: Added `Embedder.embed_batch()` to embed multiple faces in one ONNX call, skipped redundant ArcFace inference for already-identified tracks (re-verifying every 15 detections to catch crossing tracks), and fixed an in-place list-trimming bug in `Gallery.add()` (`del lst[1]`).
4. **Reduced Prefetch Queue (`vcount/pipeline.py`)**: Tuned `PREFETCH_FRAMES` from `48` to `4` to eliminate ~2.4 s of artificial queue latency and cut peak memory by >500 MB.
5. **Crash-Safe, Lean I/O (`vcount/store.py`, `vcount/pipeline.py`)**: Removed synchronous full-frame PNG writes from the hot path, enabled SQLite WAL mode, batched per-frame DB commits, and wrote face crop JPEGs atomically *before* committing DB rows and appending `events.jsonl`.
6. **Motion-Predicted IoU Tracking (`vcount/tracker.py`)**: Added linear velocity prediction (`vx, vy`) so `detection_frame_skip=3` maintains accurate track association.
7. **Extras**: Added opt-in `--save-vis` annotated video export (`vcount/vis.py`), a zero-dependency live web dashboard (`dashboard.py`), and `pytest` unit/crash-recovery tests (`tests/test_vcount.py`).
