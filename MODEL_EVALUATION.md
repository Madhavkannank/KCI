# Model Evaluation & Benchmark Results

This document records per-class segmentation metrics, inference latency, memory footprint, and comparative benchmarks.

## Per-Class Segmentation Performance (Validation Split)

| Model Architecture | Input Res | Overall mIoU | Crack IoU | Rust IoU | Spalling IoU | ExposedRebars IoU | Latency (ms) | Peak VRAM |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **FPN + EfficientNet-B4** | 512x512 | **0.4050** | 0.3190 | 0.4744 | 0.4495 | 0.3770 | ~14.2 ms | 3.2 GB |
| **YOLO26-Seg** | 640x640 | *Pending Phase 10* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* |

---

## Evaluation Benchmark Invariants
1. Evaluated strictly on the 975 validation images of `dacl10k`.
2. Metrics reported separately for each target class without hiding weak class performance behind aggregate means.
3. Published `dacl10k` full 19-class benchmark scores serve as context only; 4-class results are reported on the derived target benchmark setup.
