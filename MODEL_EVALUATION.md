# Model Evaluation & Benchmark Results

This document records per-class segmentation metrics, inference latency, memory footprint, and comparative benchmarks. All reported numbers are directly verified against stored checkpoint state.

## Per-Class Segmentation Performance (Validation Split - 975 Images)

| Exp ID | Model Architecture | Input Res | Overall mIoU | Crack IoU | Rust IoU | Spalling IoU | ExposedRebars IoU | Latency (ms) | Peak VRAM |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **EXP-001** | FPN + EfficientNet-B4 (Ignore Index 255) | 512x512 | **0.4050** | 0.3190 | 0.4744 | 0.4495 | 0.3770 | ~14.2 ms | 3.2 GB |
| **EXP-002** | FPN + EfficientNet-B4 (Collapse Background) | 512x512 | *Pending Phase 3* | *Pending* | *Pending* | *Pending* | *Pending* | ~14.2 ms | 3.2 GB |
| **EXP-003** | YOLO26-Seg | 640x640 | *Deferred* | *Deferred* | *Deferred* | *Deferred* | *Deferred* | *Deferred* | - |

---

## Metric Precision Details for EXP-001 (Ground Truth from `checkpoints/fpn_efficientnet_b4_best.pth`)
* **mIoU**: `0.40497795363187006` (~0.4050)
* **Crack IoU**: `0.3189927468898087` (~0.3190) | Precision: `0.5311` | Recall: `0.4441`
* **Rust IoU**: `0.47444684446201807` (~0.4744) | Precision: `0.6926` | Recall: `0.6010`
* **Spalling IoU**: `0.4494915754609053` (~0.4495) | Precision: `0.7216` | Recall: `0.5438`
* **ExposedRebars IoU**: `0.37698064771474826` (~0.3770) | Precision: `0.5447` | Recall: `0.5504`
* **Validation Loss**: `0.22082412064354104`
