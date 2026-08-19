# Model Evaluation & Benchmark Results

This document records per-class segmentation metrics, inference latency, memory footprint, and comparative benchmarks. All reported numbers are directly verified against stored checkpoint state (`torch.load`).

---

## 5-Epoch Benchmark Comparison Matrix (Validation Split - 975 Images)

| Exp ID | Preprocessing Policy | Input Res | Overall mIoU | Crack IoU | Rust IoU | Spalling IoU | ExposedRebars IoU | Peak VRAM | Training Throughput | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **EXP-001** | Ignore Index (`255`) | 512x512 | **0.4050** | 0.3190 | 0.4744 | 0.4495 | 0.3770 | **3.12 GB** | **~3.35 b/s** | Baseline |
| **EXP-002** | Background Collapse (`0`) | 512x512 | 0.3310 | 0.2607 | 0.3315 | 0.3587 | 0.3730 | 3.12 GB | ~3.35 b/s | Rejected (Policy) |
| **EXP-004** | **Ignore Index (`255`)** | **640x640** | **`0.4215`** | **`0.3458`** | **`0.4886`** | **`0.4648`** | **`0.3869`** | **4.70 GB** | ~2.21 b/s | **SELECTED (Best Model)** |

---

## Resolution Trade-Off Analysis: EXP-001 (512×512) vs EXP-004 (640×640)

| Metric / Parameter | EXP-001 (512×512) | EXP-004 (640×640) | Absolute Delta ($\Delta$) | Engineering Trade-Off Analysis |
| :--- | :--- | :--- | :--- | :--- |
| **Overall mIoU** | `0.4050` (40.50%) | **`0.4215`** (42.15%) | **`+1.65%`** | **Solid accuracy gain across all 4 defect classes.** |
| **Crack IoU** | `0.3190` (31.90%) | **`0.3458`** (34.58%) | **`+2.68%`** | Largest relative gain (+8.39%); thin cracks benefit strongly from finer spatial sampling. |
| **Rust IoU** | `0.4744` (47.44%) | **`0.4886`** (48.86%) | **`+1.41%`** | Improved rust boundary delineation. |
| **Spalling IoU** | `0.4495` (44.95%) | **`0.4648`** (46.48%) | **`+1.53%`** | Better concrete edge delineation and cavity separation. |
| **Exposed Rebars IoU** | `0.3770` (37.70%) | **`0.3869`** (38.69%) | **`+1.00%`** | Rebar recall jumped from `55.04%` to `62.37%` (+7.33%). |
| **Peak GPU VRAM** | **`3.12 GB`** (52.0% of 6GB) | **`4.70 GB`** (78.3% of 6GB) | **`+1.58 GB`** (+50.6% VRAM) | Higher memory footprint, but fits safely within 6GB hardware limit without OOM. |
| **Training Speed** | **`~3.35 batches/sec`** (~10 min/ep) | `~2.21 batches/sec` (~14 min/ep) | **`-34.0%` speed penalty** | Acceptable trade-off for +1.65% mIoU accuracy gain. |

---

## Metric Precision Details (Ground Truth Checkpoints via `torch.load`)

### EXP-004 (`checkpoints/fpn_efficientnet_b4_res640_best.pth`)
* **mIoU**: `0.4215172940327325` (~`0.4215` / **42.15%**)
* **Crack**: IoU `0.3458` | Precision `0.5936` | Recall `0.4530`
* **Rust**: IoU `0.4886` | Precision `0.6822` | Recall `0.6325`
* **Spalling**: IoU `0.4648` | Precision `0.6941` | Recall `0.5846`
* **ExposedRebars**: IoU `0.3869` | Precision `0.5048` | Recall `0.6237`
* **Mean Precision**: `0.6187` | **Mean Recall**: `0.5734`
* **Validation Loss**: `0.2111`
* **Peak VRAM**: `4.6951 GB` (~`4.70 GB`)
