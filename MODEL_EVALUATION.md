# Model Evaluation & Benchmark Results

This document records per-class segmentation metrics, inference latency, memory footprint, and comparative benchmarks. All reported numbers are directly verified against stored checkpoint state (`torch.load`).

---

## Phase 3 Policy Comparison Benchmark (Validation Split - 975 Images)

| Exp ID | Preprocessing Policy | Input Res | Overall mIoU | Crack IoU | Rust IoU | Spalling IoU | ExposedRebars IoU | Latency (ms) | Peak VRAM | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **EXP-001** | **Ignore Index (`255`)** | 512x512 | **0.4050** | **0.3190** | **0.4744** | **0.4495** | **0.3770** | ~14.2 ms | 3.2 GB | **SELECTED** |
| **EXP-002** | Background Collapse (`0`) | 512x512 | 0.3310 | 0.2607 | 0.3315 | 0.3587 | 0.3730 | ~14.2 ms | 3.2 GB | REJECTED |

---

## Side-by-Side Impact Analysis (EXP-001 vs EXP-002)

| Target Defect Class | EXP-001 (Ignore Index) | EXP-002 (Collapse BG) | Absolute Variance ($\Delta$) | Observations |
| :--- | :--- | :--- | :--- | :--- |
| **Overall mIoU** | **0.4050** | 0.3310 | **+7.40%** | Ignore Index policy significantly outperforms Background Collapse. |
| **Rust** | **0.4744** | 0.3315 | **+14.29%** | Massive drop under background collapse due to gradient conflict with weathering. |
| **Spalling** | **0.4495** | 0.3587 | **+9.08%** | Severe drop under background collapse due to cavity/formwork background confusion. |
| **Crack** | **0.3190** | 0.2607 | **+5.83%** | Crack IoU degrades under background collapse as fine lines get penalized as background. |
| **Exposed Rebars** | **0.3770** | 0.3730 | **+0.40%** | Rebar performance remains stable due to distinct metallic visual contrast. |

---

## Metric Precision Details (Ground Truth Checkpoints)

### EXP-001 (`checkpoints/fpn_efficientnet_b4_best.pth`)
* **mIoU**: `0.40497795363187006` (~0.4050)
* **Crack**: IoU `0.3190` | Precision `0.5311` | Recall `0.4441`
* **Rust**: IoU `0.4744` | Precision `0.6926` | Recall `0.6010`
* **Spalling**: IoU `0.4495` | Precision `0.7216` | Recall `0.5438`
* **ExposedRebars**: IoU `0.3770` | Precision `0.5447` | Recall `0.5504`

### EXP-002 (`checkpoints/fpn_efficientnet_b4_bg_collapse.pth`)
* **mIoU**: `0.3310118591873204` (~0.3310)
* **Crack**: IoU `0.2607` | Precision `0.4536` | Recall `0.3800`
* **Rust**: IoU `0.3315` | Precision `0.6979` | Recall `0.3870`
* **Spalling**: IoU `0.3587` | Precision `0.6783` | Recall `0.4322`
* **ExposedRebars**: IoU `0.3730` | Precision `0.5314` | Recall `0.5557`
