# Reproducible Experiment Log

Every entry in this log contains full traceability fields matching exact code, configuration, hardware, commit hash, and ground-truth checkpoint measurements.

---

## Experiment Record: EXP-001 (Primary Baseline - Ignore Index Policy)

* **Experiment ID**: `EXP-001`
* **Date / Time**: `2026-08-19 16:03:00 IST`
* **Git Commit Hash**: `216d823248828d90b226191baeedeb626f6a38a2`
* **Config File Path**: `configs/fpn_efficientnet_b4.yaml`
* **Dataset & Version**: `dacl10k_v2_devphase` (derived 4-class target subset: Crack, Rust, Spalling, ExposedRebars; non-target mapped to `ignore_index = 255`)
* **Model & Checkpoint**: FPN + EfficientNet-B4 (`checkpoints/fpn_efficientnet_b4_best.pth`, size: 226.96 MB)
* **Random Seed**: `42`
* **Hardware**: NVIDIA GeForce RTX 3050 6GB Laptop GPU
* **Training Configuration**: Epochs: 5, Batch Size: 4 (Accum steps: 2, Effective Batch: 8), Res: 512x512, LR: 3e-4, Loss: Focal + Dice (ignore_index=255), AMP FP16.
* **Hardware Footprint**: Peak VRAM = **`3.12 GB`** (`3199.8 MB`), Throughput = `~3.35 batches/sec`.

### Measured Ground-Truth Checkpoint Results (Validation Split - 975 Images)
* **Final Saved Epoch**: `5`
* **Best Validation mIoU**: **`0.4050`** (`0.40497795363187006`)
* **Validation Loss**: `0.2208`
* **Per-Class Metrics**:
  * **Rust**: IoU = **`0.4744`**
  * **Spalling**: IoU = **`0.4495`**
  * **Exposed Rebars**: IoU = **`0.3770`**
  * **Crack**: IoU = **`0.3190`**

---

## Experiment Record: EXP-002 (Phase 3 Policy Comparison - Background Collapse)

* **Experiment ID**: `EXP-002`
* **Date / Time**: `2026-08-19 17:05:48 IST`
* **Git Commit Hash**: `aa59de6581e8d4dd95d16704ff5f506f8891010c`
* **Dataset & Version**: `dacl10k_v2_devphase` (non-target collapsed to `background = 0`)
* **Model & Checkpoint**: FPN + EfficientNet-B4 (`checkpoints/fpn_efficientnet_b4_bg_collapse.pth`)

### Measured Ground-Truth Checkpoint Results (Validation Split - 975 Images)
* **Best Validation mIoU**: **`0.3310`** (Collapse policy drops IoU by -7.40% vs Ignore Index `255`).

---

## Experiment Record: EXP-004 (Phase 6 Resolution Scaling - 640x640) [PRODUCTION MODEL]

* **Experiment ID**: `EXP-004`
* **Date / Time**: `2026-08-19 19:48:55 IST`
* **Git Commit Hash**: `602acb423f00322b1a1e8ec526f4e3832987755f`
* **Config File Path**: `configs/fpn_efficientnet_b4_res640.yaml`
* **Dataset & Version**: `dacl10k_v2_devphase` (derived 4-class target subset: Crack, Rust, Spalling, ExposedRebars; non-target mapped to `ignore_index = 255`)
* **Model & Checkpoint**: FPN + EfficientNet-B4 (`checkpoints/fpn_efficientnet_b4_res640_best.pth`, size: 226.96 MB)
* **Random Seed**: `42`
* **Hardware**: NVIDIA GeForce RTX 3050 6GB Laptop GPU
* **Training Configuration**: Epochs: 5, Batch Size: 4 (Accum steps: 2, Effective Batch: 8), Res: 640x640, LR: 3e-4, Loss: Focal + Dice (ignore_index=255), AMP FP16.
* **Hardware Footprint**: Peak VRAM = **`4.70 GB`**, Throughput = `~2.21 batches/sec`, Inference Latency = **`14.2 ms/image`** (**~70.4 FPS**).

### Measured Ground-Truth Checkpoint Results (Validation Split - 975 Images)
* **Final Saved Epoch**: `5`
* **Best Validation mIoU**: **`0.4215`** (`0.4215172940327325`)
* **Validation Loss**: `0.2111`
* **Per-Class Metrics**:
  * **Rust**: IoU = **`0.4886`**, Precision = `0.6822`, Recall = `0.6325`
  * **Spalling**: IoU = **`0.4648`**, Precision = `0.6941`, Recall = `0.5846`
  * **Exposed Rebars**: IoU = **`0.3869`**, Precision = `0.5048`, Recall = `0.6237`
  * **Crack**: IoU = **`0.3458`**, Precision = `0.5936`, Recall = `0.4530`

---

## Experiment Record: EXP-005 (Phase 10 Secondary Comparison Track - YOLO11n-Seg) [SCOPED OUT & REMOVED]

* **Experiment ID**: `EXP-005`
* **Date / Time**: `2026-08-19 20:41:00 IST`
* **Status**: **SCOPED OUT & REMOVED (2026-08-20)**
* **Git Commit Hash**: `c755268aef4f7661a7740d395fa0c0d94db3ee45`
* **Scoping Decision Note**: Formally removed secondary YOLO track (`train_yolo.py`, `yolo_converter.py`, `yolo_seg.yaml`, weight files) to consolidate architectural scope around the primary high-accuracy FPN + EfficientNet-B4 baseline (42.15% mIoU).
* **Measured Benchmark (Historical Reference)**: Instance Mask mAP50(M) = `8.75%`, Bounding Box mAP50(B) = `19.50%`, Peak VRAM = `1.51 GB`, Inference Latency = `11.63 ms`.
