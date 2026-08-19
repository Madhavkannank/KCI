# Reproducible Experiment Log

Every entry in this log contains full traceability fields matching exact code, configuration, hardware, commit hash, and ground-truth checkpoint measurements.

---

## Experiment Record: EXP-001 (Primary Baseline - Ignore Index Policy)

* **Experiment ID**: `EXP-001`
* **Date / Time**: `2026-08-19 16:03:00 IST`
* **Git Commit Hash**: `216d823248828d90b226191baeedeb626f6a38a2`
* **Config File Path**: [`configs/fpn_efficientnet_b4.yaml`](file:///c:/Users/madha/OneDrive/Desktop/sih/configs/fpn_efficientnet_b4.yaml)
* **Dataset & Version**: `dacl10k_v2_devphase` (derived 4-class target subset: Crack, Rust, Spalling, ExposedRebars; non-target mapped to `ignore_index = 255`)
* **Model & Checkpoint**: FPN + EfficientNet-B4 (`checkpoints/fpn_efficientnet_b4_best.pth`, size: 226.96 MB)
* **Random Seed**: `42`
* **Hardware**: NVIDIA GeForce RTX 3050 6GB Laptop GPU
* **Training Configuration**: Epochs: 5, Batch Size: 4 (Accum steps: 2, Effective Batch: 8), Res: 512x512, LR: 3e-4, Loss: Focal + Dice (ignore_index=255), AMP FP16.
* **Hardware Footprint**: Peak VRAM = **`3.12 GB`** (`3199.8 MB` / `3.1247758865356445 GB`, re-measured post-hoc under identical 512x512/batch-4 setup with whole-run cumulative `torch.cuda.max_memory_allocated`), Throughput = `~3.35 batches/sec`.

### Measured Ground-Truth Checkpoint Results (Validation Split - 975 Images)
* **Final Saved Epoch**: `5`
* **Best Validation mIoU**: **`0.4050`** (`0.40497795363187006`)
* **Validation Loss**: `0.2208` (`0.22082412064354104`)
* **Per-Class Metrics**:
  * **Rust**: IoU = **`0.4744`** (`0.47444684446201807`), Precision = `0.6926`, Recall = `0.6010`
  * **Spalling**: IoU = **`0.4495`** (`0.4494915754609053`), Precision = `0.7216`, Recall = `0.5438`
  * **Exposed Rebars**: IoU = **`0.3770`** (`0.37698064771474826`), Precision = `0.5447`, Recall = `0.5504`
  * **Crack**: IoU = **`0.3190`** (`0.3189927468898087`), Precision = `0.5311`, Recall = `0.4441`
* **Mean Precision**: `0.6225` | **Mean Recall**: `0.5348`

---

## Experiment Record: EXP-002 (Phase 3 Policy Comparison - Background Collapse)

* **Experiment ID**: `EXP-002`
* **Date / Time**: `2026-08-19 17:05:48 IST`
* **Git Commit Hash**: `aa59de6581e8d4dd95d16704ff5f506f8891010c`
* **Config File Path**: [`configs/fpn_efficientnet_b4_bg_collapse.yaml`](file:///c:/Users/madha/OneDrive/Desktop/sih/configs/fpn_efficientnet_b4_bg_collapse.yaml)
* **Dataset & Version**: `dacl10k_v2_devphase` (derived 4-class target subset; non-target collapsed to `background = 0`)
* **Model & Checkpoint**: FPN + EfficientNet-B4 (`checkpoints/fpn_efficientnet_b4_bg_collapse.pth`, size: 226.96 MB)
* **Random Seed**: `42`
* **Hardware**: NVIDIA GeForce RTX 3050 6GB Laptop GPU
* **Training Configuration**: Epochs: 5, Batch Size: 4 (Accum steps: 2, Effective Batch: 8), Res: 512x512, LR: 3e-4, Loss: Focal + Dice (ignore_index=None), AMP FP16.
* **Exhaustive Mask Verification**: Audited **ALL 7,910 mask PNG files** in `data/masks_bg_collapse/`. Global unique pixel values present across all 7,910 files: **`[0, 1, 2, 3, 4]`** (Zero leakers / ignore values found; 100% clean collapse to background `0`).

### Measured Ground-Truth Checkpoint Results (Validation Split - 975 Images)
* **Final Saved Epoch**: `4`
* **Best Validation mIoU**: **`0.3310`** (`0.3310118591873204`)
* **Validation Loss**: `0.2359` (`0.23589410182410427`)
* **Per-Class Metrics**:
  * **Exposed Rebars**: IoU = **`0.3730`** (`0.3729864201402834`), Precision = `0.5314`, Recall = `0.5557`
  * **Spalling**: IoU = **`0.3587`** (`0.3586884102914193`), Precision = `0.6783`, Recall = `0.4322`
  * **Rust**: IoU = **`0.3315`** (`0.3314810231648011`), Precision = `0.6979`, Recall = `0.3870`
  * **Crack**: IoU = **`0.2607`** (`0.2606822851253457`), Precision = `0.4536`, Recall = `0.3800`
* **Mean Precision**: `0.5903` | **Mean Recall**: `0.4388`

---

## Experiment Record: EXP-004 (Phase 6 Resolution Scaling - 640x640)

* **Experiment ID**: `EXP-004`
* **Date / Time**: `2026-08-19 19:48:55 IST`
* **Git Commit Hash**: `602acb423f00322b1a1e8ec526f4e3832987755f`
* **Config File Path**: [`configs/fpn_efficientnet_b4_res640.yaml`](file:///c:/Users/madha/OneDrive/Desktop/sih/configs/fpn_efficientnet_b4_res640.yaml)
* **Dataset & Version**: `dacl10k_v2_devphase` (derived 4-class target subset: Crack, Rust, Spalling, ExposedRebars; non-target mapped to `ignore_index = 255`)
* **Model & Checkpoint**: FPN + EfficientNet-B4 (`checkpoints/fpn_efficientnet_b4_res640_best.pth`, size: 226.96 MB)
* **Random Seed**: `42`
* **Hardware**: NVIDIA GeForce RTX 3050 6GB Laptop GPU
* **Training Configuration**: Epochs: 5, Batch Size: 4 (Accum steps: 2, Effective Batch: 8), Res: 640x640, LR: 3e-4, Loss: Focal + Dice (ignore_index=255), AMP FP16.
* **VRAM Fallback Steps**: **0 fallback steps required** (batch size 4 fits comfortably in 6GB VRAM at 640x640 with FP16 AMP).
* **Hardware Footprint**: Peak VRAM = **`4.70 GB`** (`4807.8 MB` / `4.6951069831848145 GB`, measured via whole-run cumulative `torch.cuda.max_memory_allocated`), Throughput = `~2.21 batches/sec`.

### Measured Ground-Truth Checkpoint Results (Validation Split - 975 Images)
* **Final Saved Epoch**: `5`
* **Best Validation mIoU**: **`0.4215`** (`0.4215172940327325`)
* **Validation Loss**: `0.2111` (`0.21110198809646002`)
* **Per-Class Metrics**:
  * **Rust**: IoU = **`0.4886`** (`0.4885553881248476`), Precision = `0.6822`, Recall = `0.6325`
  * **Spalling**: IoU = **`0.4648`** (`0.46482298799338234`), Precision = `0.6941`, Recall = `0.5846`
  * **Exposed Rebars**: IoU = **`0.3869`** (`0.38694053206891443`), Precision = `0.5048`, Recall = `0.6237`
  * **Crack**: IoU = **`0.3458`** (`0.3457502679437856`), Precision = `0.5936`, Recall = `0.4530`
* **Mean Precision**: `0.6187` | **Mean Recall**: `0.5734`

---

## Experiment Record: EXP-005 (Phase 10 Secondary Comparison Track - YOLO11n-Seg)

* **Experiment ID**: `EXP-005`
* **Date / Time**: `2026-08-19 20:41:00 IST`
* **Git Commit Hash**: `c755268aef4f7661a7740d395fa0c0d94db3ee45`
* **Config File Path**: [`configs/yolo_seg.yaml`](file:///c:/Users/madha/OneDrive/Desktop/sih/configs/yolo_seg.yaml)
* **Dataset & Version**: `dacl10k_yolo` (YOLO polygon format normalized `<class_id> x1 y1 ... xn yn`, 4 target classes)
* **Model & Checkpoint**: Ultralytics YOLO11n-Seg (`runs/segment/runs/segment/yolo11n_seg_dacl10k/weights/best.pt`, size: **`5.71 MB`**, ~2.9M params)
* **Random Seed**: `42`
* **Hardware**: NVIDIA GeForce RTX 3050 6GB Laptop GPU
* **Training Configuration**: Epochs: 5, Batch Size: 8, Res: 640x640, LR: 0.001, Optimizer: AdamW, AMP FP16.
* **Hardware Footprint**: Peak VRAM = **`1.51 GB`** (whole-run cumulative `torch.cuda.max_memory_allocated`), Inference Latency = **`11.63 ms/image`** (**~86.0 FPS** benchmarked over 100 runs).

### Measured Ground-Truth Checkpoint Results (Validation Split - 975 Images)
* **Instance Mask mAP50(M)**: **`0.0875`** (`8.75%`)
* **Instance Mask mAP50-95(M)**: **`0.0318`** (`3.18%`)
* **Bounding Box mAP50(B)**: **`0.1950`** (`19.50%`)
* **Bounding Box mAP50-95(B)**: **`0.0861`** (`8.61%`)
* **Per-Class Instance Mask mAP50(M)**:
  * **Rust**: `0.0656` (`6.56%`)
  * **Spalling**: `0.0460` (`4.60%`)
  * **Crack**: `0.0138` (`1.38%`)
  * **Exposed Rebars**: `0.0020` (`0.20%`)
* **Licensing & Deployment Notes**: Ultralytics is licensed under **AGPL-3.0** (or proprietary commercial enterprise license). Open-source deployments must provide complete source code under AGPL-3.0.
