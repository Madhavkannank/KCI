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
