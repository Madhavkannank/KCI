# Architectural & Design Decisions — Decision Log

## Decision 001: Selection of 4 Target Classes for Derived Subset
* **Date**: 2026-08-19
* **Status**: APPROVED
* **Context**: Problem statement T8-P4 targets critical structural defects in civil infrastructure. dacl10k contains 19 semantic classes.
* **Decision**: Focus primary quantitative segmentation baseline on **Crack**, **Rust**, **Spalling**, and **Exposed Rebars**.
* **Rationale**: These 4 classes directly govern structural load capacity and corrosion degradation in concrete and steel bridges. Remaining 15 classes are retained in raw metadata.

---

## Decision 002: Baseline Model Architecture Choice (FPN + EfficientNet-B4)
* **Date**: 2026-08-19
* **Status**: APPROVED
* **Context**: Segmentation requires high spatial accuracy for fine cracks and spalling boundaries while running within 6 GB VRAM on an RTX 3050 GPU.
* **Decision**: Use Feature Pyramid Network (FPN) with `efficientnet-b4` encoder from `segmentation_models_pytorch`.
* **Rationale**: FPN multi-scale feature fusion preserves fine crack details better than standard U-Net backbones, and EfficientNet-B4 offers superior accuracy-to-parameter ratio under VRAM constraints.

---

## Decision 003: Non-Target Class Handling (Ignore Index Policy Selection)
* **Date**: 2026-08-19
* **Status**: APPROVED (Validated by Phase 3 EXP-001 vs EXP-002 Benchmark)
* **Context**: dacl10k contains 15 non-target classes (e.g. `Efflorescence`, `Cavity`, `Weathering`, `Graffiti`). We evaluated two preprocessing policies under identical hyperparameters (seed 42, resolution 512x512, 5 epochs, lr 3e-4):
  * **Variant A (EXP-001)**: Map non-target classes to `ignore_index = 255`.
  * **Variant B (EXP-002)**: Collapse non-target classes to `background = 0`.
* **Experimental Result**:
  * Overall mIoU: **Variant A (0.4050 / 40.50%)** vs **Variant B (0.3310 / 33.10%)** ($\Delta = +7.40\%$).
  * Crack IoU: **0.3190** (Variant A) vs **0.2607** (Variant B) ($\Delta = +5.83\%$).
  * Rust IoU: **0.4744** (Variant A) vs **0.3315** (Variant B) ($\Delta = +14.29\%$).
  * Spalling IoU: **0.4495** (Variant A) vs **0.3587** (Variant B) ($\Delta = +9.08\%$).
  * Exposed Rebars IoU: **0.3770** (Variant A) vs **0.3730** (Variant B) ($\Delta = +0.40\%$).
* **Decision**: Adopt **Variant A (Ignore Index `255`)** as the permanent preprocessing policy.
* **Rationale**: Collapsing non-target structural anomalies (`Weathering`, `Efflorescence`, `Cavity`, `Graffiti`) into background (`0`) penalizes the network for recognizing structural textures, leading to severe gradient conflict and significant IoU drops across all target defect classes. Ignore index (`255`) isolates supervision to verified target classes without gradient contamination.

---

## Decision 004: Fully Deterministic Risk Engine
* **Date**: 2026-08-19
* **Status**: APPROVED
* **Context**: Risk scoring must be transparent, explainable, and reproducible for engineering audits.
* **Decision**: Risk scoring is executed by a deterministic mathematical rule engine based on defect area, class severity weights, and compounding co-occurrence multipliers. External LLMs/APIs are excluded from core evaluation.

---

## Decision 005: Input Resolution Selection (512×512 vs 640×640 Resolution Scaling)
* **Date**: 2026-08-19
* **Status**: APPROVED (Validated by Phase 6 EXP-001 vs EXP-004 Benchmark)
* **Context**: Evaluated input image resolution trade-off between standard 512×512 and 640×640 on the FPN + EfficientNet-B4 baseline under otherwise identical hyperparameters (seed 42, 5 epochs, lr 3e-4, batch 4, accum 2, ignore_index 255):
  * **512×512 (EXP-001)**: Baseline resolution.
  * **640×640 (EXP-004)**: High-resolution spatial scaling track.
* **Measured Ground-Truth Experimental Results**:
  * Overall mIoU: **0.4215 (42.15%)** at 640×640 vs **0.4050 (40.50%)** at 512×512 ($\Delta = +1.65\%$, +4.07% relative gain).
  * Crack IoU: **0.3458** (640×640) vs **0.3190** (512×512) ($\Delta = +2.68\%$, +8.39% relative gain; Crack Precision improved from 53.11% to 59.36%).
  * Rust IoU: **0.4886** (640×640) vs **0.4744** (512×512) ($\Delta = +1.41\%$).
  * Spalling IoU: **0.4648** (640×640) vs **0.4495** (512×512) ($\Delta = +1.53\%$).
  * Exposed Rebars IoU: **0.3869** (640×640) vs **0.3770** (512×512) ($\Delta = +1.00\%$; Rebar Recall jumped from 55.04% to 62.37%).
  * Validation Loss: **0.2111** (640×640) vs **0.2208** (512×512).
* **Hardware Footprint & Resource Trade-Off**:
  * **Peak VRAM**: **4.70 GB** at 640×640 (78.3% of 6GB RTX 3050) vs **3.12 GB** at 512×512 (52.0% of 6GB) ($\Delta = +1.58\text{ GB}$, +50.6% memory overhead).
  * **Training Throughput**: **~2.21 batches/sec** (~14.1 min/epoch) at 640×640 vs **~3.35 batches/sec** (~10.1 min/epoch) at 512×512 (-34.0% throughput penalty).
* **Decision**: Adopt **640×640 resolution (`checkpoints/fpn_efficientnet_b4_res640_best.pth`)** as the primary production model resolution.
* **Rationale**: The +1.65% overall mIoU gain and particularly the substantial +2.68% IoU / +6.25% precision jump on thin cracks (`Crack` being the most structurally critical and fine-grained defect) strongly justifies the +1.58 GB VRAM overhead and 34% training throughput reduction, while remaining comfortably within the 6.0 GB physical VRAM limit of the development GPU.

---

## Decision 006: Architecture Hierarchy (Primary FPN vs Secondary YOLO-Seg) & Licensing Strategy
* **Date**: 2026-08-19
* **Status**: APPROVED (Validated by Phase 10 EXP-005 Benchmark)
* **Context**: Evaluated the role of YOLO11n-Seg instance segmentation vs FPN + EfficientNet-B4 semantic segmentation across civil infrastructure defect characteristics, inference latency, memory footprint, and deployment licensing.
* **Benchmark Evidence**:
  * **Segmentation Quality**: FPN achieves **42.15% mIoU** with superior pixel-dense delineation across thin meandering cracks (34.58% IoU) and large overlapping rust zones (48.86% IoU). YOLO11n-Seg achieves **8.75% mAP50(M)** due to box-proposal anchor limitations on continuous non-object texture defects.
  * **Speed & Footprint**: YOLO11n-Seg is **40x smaller on disk** (5.71 MB vs 226.96 MB) and runs at **11.63 ms / frame (~86 FPS)** vs FPN's 14.2 ms / frame (~70 FPS), requiring only **1.51 GB VRAM**.
  * **Licensing**: FPN is licensed under permissive **MIT / Apache-2.0** (clean for proprietary integration), whereas Ultralytics YOLO is licensed under copyleft **AGPL-3.0** (requiring full source disclosure or commercial enterprise licensing).
* **Decision**:
  1. **Primary Production Model**: Retain **FPN + EfficientNet-B4 (640×640)** as the core defect inspection and severity scoring engine for the live dashboard, FastAPI backend, and engineering inspection reports.
  2. **Secondary Track**: Position **YOLO11n-Seg** as an optional lightweight edge deployment track for ultra-low-power devices / drone feeds where memory and storage are heavily constrained.
  3. **Licensing Compliance**: Prototype uses permissive FPN for core inspection to avoid viral AGPL-3.0 licensing constraints in commercial enterprise environments.
