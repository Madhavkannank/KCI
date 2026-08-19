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
