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

## Decision 003: Non-Target Class Handling (Ignore Index Policy)
* **Date**: 2026-08-19
* **Status**: APPROVED (Subject to validation experiment in Phase 3)
* **Context**: dacl10k contains 15 non-target classes (e.g. `Efflorescence`, `Cavity`, `Weathering`). Treating them as true background penalizes the model during training.
* **Decision**: Map non-target classes to `ignore_index = 255` in baseline loss computation.
* **Rationale**: Prevents gradients from forcing known structural features into background representation while retaining target class supervision.

---

## Decision 004: Fully Deterministic Risk Engine
* **Date**: 2026-08-19
* **Status**: APPROVED
* **Context**: Risk scoring must be transparent, explainable, and reproducible for engineering audits.
* **Decision**: Risk scoring is executed by a deterministic mathematical rule engine based on defect area, class severity weights, and compounding co-occurrence multipliers. External LLMs/APIs are excluded from core evaluation.
