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
* **Decision**: Adopt **Variant A (Ignore Index `255`)** as the permanent preprocessing policy.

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
* **Context**: Evaluated input image resolution trade-off between standard 512×512 and 640×640 on the FPN + EfficientNet-B4 baseline under otherwise identical hyperparameters.
* **Decision**: Adopt **640×640 resolution (`checkpoints/fpn_efficientnet_b4_res640_best.pth`)** as the primary production model resolution.

---

## Decision 006: Grounded LLM Reporting Assistant & Data Source Notice
* **Date**: 2026-08-19
* **Status**: APPROVED
* **Context**: Natural language narrative synthesis is requested to supplement quantitative inspection JSON for non-technical stakeholders without compromising scientific rigor or core system offline functionality.
* **Decision**: Integrate Google Gemini API (`gemini-3.6-flash`) using strict JSON schema grounding over structured computer vision metadata (coordinates, centroids, areas, confidence scores).
* **Data Source Disclosure**: Document explicitly in PDF reports, methodology guides, and system architecture that natural language commentary is synthesized from structured detection metadata, not direct visual re-analysis of raw image pixels.

---

## Decision 007: Composite Risk Score Formula Alignment
* **Date**: 2026-08-20
* **Status**: APPROVED
* **Context**: Audited the risk scoring implementation in `src/risk_engine/evaluator.py`. Individual region risk score is $R_i = \min(100, C_i \cdot W_{d,i} \cdot \sqrt{A_{r,i}} \times 1000)$. Composite risk score sums each region's severity-weighted contribution $R_{comp} = \min(100, \sum_i [R_i \cdot W_{d,i}] \cdot C_{mult})$.
* **Decision**: Align the documentation and PDF report formula text to explicitly reflect the inner severity weight product ($R_i \cdot W_{d,i}$).
* **Rationale**: Omission of $W_{d,i}$ in previous documentation text created a mathematical contradiction between raw sum text and displayed composite scores. The corrected formula text matches code execution and intermediate calculations exactly.

---

## Decision 008: Scoping Out & Complete Removal of Secondary YOLO Track
* **Date**: 2026-08-20
* **Status**: APPROVED
* **Context**: Evaluated project scope and architectural focus between the primary FPN + EfficientNet-B4 baseline (42.15% mIoU) and the secondary YOLO11n-Seg experiment (8.75% mAP50(M)).
* **Decision**: Formally scope out and remove the secondary YOLO track (`train_yolo.py`, `yolo_converter.py`, `yolo_seg.yaml`, YOLO report sections, and weight files).
* **Rationale**: FPN + EfficientNet-B4 provides superior pixel-dense semantic segmentation across thin meandering cracks and spalling regions. Streamlining the codebase around the primary baseline eliminates redundant code, removes AGPL copyleft licensing complications, and ensures 100% architectural clarity for hackathon presentation.
