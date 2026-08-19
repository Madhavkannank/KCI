# T8-P4 AI-Based Infrastructure Defect Detection & Severity Assessment

[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![PyTorch 2.13](https://img.shields.io/badge/PyTorch-2.13%2Bcu126-orange.svg)](https://pytorch.org/)
[![Dataset dacl10k](https://img.shields.io/badge/Dataset-dacl10k--v2-green.svg)](https://github.com/phiyodr/dacl10k-toolkit)
[![License CC BY-NC 4.0](https://img.shields.io/badge/License-CC%20BY--NC%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by-nc/4.0/)

An end-to-end AI-assisted infrastructure inspection solution developed for Smart India Hackathon 2026 (Problem Statement T8-P4).

The system analyzes bridge and civil structure images to detect, segment, and assess key structural defects (**Crack**, **Rust**, **Spalling**, **Exposed Rebars**), prioritizes defects by severity, and generates detailed PDF inspection reports alongside a web dashboard.

---

## Technical Highlights
* **Core CV Engine**: FPN + EfficientNet-B4 semantic segmentation baseline trained on `dacl10k`.
* **Deterministic Risk Scoring**: Explainable AASHTO-informed condition state rating (CS1 - CS4) and risk scoring (0 - 100).
* **Zero External LLM Dependency**: Fully functional offline/local system without external generative AI APIs.
* **FastAPI Backend**: Microservice offering real-time image inference, risk calculation, and PDF report creation.
* **React + Vite Dashboard**: Interactive dashboard with pixel-accurate defect mask overlay, confidence controls, and export options.

---

## Documentation Structure
* [`ARCHITECTURE.md`](file:///c:/Users/madha/OneDrive/Desktop/sih/ARCHITECTURE.md) — System architecture, data flow diagrams, and design rules.
* [`DATASET.md`](file:///c:/Users/madha/OneDrive/Desktop/sih/DATASET.md) — dacl10k dataset statistics, target class audit, and co-occurrence matrix.
* [`DECISIONS.md`](file:///c:/Users/madha/OneDrive/Desktop/sih/DECISIONS.md) — Architectural decision record (ADR).
* [`EXPERIMENTS.md`](file:///c:/Users/madha/OneDrive/Desktop/sih/EXPERIMENTS.md) — Reproducible experiment log and commit history.
* [`MODEL_EVALUATION.md`](file:///c:/Users/madha/OneDrive/Desktop/sih/MODEL_EVALUATION.md) — Per-class mIoU benchmarks, inference latency, and VRAM footprint.
* [`RISK_METHODOLOGY.md`](file:///c:/Users/madha/OneDrive/Desktop/sih/RISK_METHODOLOGY.md) — Mathematical risk scoring formula and condition state mapping.

---

## Dataset & Attribution
This project utilizes the **dacl10k** dataset licensed under **CC BY-NC 4.0** (Non-Commercial).
* *Reference*: Roesch et al., "dacl10k: Benchmark for Semantic Segmentation of Structural Defects in Civil Infrastructure", WACV 2024.
