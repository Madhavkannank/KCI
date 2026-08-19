# T8-P4 AI-Based Infrastructure Defect Detection & Severity Assessment

[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![PyTorch 2.13](https://img.shields.io/badge/PyTorch-2.13%2Bcu126-orange.svg)](https://pytorch.org/)
[![Dataset dacl10k](https://img.shields.io/badge/Dataset-dacl10k--v2-green.svg)](https://github.com/phiyodr/dacl10k-toolkit)
[![License CC BY-NC 4.0](https://img.shields.io/badge/Dataset%20License-CC%20BY--NC%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by-nc/4.0/)
[![Model License MIT](https://img.shields.io/badge/Core%20Model%20License-MIT-brightgreen.svg)](https://opensource.org/licenses/MIT)

An end-to-end AI-assisted infrastructure inspection system developed for **Smart India Hackathon 2026** (Problem Statement **T8-P4**).

The system analyzes bridge and civil infrastructure imagery, segments and classifies structural defects (**Crack**, **Rust**, **Spalling**, **Exposed Rebars**), performs deterministic AASHTO-informed risk scoring, prioritizes inspection actions, and delivers live dashboard visualization alongside professional PDF inspection report generation.

---

## Key System Highlights

* **Primary CV Engine**: Feature Pyramid Network (FPN) with `EfficientNet-B4` encoder achieving **`42.15% mIoU`** on the 640×640 dacl10k validation benchmark.
* **Secondary Edge Track**: YOLO11n-Seg instance segmentation for ultra-low-power edge/drone deployment (**11.63 ms/image**, **5.71 MB** disk footprint).
* **Deterministic Risk Engine**: Mathematical AASHTO-informed condition state rating (**CS1 - CS4**) and compounding risk scoring (**0 - 100**) with zero external LLM/cloud dependencies.
* **FastAPI Backend**: Microservice providing high-throughput inference, risk computation, and automated PDF engineering report generation.
* **React + Vite Dashboard**: Interactive UI with multi-class defect overlays, priority queueing, inspection analytics, and PDF download.

---

## Master Benchmark Results (Validation Split - 975 Images)

| Architecture / Track | Paradigm | Resolution | Overall Accuracy | Crack IoU | Rust IoU | Spalling IoU | ExposedRebars IoU | Latency (RTX 3050) | Size | Peak VRAM | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **FPN + EfficientNet-B4 (EXP-004)** | **Dense Semantic** | **640×640** | **`42.15% mIoU`** | **`34.58%`** | **`48.86%`** | **`46.48%`** | **`38.69%`** | **14.2 ms (~70 FPS)** | 226.96 MB | 4.70 GB | **PRIMARY PRODUCTION** |
| **FPN + EfficientNet-B4 (EXP-001)** | Dense Semantic | 512×512 | `40.50% mIoU` | `31.90%` | `47.44%` | `44.95%` | `37.70%` | 11.2 ms (~89 FPS) | 226.96 MB | 3.12 GB | Baseline |
| **FPN + EfficientNet-B4 (EXP-002)** | BG Collapse | 512×512 | `33.10% mIoU` | `26.07%` | `33.15%` | `35.87%` | `37.30%` | 11.2 ms (~89 FPS) | 226.96 MB | 3.12 GB | Rejected Policy |
| **YOLO11n-Seg (EXP-005)** | Instance Seg | 640×640 | `8.75% mAP50(M)` | `1.38%` | `6.56%` | `4.60%` | `0.20%` | **11.63 ms (~86 FPS)** | **5.71 MB** | **1.51 GB** | **SECONDARY (Edge/Drone)** |

---

## Quickstart & Execution Guide

### 1. Run Automated Regression Test Suite
```bash
python tests/run_tests.py
```

### 2. Start FastAPI Backend Server
```bash
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```
* Interactive API Documentation: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
* Health Endpoint: [http://127.0.0.1:8000/api/health](http://127.0.0.1:8000/api/health)

### 3. Start React Inspection Dashboard
```bash
npm run dev -- --port 5173
```
* Dashboard URL: [http://localhost:5173](http://localhost:5173)

---

## Repository Documentation

* [`ARCHITECTURE.md`](file:///c:/Users/madha/OneDrive/Desktop/sih/ARCHITECTURE.md) — System architecture, module pipelines, and data flow.
* [`DATASET.md`](file:///c:/Users/madha/OneDrive/Desktop/sih/DATASET.md) — dacl10k dataset statistics, target class audit, and polygon structures.
* [`DECISIONS.md`](file:///c:/Users/madha/OneDrive/Desktop/sih/DECISIONS.md) — Architectural decision records (ADR Decisions 001 to 006).
* [`EXPERIMENTS.md`](file:///c:/Users/madha/OneDrive/Desktop/sih/EXPERIMENTS.md) — Complete reproducible experiment logs with Git commit traceability.
* [`MODEL_EVALUATION.md`](file:///c:/Users/madha/OneDrive/Desktop/sih/MODEL_EVALUATION.md) — In-depth multi-paradigm benchmark evaluation and hardware profiling.
* [`RISK_METHODOLOGY.md`](file:///c:/Users/madha/OneDrive/Desktop/sih/RISK_METHODOLOGY.md) — Deterministic AASHTO-informed risk formulation and condition state mapping.

---

## Disclaimer & Attribution
* **Research & Prototype Disclaimer**: This software is a research prototype developed for Smart India Hackathon 2026. The risk assessments and condition ratings generated are standards-informed advisory tools and do not constitute official structural engineering certification.
* **Dataset Attribution**: Developed using the **dacl10k** dataset under **CC BY-NC 4.0** (Roesch et al., WACV 2024).
