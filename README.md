# Kandhari Construction Intelligence (KCI)

AI-assisted bridge and civil-infrastructure inspection: semantic defect segmentation, deterministic risk prioritization, a FastAPI service, and a React dashboard. This project was developed for Smart India Hackathon 2026, Problem Statement T8-P4.

## Current Stage

KCI is a research prototype in active model-development, not a production or engineering-certification system.

- The existing end-to-end path includes image upload, segmentation inference, deterministic risk assessment, a PDF report endpoint, and a Vite dashboard.
- The retained checkpoint is the earlier four-class FPN + EfficientNet-B4 model. The checked-out checkpoint file is a Git LFS pointer; retrieve the model with `git lfs pull` before expecting trained inference locally.
- Current development has expanded the data and model pipeline to 20 component-aware, multi-label classes, added confidence-gated pseudo-labeling for a proposed second training stage, and added Colab/Kaggle training workflows.
- The checked-in Colab and Kaggle notebooks have no saved cell execution results. No evaluated 20-class checkpoint or test-set result is present in this checkout. Treat that track as implemented training infrastructure awaiting a recorded run and evaluation.
- Training settings are not fully reconciled: the Colab notebook introduction describes 60 epochs, while the tracked 20-class configuration specifies 25 epochs and `max_epochs_this_run: 0`. Confirm the intended run configuration before launching training.
- The backend can load several newer checkpoint formats when present, but the only tracked checkpoint is the legacy four-class model. Without a usable trained checkpoint, the backend falls back to an untrained model; do not use that mode for inspection decisions.

## Implemented Components

- **Segmentation:** legacy four-class FPN + EfficientNet-B4 inference, plus a generalized SegFormer and multi-label training/evaluation pipeline.
- **Data:** Labelme/dacl10k rasterization, unified dataset preparation, class-aware sampling, and confidence-gated pseudo-label generation.
- **Risk:** deterministic condition-state and risk calculations for legacy and expanded taxonomies. Ratings are prototype prioritization outputs, not official AASHTO ratings.
- **Application:** FastAPI upload, health, inspection, and PDF-report endpoints; React + Vite dashboard; optional Gemini-generated narrative with an offline fallback.
- **Training:** Colab and Kaggle notebook workflows for cloud GPU/TPU execution. Training requires external datasets, compute, and a completed run before results can be claimed.

## Recorded Legacy Benchmark

The following are historical results recorded for the four-class model in the experiment documentation. They have not been independently reproduced in this environment, and the LFS model object was not downloaded here. They are validation-split results, not test-set or deployment guarantees.

| Experiment | Model | Resolution | Recorded validation mIoU | Recorded per-class IoU: Crack / Rust / Spalling / ExposedRebars |
| :--- | :--- | :--- | :--- | :--- |
| EXP-004 | FPN + EfficientNet-B4 | 640×640 | 42.15% | 34.58% / 48.86% / 46.48% / 38.69% |
| EXP-001 | FPN + EfficientNet-B4 | 512×512 | 40.50% | 31.90% / 47.44% / 44.95% / 37.70% |
| EXP-002 | FPN + EfficientNet-B4, non-targets collapsed to background | 512×512 | 33.10% | 26.07% / 33.15% / 35.87% / 37.30% |

The source experiment records also report GPU memory and latency measurements. Those hardware-specific figures have not been remeasured as part of this status update; see [MODEL_EVALUATION.md](MODEL_EVALUATION.md) and [EXPERIMENTS.md](EXPERIMENTS.md) for the recorded details.

## Architecture Overview

```text
Bridge image
	-> FastAPI upload endpoint
	-> available trained segmentation checkpoint
	-> deterministic risk assessment
	-> inspection result JSON -> React dashboard
						 |----> optional Gemini narrative
						 `----> PDF report endpoint
```

The risk score is computed locally from model output. Gemini is an optional narrative layer and does not analyze the image directly. The dashboard and API run as separate development processes.

## Project Structure

```text
backend/                 FastAPI app, routes, and response schemas
configs/                 Training configurations
checkpoints/              Git LFS model checkpoint
frontend/                 React + Vite dashboard
src/dataset/              Dataset schemas, rasterization, preparation, pseudo-labeling
src/models/               Segmentation models, metrics, and thresholds
src/risk_engine/          Risk scoring and condition-state rules
src/report/                PDF report generation
src/services/              Optional narrative generation
tests/                    Rasterizer, risk, backend, and multi-label tests
train.py                   Training entry point
colab_train_t4.ipynb       Colab/cloud training workflow
kaggle_train.ipynb         Kaggle training workflow
```

## API Endpoints

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| GET | `/api/health` | API and checkpoint availability status |
| POST | `/api/inspect/upload` | Run segmentation and return inspection/risk results |
| POST | `/api/inspect/narrative` | Generate an optional narrative from inspection data |
| POST | `/api/inspect/report` | Generate a PDF inspection report |

## Training Pipeline

| Stage | Implementation | Current evidence |
| :--- | :--- | :--- |
| Dataset preparation | Unified manifests and multi-label rasterization | Implemented; training data is external to this repository |
| Supervised training | SegFormer MiT-B5, 20-class config, 768×768 input | Code and cloud notebooks are present; no saved notebook execution or evaluated checkpoint is present |
| Pseudo-labeling | Confidence-gated masks for unlabeled bridge imagery | Generator is implemented; no completed Stage-2 run is recorded here |
| Evaluation | Per-class metrics and threshold tuning | Training/evaluation code is present; no 20-class result is documented in this checkout |

## Setup

Requirements: Python 3.12 is the documented development target, Node.js/npm, and Git LFS if you need the tracked checkpoint. Training additionally needs the external datasets and a compatible GPU/TPU environment.

```bash
git lfs install
git lfs pull
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, activate the environment with `.venv\\Scripts\\activate`.

## Run and Verify

Run the Python tests from the repository root:

```bash
python -m pytest -q
```

Start the API from the repository root:

```bash
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

API docs: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs). Health endpoint: [http://127.0.0.1:8000/api/health](http://127.0.0.1:8000/api/health).

In a second terminal, install and start the dashboard:

```bash
cd frontend
npm ci
npm run dev -- --port 5173
```

Dashboard: [http://localhost:5173](http://localhost:5173).

## Documentation

- [ARCHITECTURE.md](ARCHITECTURE.md): system design and data flow.
- [DATASET.md](DATASET.md): dataset, class mapping, and annotation notes.
- [DECISIONS.md](DECISIONS.md): architecture and scope decisions.
- [EXPERIMENTS.md](EXPERIMENTS.md): historical experiment records.
- [MODEL_EVALUATION.md](MODEL_EVALUATION.md): recorded benchmark details.
- [RISK_METHODOLOGY.md](RISK_METHODOLOGY.md): risk formula and condition-state mapping.

## Limitations and Attribution

- Risk scores and condition states are explainable prototype outputs for inspection prioritization. They are not structural engineering advice, an official AASHTO rating, or a substitute for inspection by a qualified engineer.
- Gemini narrative, when configured, is generated from structured model output; it does not independently inspect the source image. Keep the deterministic risk engine as the authoritative score.
- The dacl10k dataset is licensed CC BY-NC 4.0. Check the dataset and third-party model licenses before any commercial use or redistribution.
