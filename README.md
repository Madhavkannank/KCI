# Kandhari Construction Intelligence (KCI)

AI-assisted bridge and civil-infrastructure inspection: semantic defect segmentation, deterministic risk prioritization, a FastAPI service, and a React dashboard. This project was developed for Smart India Hackathon 2026, Problem Statement T8-P4.

## Current Stage

KCI is a research prototype in active model development, not a production or engineering-certification system.

- The end-to-end path includes image upload, semantic segmentation inference, optional Stage-2 crop-level defect verification, deterministic per-region risk assessment, a PDF report endpoint, and a React + Vite dashboard.
- **20-class SegFormer MiT-B5 (local checkpoints):** Completed Stage-1 (20 epochs, `torchrun` DDP) and Stage-2 pseudo-label continuation (epoch 8) checkpoints exist locally under `checkpoints/` (`segformer_mit_b5_20cls_best.pth` and `segformer_mit_b5_20cls_stage2_best.pth`, ~314 MB each, not tracked in Git LFS).
- **Legacy 4-class FPN + EfficientNet-B4 (Git LFS):** `checkpoints/fpn_efficientnet_b4_res640_best.pth` is tracked via Git LFS; run `git lfs pull` to fetch it if you do not have the 20-class checkpoints locally.
- **Stage-2 GYU-DET crop verifier (newly added):** A `ConvNeXt-Tiny` multi-label crop verifier (`src/models/verifier.py`, `train_verifier.py`, `kaggle_train_verifier.ipynb`, `src/dataset/prepare_gyu_det.py`) is implemented to filter false-positive regions for six high-impact classes (`Crack`, `Spalling`, `Wetspot`, `Rockpocket`, `ExposedRebars`, `Cavity`). The backend loads it automatically when `checkpoints/gyu_det_verifier_best.pth` (or `KCI_VERIFIER_PATH`) is present; no trained verifier checkpoint is included in this repo yet.
- The backend searches for checkpoints in priority order (Stage-2 SegFormer MiT-B5 → Stage-1 SegFormer MiT-B5 → UPerNet ConvNeXt-Base → 15-class models → legacy 4-class FPN). Without a usable checkpoint, it falls back to an untrained model; do not use that mode for inspection decisions.

## Implemented Components

- **Segmentation:** 20-class multi-label SegFormer MiT-B5 (primary) and legacy 4-class FPN + EfficientNet-B4 inference, with generalized training/evaluation for SegFormer, UPerNet, and FPN.
- **Stage-2 Verification:** Optional `ConvNeXt-Tiny` context-padded crop verifier (`src/models/verifier.py`) trained on GYU-DET to reduce false positives on candidate regions before risk scoring.
- **Data:** Labelme/dacl10k rasterization, unified manifest preparation, class-aware sampling, confidence-gated pseudo-label generation, and GYU-DET crop manifest preparation (`src/dataset/prepare_gyu_det.py`).
- **Risk:** Deterministic condition-state and per-region risk calculations using per-region probability-map confidence when available (`probs`), optional verifier gating, and component-overlap multipliers. Ratings are prototype prioritization outputs, not official AASHTO ratings.
- **Application:** FastAPI upload, health (including `verifier_loaded`), narrative, and PDF-report endpoints; React + Vite dashboard; optional Gemini-generated narrative with an offline fallback.
- **Training:** `train.py` (DDP-ready), `train_verifier.py`, `colab_train_t4.ipynb`, `kaggle_train.ipynb` (2× T4 DDP), and `kaggle_train_verifier.ipynb`.

## Recorded Benchmarks

### 20-Class Multi-Label SegFormer MiT-B5 (Local Checkpoint Metadata)

Validation metrics below are read directly from the metadata stored inside the local 768×768 checkpoints (not tracked in Git). These are validation-split results, not independent test-set or deployment guarantees.

| Checkpoint | Epoch | Val mIoU | Mean Precision | Mean Recall | Mean F1 | Val Loss |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `segformer_mit_b5_20cls_stage2_best.pth` (Stage-2) | 8 | 42.21% | 53.95% | 61.40% | 57.27% | 0.3416 |
| `segformer_mit_b5_20cls_best.pth` (Stage-1) | 20 | 42.07% | 53.28% | 62.49% | 57.25% | 0.3402 |

Selected Stage-2 per-class IoU highlights: `PEquipment` 66.47%, `Drainage` 66.17%, `Bearing` 62.94%, `Hollowareas` 61.26%, `Graffiti` 58.30%, `EJoint` 56.61%, `ACrack` 51.18%, `Rust` 46.51%, `ExposedRebars` 43.73%, `Spalling` 41.49%, `Crack` 28.71%, `Wetspot` 24.48%, `Cavity` 17.90%, `Rockpocket` 14.77%, `WConccor` 11.52%, `Vegetation` 0.00% (no validation recall in this run).

### Legacy 4-Class Benchmarks

Historical results recorded for the four-class model in the experiment documentation:

| Experiment | Model | Resolution | Recorded validation mIoU | Recorded per-class IoU: Crack / Rust / Spalling / ExposedRebars |
| :--- | :--- | :--- | :--- | :--- |
| EXP-004 | FPN + EfficientNet-B4 | 640×640 | 42.15% | 34.58% / 48.86% / 46.48% / 38.69% |
| EXP-001 | FPN + EfficientNet-B4 | 512×512 | 40.50% | 31.90% / 47.44% / 44.95% / 37.70% |
| EXP-002 | FPN + EfficientNet-B4, non-targets collapsed to background | 512×512 | 33.10% | 26.07% / 33.15% / 35.87% / 37.30% |

See [MODEL_EVALUATION.md](MODEL_EVALUATION.md) and [EXPERIMENTS.md](EXPERIMENTS.md) for the recorded hardware-specific latency/memory details.

## Architecture Overview

```text
Bridge image
	-> FastAPI upload endpoint
	-> available trained segmentation checkpoint (e.g., 20-class SegFormer MiT-B5)
	-> optional Stage-2 GYU-DET crop verifier (if checkpoint present)
	-> deterministic risk assessment (per-region probability-map confidence)
	-> inspection result JSON -> React dashboard
						 |----> optional Gemini narrative
						 `----> PDF report endpoint
```

The risk score is computed locally from model output. Gemini is an optional narrative layer and does not analyze the image directly. The dashboard and API run as separate development processes.

## Project Structure

```text
backend/                      FastAPI app, routes, and response schemas
configs/                      Training configurations (FPN, SegFormer, UPerNet)
checkpoints/                  Local 20-class checkpoints & LFS-tracked 4-class model
frontend/                     React + Vite dashboard
src/dataset/                  Dataset schemas, rasterization, prep, pseudo-labeling, GYU-DET prep
src/models/                   Segmentation models, Stage-2 crop verifier, metrics, thresholds
src/risk_engine/              Risk scoring and condition-state rules
src/report/                   PDF report generation
src/services/                 Optional narrative generation
tests/                        Rasterizer, risk, backend, multi-label, regression, and verifier tests
train.py                      Segmentation training entry point (DDP-ready)
train_verifier.py             Stage-2 GYU-DET ConvNeXt-Tiny crop verifier trainer
requirements.txt              Backend/inference dependencies
requirements-train.txt        Additional training dependencies
colab_train_t4.ipynb          Colab/cloud training workflow
kaggle_train.ipynb            Kaggle 2× T4 DDP segmentation training workflow
kaggle_train_verifier.ipynb   Kaggle GYU-DET crop verifier training workflow
```

## API Endpoints

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| GET | `/api/health` | API, segmentation checkpoint, and `verifier_loaded` status |
| POST | `/api/inspect/upload` | Run segmentation (+ optional verifier) and return inspection/risk results |
| POST | `/api/inspect/narrative` | Generate an optional narrative from inspection data |
| POST | `/api/inspect/report` | Generate a PDF inspection report |

## Environment Variables

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `KCI_CHECKPOINT_PATH` | auto-discovered | Override the segmentation checkpoint path |
| `KCI_VERIFIER_PATH` | `checkpoints/gyu_det_verifier_best.pth` | Override the Stage-2 crop verifier checkpoint path |
| `KCI_MAX_UPLOAD_BYTES` | `26214400` (25 MB) | Maximum upload size |
| `KCI_MAX_IMAGE_SIDE` | `8192` | Maximum input image side length |

## Training Pipeline

| Stage | Implementation | Current status |
| :--- | :--- | :--- |
| Dataset preparation | Unified manifests, multi-label rasterization, GYU-DET crop prep | Implemented; training data is external to this repository |
| Stage-1 supervised training | SegFormer MiT-B5, 20-class, 768×768, `torchrun` DDP (20 epochs) | Local checkpoint present (42.07% val mIoU) |
| Stage-2 pseudo-labeling | Confidence-gated masks for unlabeled bridge imagery (epoch 8) | Local checkpoint present (42.21% val mIoU) |
| Stage-2 crop verifier | `ConvNeXt-Tiny` multi-label crop verifier on GYU-DET (6 classes) | Code and `kaggle_train_verifier.ipynb` ready; awaiting trained checkpoint |
| Evaluation | Per-class metrics and threshold tuning | Integrated in training pipelines; per-class thresholds stored in checkpoints |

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
