import os
import io
import base64
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import cv2
import torch
from fastapi import APIRouter, File, UploadFile, HTTPException, Response
from fastapi.responses import JSONResponse

from backend.schemas import RiskAssessmentResponse, HealthResponse
from src.dataset import TARGET_CLASSES, DEFECT_15_CLASSES, DEFECT_15_COLORS_BGR
from src.risk_engine.evaluator import evaluate_defect_risk
from src.report.pdf_builder import generate_pdf_report
from src.models.segmentor import DefectSegmentorFPN, DefectSegmentor
from src.services.ai_narrative import generate_structural_narrative

router = APIRouter()

# Global model state
MODEL = None
MODEL_META: Dict = {
    "architecture": "FPN",
    "encoder_name": "efficientnet-b4",
    "classes": list(TARGET_CLASSES),
    "img_size": 640,
    "multi_label": False,
    "threshold": 0.5,
}
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

COLOR_MAP = {
    1: (48, 59, 255),   # Crack (Red/Coral)
    2: (0, 149, 255),   # Rust (Orange)
    3: (0, 204, 255),   # Spalling (Yellow)
    4: (222, 82, 175),  # ExposedRebars (Purple/Magenta)
}


def _find_checkpoint_path() -> Path:
    env_ckpt = os.environ.get("KCI_CHECKPOINT_PATH")
    if env_ckpt and Path(env_ckpt).exists():
        return Path(env_ckpt)
    candidates = [
        Path("checkpoints/segformer_mit_b3_15cls_best.pth"),
        Path("checkpoints/fpn_convnext_small_15cls_best.pth"),
        Path("checkpoints/fpn_efficientnet_b4_res640_best.pth"),
        Path("checkpoints/fpn_efficientnet_b4_best.pth"),
    ]
    for p in candidates:
        if p.exists() and p.stat().st_size > 1024:
            return p
    return candidates[2]


def load_model_if_needed():
    global MODEL, MODEL_META
    if MODEL is not None:
        return MODEL

    checkpoint_path = _find_checkpoint_path()
    ckpt = None
    if checkpoint_path.exists() and checkpoint_path.stat().st_size > 1024:
        try:
            ckpt = torch.load(checkpoint_path, map_location=DEVICE, weights_only=False)
        except Exception as e:
            print(f"[Backend] Warning: Failed to read checkpoint {checkpoint_path}: {e}")

    if ckpt and "classes" in ckpt:
        classes = list(ckpt["classes"])
        multi_label = bool(ckpt.get("multi_label", True))
        arch = ckpt.get("architecture", "Segformer")
        encoder = ckpt.get("encoder_name", "mit_b3")
        img_size = int(ckpt.get("img_size", 640))
        threshold = float(ckpt.get("threshold", 0.45))
        num_out = len(classes) if multi_label else (len(classes) + 1)
        model = DefectSegmentor(
            architecture=arch,
            encoder_name=encoder,
            encoder_weights=None,
            in_channels=3,
            num_classes=num_out,
        ).to(DEVICE)
        MODEL_META = {
            "architecture": arch,
            "encoder_name": encoder,
            "classes": classes,
            "img_size": img_size,
            "multi_label": multi_label,
            "threshold": threshold,
        }
    else:
        model = DefectSegmentorFPN(encoder_weights=None, num_classes=5).to(DEVICE)
        MODEL_META = {
            "architecture": "FPN",
            "encoder_name": "efficientnet-b4",
            "classes": list(TARGET_CLASSES),
            "img_size": 640,
            "multi_label": False,
            "threshold": 0.5,
        }

    if ckpt and "model_state_dict" in ckpt:
        try:
            model.load_state_dict(ckpt["model_state_dict"])
            print(
                f"[Backend] Loaded {MODEL_META['architecture']}+{MODEL_META['encoder_name']} "
                f"({len(MODEL_META['classes'])} classes) from {checkpoint_path} "
                f"(mIoU: {ckpt.get('best_miou', 0.0):.4f})"
            )
        except Exception as e:
            print(f"[Backend] Warning: Failed to load state_dict: {e}")
    else:
        print("[Backend] Warning: No trained model checkpoint found yet. Running in initial evaluation mode.")

    model.eval()
    MODEL = model
    return MODEL


def draw_overlay(img_bgr: np.ndarray, mask: np.ndarray, class_names: List[str] = None) -> np.ndarray:
    """
    Creates a color mask overlay on top of original image.
    Supports both 2D [H, W] single-label masks and 3D [C, H, W] multi-label binary masks.
    """
    overlay = img_bgr.copy()
    if mask.ndim == 3:
        classes = class_names or DEFECT_15_CLASSES
        color_accum = np.zeros_like(img_bgr, dtype=np.float32)
        count_map = np.zeros(img_bgr.shape[:2], dtype=np.float32)
        for idx, cls_name in enumerate(classes):
            if idx >= mask.shape[0]:
                continue
            region = mask[idx] > 0
            if not np.any(region):
                continue
            color = DEFECT_15_COLORS_BGR.get(cls_name, (0, 255, 255))
            color_accum[region] += np.array(color, dtype=np.float32)
            count_map[region] += 1.0

        has_defect = count_map > 0
        if not np.any(has_defect):
            return overlay
        avg_color = np.zeros_like(img_bgr, dtype=np.uint8)
        avg_color[has_defect] = np.clip(
            color_accum[has_defect] / count_map[has_defect, None], 0, 255
        ).astype(np.uint8)
        blended = cv2.addWeighted(img_bgr, 0.5, avg_color, 0.5, 0.0)
        overlay[has_defect] = blended[has_defect]
        return overlay

    has_defect = (mask > 0) & (mask != 255)
    if not np.any(has_defect):
        return overlay

    color_mask = np.zeros_like(img_bgr)
    for cls_idx, color in COLOR_MAP.items():
        region = (mask == cls_idx)
        color_mask[region] = color

    blended = cv2.addWeighted(img_bgr, 0.5, color_mask, 0.5, 0.0)
    overlay[has_defect] = blended[has_defect]
    return overlay


def _compute_real_confidences(
    probs: np.ndarray,
    mask: np.ndarray,
    classes: List[str],
    multi_label: bool,
) -> Dict[str, float]:
    """Computes mean predicted probability over each detected class's segmented pixels."""
    confidences: Dict[str, float] = {}
    for idx, cls_name in enumerate(classes):
        if multi_label:
            region = mask[idx] > 0
            prob_map = probs[idx]
        else:
            cls_idx = idx + 1
            region = (mask == cls_idx)
            prob_map = probs[cls_idx] if cls_idx < probs.shape[0] else probs[0]

        if np.any(region):
            confidences[cls_name] = float(np.mean(prob_map[region]))
        else:
            confidences[cls_name] = 0.0
    return confidences


@router.get("/health", response_model=HealthResponse)
def health_check():
    gpu_avail = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if gpu_avail else None
    checkpoint_path = _find_checkpoint_path()

    return HealthResponse(
        status="online",
        gpu_available=gpu_avail,
        gpu_name=gpu_name,
        pytorch_version=torch.__version__,
        model_loaded=checkpoint_path.exists() and checkpoint_path.stat().st_size > 1024,
    )


@router.post("/inspect/upload", response_model=RiskAssessmentResponse)
async def inspect_image(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file must be an image.")

    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if img_bgr is None:
        raise HTTPException(status_code=400, detail="Could not decode image.")

    h, w = img_bgr.shape[:2]

    model = load_model_if_needed()
    img_size = MODEL_META["img_size"]
    classes = MODEL_META["classes"]
    multi_label = MODEL_META["multi_label"]
    threshold = MODEL_META["threshold"]

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (img_size, img_size), interpolation=cv2.INTER_LINEAR)

    img_float = img_resized.astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    img_norm = (img_float - mean) / std
    tensor_in = torch.from_numpy(img_norm.transpose(2, 0, 1)).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = model(tensor_in)
        if multi_label:
            probs_small = torch.sigmoid(logits).squeeze(0).cpu().numpy()
            mask_small = (probs_small >= threshold).astype(np.uint8)
            confidences = _compute_real_confidences(probs_small, mask_small, classes, multi_label=True)
            pred_mask = np.stack(
                [cv2.resize(mask_small[c], (w, h), interpolation=cv2.INTER_NEAREST) for c in range(mask_small.shape[0])],
                axis=0,
            )
        else:
            probs_small = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()
            preds_small = np.argmax(probs_small, axis=0).astype(np.uint8)
            confidences = _compute_real_confidences(probs_small, preds_small, classes, multi_label=False)
            pred_mask = cv2.resize(preds_small, (w, h), interpolation=cv2.INTER_NEAREST)

    risk_result = evaluate_defect_risk(pred_mask, confidences=confidences, class_names=classes)

    narrative_data = generate_structural_narrative(risk_result)
    risk_result["ai_engineering_narrative"] = narrative_data

    overlay_bgr = draw_overlay(img_bgr, pred_mask, class_names=classes)

    _, orig_buf = cv2.imencode(".jpg", img_bgr)
    _, over_buf = cv2.imencode(".jpg", overlay_bgr)

    risk_result["image_width"] = w
    risk_result["image_height"] = h
    risk_result["original_image_base64"] = base64.b64encode(orig_buf).decode("utf-8")
    risk_result["overlay_image_base64"] = base64.b64encode(over_buf).decode("utf-8")

    return risk_result


@router.post("/inspect/narrative")
async def generate_narrative_endpoint(payload: dict):
    assessment = payload.get("assessment_data", {})
    api_key = payload.get("api_key")
    narrative = generate_structural_narrative(assessment, api_key=api_key)
    return JSONResponse(content=narrative)


@router.post("/inspect/report")
async def generate_report_endpoint(inspection_data: dict):
    orig_b64 = inspection_data.get("original_image_base64")
    over_b64 = inspection_data.get("overlay_image_base64")

    if not orig_b64 or not over_b64:
        raise HTTPException(status_code=400, detail="Missing image base64 data for PDF report.")

    orig_bytes = base64.b64decode(orig_b64)
    over_bytes = base64.b64decode(over_b64)

    pdf_bytes = generate_pdf_report(orig_bytes, over_bytes, inspection_data)

    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": "attachment; filename=inspection_report.pdf"},
    )
