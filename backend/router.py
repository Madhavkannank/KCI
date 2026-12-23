import os
import base64
import binascii
import threading
from pathlib import Path
from typing import Dict, List
import numpy as np
import cv2
import torch
from fastapi import APIRouter, File, UploadFile, HTTPException, Response
from fastapi.responses import JSONResponse

from backend.schemas import RiskAssessmentResponse, HealthResponse
from src.dataset import TARGET_CLASSES, ALL_20_CLASSES, ALL_20_COLORS_BGR, DACL10K_HARDWARE_CLASSES
from src.risk_engine.evaluator import evaluate_defect_risk
from src.report.pdf_builder import generate_pdf_report
from src.models.segmentor import DefectSegmentorFPN, DefectSegmentor
from src.models.verifier import CropDefectVerifier
from src.services.ai_narrative import generate_structural_narrative

router = APIRouter()

MODEL = None
MODEL_LOAD_OK = False
VERIFIER = None
_VERIFIER_CHECKED = False
_MODEL_LOCK = threading.Lock()
MAX_UPLOAD_BYTES = int(os.environ.get("KCI_MAX_UPLOAD_BYTES", 25 * 1024 * 1024))
MAX_IMAGE_SIDE = int(os.environ.get("KCI_MAX_IMAGE_SIDE", 8192))
MODEL_META: Dict = {
    "architecture": "FPN",
    "encoder_name": "efficientnet-b4",
    "classes": list(TARGET_CLASSES),
    "img_size": 640,
    "multi_label": False,
    "threshold": 0.5,
    "class_thresholds": {},
}
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

COLOR_MAP = {
    1: (48, 59, 255),   # Crack
    2: (0, 149, 255),   # Rust
    3: (0, 204, 255),   # Spalling
    4: (222, 82, 175),  # ExposedRebars
}


def _find_checkpoint_path() -> Path:
    env_ckpt = os.environ.get("KCI_CHECKPOINT_PATH")
    if env_ckpt and Path(env_ckpt).exists():
        return Path(env_ckpt)
    candidates = [
        Path("checkpoints/segformer_mit_b5_20cls_stage2_best.pth"),
        Path("checkpoints/segformer_mit_b5_20cls_best.pth"),
        Path("checkpoints/upernet_convnext_base_20cls_best.pth"),
        Path("checkpoints/segformer_mit_b3_15cls_best.pth"),
        Path("checkpoints/fpn_convnext_small_15cls_best.pth"),
        Path("checkpoints/fpn_efficientnet_b4_res640_best.pth"),
        Path("checkpoints/fpn_efficientnet_b4_best.pth"),
    ]
    for p in candidates:
        if p.exists() and p.stat().st_size > 1024:
            return p
    return candidates[5]


def load_model_if_needed():
    global MODEL, MODEL_META, MODEL_LOAD_OK
    if MODEL is not None:
        return MODEL

    with _MODEL_LOCK:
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
            encoder = ckpt.get("encoder_name", "mit_b5")
            img_size = int(ckpt.get("img_size", 768))
            threshold = float(ckpt.get("threshold", 0.45))
            class_thresholds = dict(ckpt.get("class_thresholds", {}))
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
                "class_thresholds": class_thresholds,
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
                "class_thresholds": {},
            }

        loaded_ok = False
        if ckpt and "model_state_dict" in ckpt:
            try:
                sd = {}
                for k, v in ckpt["model_state_dict"].items():
                    nk = k
                    for prefix in ("module.", "_orig_mod."):
                        if nk.startswith(prefix):
                            nk = nk[len(prefix):]
                    sd[nk] = v
                model.load_state_dict(sd)
                loaded_ok = True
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
        MODEL_LOAD_OK = loaded_ok
        MODEL = model
        return MODEL


def _normalize_rgb(img_rgb: np.ndarray) -> torch.Tensor:
    img_float = img_rgb.astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    img_norm = (img_float - mean) / std
    return torch.from_numpy(img_norm.transpose(2, 0, 1)).unsqueeze(0).to(DEVICE)


@torch.no_grad()
def _predict_probs(model, img_rgb: np.ndarray, tile_size: int, multi_label: bool) -> np.ndarray:
    """
    Runs sliding-window tiled inference (25% overlap) when image exceeds `tile_size`
    so hairline cracks on high-res bridge photos are preserved instead of blurred.
    Returns probability map [C, H, W] at original image resolution.
    """
    h, w = img_rgb.shape[:2]
    if max(h, w) <= tile_size:
        # Preserve aspect ratio by scaling longest side to tile_size and padding
        scale = tile_size / float(max(h, w))
        new_h = max(1, int(round(h * scale)))
        new_w = max(1, int(round(w * scale)))
        resized = cv2.resize(img_rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        padded = np.zeros((tile_size, tile_size, 3), dtype=np.uint8)
        padded[:new_h, :new_w] = resized
        logits = model(_normalize_rgb(padded))
        probs = torch.sigmoid(logits) if multi_label else torch.softmax(logits, dim=1)
        probs_np = probs.squeeze(0).cpu().numpy()[:, :new_h, :new_w]
        return np.stack(
            [cv2.resize(probs_np[c], (w, h), interpolation=cv2.INTER_LINEAR) for c in range(probs_np.shape[0])],
            axis=0,
        )

    stride = max(64, int(tile_size * 0.75))
    ys = list(range(0, max(1, h - tile_size + 1), stride))
    xs = list(range(0, max(1, w - tile_size + 1), stride))
    if ys[-1] + tile_size < h:
        ys.append(max(0, h - tile_size))
    if xs[-1] + tile_size < w:
        xs.append(max(0, w - tile_size))

    prob_accum = None
    weight_accum = np.zeros((h, w), dtype=np.float32)

    for y0 in ys:
        for x0 in xs:
            y1 = min(h, y0 + tile_size)
            x1 = min(w, x0 + tile_size)
            crop = img_rgb[y0:y1, x0:x1]
            ch, cw = crop.shape[:2]
            if ch != tile_size or cw != tile_size:
                padded = np.zeros((tile_size, tile_size, 3), dtype=np.uint8)
                padded[:ch, :cw] = crop
                crop_in = padded
            else:
                crop_in = crop

            logits = model(_normalize_rgb(crop_in))
            probs = torch.sigmoid(logits) if multi_label else torch.softmax(logits, dim=1)
            probs_np = probs.squeeze(0).cpu().numpy()[:, :ch, :cw]

            if prob_accum is None:
                prob_accum = np.zeros((probs_np.shape[0], h, w), dtype=np.float32)
            prob_accum[:, y0:y1, x0:x1] += probs_np
            weight_accum[y0:y1, x0:x1] += 1.0

    return prob_accum / np.maximum(weight_accum[None, :, :], 1e-6)


def draw_overlay(img_bgr: np.ndarray, mask: np.ndarray, class_names: List[str] = None) -> np.ndarray:
    overlay = img_bgr.copy()
    if mask.ndim == 3:
        classes = class_names or ALL_20_CLASSES
        hardware_set = set(DACL10K_HARDWARE_CLASSES)
        color_accum = np.zeros_like(img_bgr, dtype=np.float32)
        count_map = np.zeros(img_bgr.shape[:2], dtype=np.float32)
        for idx, cls_name in enumerate(classes):
            if idx >= mask.shape[0] or cls_name in hardware_set:
                continue
            region = mask[idx] > 0
            if not np.any(region):
                continue
            color = ALL_20_COLORS_BGR.get(cls_name, (0, 255, 255))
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
    confidences: Dict[str, float] = {}
    for idx, cls_name in enumerate(classes):
        if multi_label:
            region = mask[idx] > 0
            prob_map = probs[idx]
        else:
            cls_idx = idx + 1
            region = (mask == cls_idx)
            prob_map = probs[cls_idx] if cls_idx < probs.shape[0] else probs[0]

        confidences[cls_name] = float(np.mean(prob_map[region])) if np.any(region) else 0.0
    return confidences


def load_verifier_if_available():
    global VERIFIER, _VERIFIER_CHECKED
    if _VERIFIER_CHECKED:
        return VERIFIER
    with _MODEL_LOCK:
        if _VERIFIER_CHECKED:
            return VERIFIER
        env_path = os.environ.get("KCI_VERIFIER_PATH")
        cand = Path(env_path) if env_path else Path("checkpoints/gyu_det_verifier_best.pth")
        if cand.exists() and cand.stat().st_size > 1024:
            try:
                VERIFIER = CropDefectVerifier(cand, device=DEVICE)
                print(f"[Backend] Loaded Stage-2 GYU-DET verifier from {cand}")
            except Exception as e:
                print(f"[Backend] Warning: Failed to load verifier {cand}: {e}")
                VERIFIER = None
        _VERIFIER_CHECKED = True
        return VERIFIER


@router.get("/health", response_model=HealthResponse)
def health_check():
    gpu_avail = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if gpu_avail else None
    load_model_if_needed()
    verifier = load_verifier_if_available()

    return HealthResponse(
        status="online",
        gpu_available=gpu_avail,
        gpu_name=gpu_name,
        pytorch_version=torch.__version__,
        model_loaded=MODEL_LOAD_OK,
        architecture=MODEL_META.get("architecture"),
        encoder_name=MODEL_META.get("encoder_name"),
        num_classes=len(MODEL_META.get("classes", [])),
        verifier_loaded=verifier is not None,
    )


@router.post("/inspect/upload", response_model=RiskAssessmentResponse)
def inspect_image(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file must be an image.")

    contents = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail=f"Image exceeds max upload size ({MAX_UPLOAD_BYTES} bytes).")

    nparr = np.frombuffer(contents, np.uint8)
    img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if img_bgr is None:
        raise HTTPException(status_code=400, detail="Could not decode image.")

    h, w = img_bgr.shape[:2]
    if max(h, w) > MAX_IMAGE_SIDE:
        raise HTTPException(status_code=400, detail=f"Image dimensions ({w}x{h}) exceed max side {MAX_IMAGE_SIDE}.")

    model = load_model_if_needed()
    if not MODEL_LOAD_OK and os.environ.get("KCI_ALLOW_UNTRAINED") != "1":
        raise HTTPException(
            status_code=503,
            detail="No trained model checkpoint is loaded. Run `git lfs pull` or set KCI_CHECKPOINT_PATH.",
        )
    img_size = MODEL_META["img_size"]
    classes = MODEL_META["classes"]
    multi_label = MODEL_META["multi_label"]
    default_thresh = MODEL_META["threshold"]
    class_thresholds = MODEL_META.get("class_thresholds", {})

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    probs = _predict_probs(model, img_rgb, tile_size=img_size, multi_label=multi_label)

    if multi_label:
        pred_mask = np.zeros((len(classes), h, w), dtype=np.uint8)
        for idx, cls_name in enumerate(classes):
            t = float(class_thresholds.get(cls_name, default_thresh))
            pred_mask[idx] = (probs[idx] >= t).astype(np.uint8)
        confidences = _compute_real_confidences(probs, pred_mask, classes, multi_label=True)
    else:
        pred_mask = np.argmax(probs, axis=0).astype(np.uint8)
        confidences = _compute_real_confidences(probs, pred_mask, classes, multi_label=False)

    verifier = load_verifier_if_available()
    verifier_fn = (lambda cls_name, bbox: verifier.verify(img_rgb, cls_name, bbox)) if verifier is not None else None
    risk_result = evaluate_defect_risk(
        pred_mask,
        confidences=confidences,
        class_names=classes,
        probs=probs,
        verifier_fn=verifier_fn,
    )
    risk_result["ai_engineering_narrative"] = generate_structural_narrative(risk_result)

    overlay_bgr = draw_overlay(img_bgr, pred_mask, class_names=classes)
    ok_orig, orig_buf = cv2.imencode(".jpg", img_bgr)
    ok_over, over_buf = cv2.imencode(".jpg", overlay_bgr)
    if not ok_orig or not ok_over:
        raise HTTPException(status_code=500, detail="Failed to encode output images.")

    risk_result["image_width"] = w
    risk_result["image_height"] = h
    risk_result["original_image_base64"] = base64.b64encode(orig_buf).decode("utf-8")
    risk_result["overlay_image_base64"] = base64.b64encode(over_buf).decode("utf-8")

    return risk_result


@router.post("/inspect/narrative")
def generate_narrative_endpoint(payload: dict):
    assessment = payload.get("assessment_data", {})
    api_key = payload.get("api_key")
    narrative = generate_structural_narrative(assessment, api_key=api_key)
    return JSONResponse(content=narrative)


@router.post("/inspect/report")
def generate_report_endpoint(inspection_data: dict):
    orig_b64 = inspection_data.get("original_image_base64")
    over_b64 = inspection_data.get("overlay_image_base64")

    if not orig_b64 or not over_b64:
        raise HTTPException(status_code=400, detail="Missing image base64 data for PDF report.")

    try:
        orig_bytes = base64.b64decode(orig_b64, validate=True)
        over_bytes = base64.b64decode(over_b64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid base64 image payload: {exc}")

    try:
        pdf_bytes = generate_pdf_report(orig_bytes, over_bytes, inspection_data)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to generate PDF report: {exc}")

    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": "attachment; filename=inspection_report.pdf"},
    )
