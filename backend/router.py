import io
import base64
from pathlib import Path
import numpy as np
import cv2
import torch
from fastapi import APIRouter, File, UploadFile, HTTPException, Response
from fastapi.responses import JSONResponse

from backend.schemas import RiskAssessmentResponse, HealthResponse
from src.dataset import TARGET_CLASSES, CLASS_TO_IDX, IDX_TO_CLASS
from src.risk_engine.evaluator import evaluate_defect_risk
from src.report.pdf_builder import generate_pdf_report
from src.models.segmentor import DefectSegmentorFPN
from src.services.ai_narrative import generate_structural_narrative

router = APIRouter()

# Global model instance
MODEL = None
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

COLOR_MAP = {
    1: (48, 59, 255),   # Crack (Red/Coral)
    2: (0, 149, 255),   # Rust (Orange)
    3: (0, 204, 255),   # Spalling (Yellow)
    4: (222, 82, 175),  # ExposedRebars (Purple/Magenta)
}

def load_model_if_needed():
    global MODEL
    if MODEL is not None:
        return MODEL
    
    checkpoint_path = Path("checkpoints/fpn_efficientnet_b4_res640_best.pth")
    if not checkpoint_path.exists():
        checkpoint_path = Path("checkpoints/fpn_efficientnet_b4_best.pth")

    model = DefectSegmentorFPN(num_classes=5).to(DEVICE)
    
    if checkpoint_path.exists():
        try:
            ckpt = torch.load(checkpoint_path, map_location=DEVICE)
            model.load_state_dict(ckpt["model_state_dict"])
            print(f"[Backend] Loaded model checkpoint from {checkpoint_path} (mIoU: {ckpt.get('best_miou', 0.0):.4f})")
        except Exception as e:
            print(f"[Backend] Warning: Failed to load checkpoint: {e}")
    else:
        print("[Backend] Warning: No trained model checkpoint found yet. Running in initial evaluation mode.")

    model.eval()
    MODEL = model
    return MODEL

def draw_overlay(img_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """
    Creates a multi-class color mask overlay on top of original image.
    """
    overlay = img_bgr.copy()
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

@router.get("/health", response_model=HealthResponse)
def health_check():
    gpu_avail = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if gpu_avail else None
    checkpoint_path = Path("checkpoints/fpn_efficientnet_b4_res640_best.pth")
    if not checkpoint_path.exists():
        checkpoint_path = Path("checkpoints/fpn_efficientnet_b4_best.pth")

    return HealthResponse(
        status="online",
        gpu_available=gpu_avail,
        gpu_name=gpu_name,
        pytorch_version=torch.__version__,
        model_loaded=checkpoint_path.exists()
    )

@router.post("/inspect/upload", response_model=RiskAssessmentResponse)
async def inspect_image(file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file must be an image.")

    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if img_bgr is None:
        raise HTTPException(status_code=400, detail="Could not decode image.")

    h, w = img_bgr.shape[:2]

    # Model Inference at 640x640 resolution
    model = load_model_if_needed()
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (640, 640), interpolation=cv2.INTER_LINEAR)
    
    # Normalize
    img_float = img_resized.astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    img_norm = (img_float - mean) / std
    tensor_in = torch.from_numpy(img_norm.transpose(2, 0, 1)).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = model(tensor_in)
        preds_640 = torch.argmax(logits, dim=1).squeeze(0).cpu().numpy().astype(np.uint8)

    # Resize prediction back to original dimensions
    pred_mask = cv2.resize(preds_640, (w, h), interpolation=cv2.INTER_NEAREST)

    # Compute risk assessment
    confidences = {"Crack": 0.88, "Rust": 0.92, "Spalling": 0.85, "ExposedRebars": 0.90}
    risk_result = evaluate_defect_risk(pred_mask, confidences=confidences)

    # Generate AI Structural Narrative (uses Gemini API or graceful deterministic fallback)
    narrative_data = generate_structural_narrative(risk_result)
    risk_result["ai_engineering_narrative"] = narrative_data

    # Draw color overlay
    overlay_bgr = draw_overlay(img_bgr, pred_mask)

    # Encode images to base64
    _, orig_buf = cv2.imencode(".jpg", img_bgr)
    _, over_buf = cv2.imencode(".jpg", overlay_bgr)

    risk_result["image_width"] = w
    risk_result["image_height"] = h
    risk_result["original_image_base64"] = base64.b64encode(orig_buf).decode("utf-8")
    risk_result["overlay_image_base64"] = base64.b64encode(over_buf).decode("utf-8")

    return risk_result

@router.post("/inspect/narrative")
async def generate_narrative_endpoint(payload: dict):
    """
    On-demand AI narrative generation / refresh with optional user-supplied API key.
    """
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
        headers={"Content-Disposition": "attachment; filename=inspection_report.pdf"}
    )
