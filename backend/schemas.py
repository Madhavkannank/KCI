from pydantic import BaseModel, ConfigDict
from typing import List, Dict, Any, Optional


class DefectItem(BaseModel):
    defect_type: str
    area_pixels: int
    area_percentage: float
    confidence: float
    severity_weight: float
    extent_index: Optional[float] = None
    verifier_score: Optional[float] = None
    bounding_box: Dict[str, int]
    centroid: Dict[str, float]
    risk_score: float
    inspection_priority: int
    priority_rationale: str
    affected_component: Optional[str] = None


class RiskAssessmentResponse(BaseModel):
    overall_risk_score: float
    condition_state: str
    condition_rating: str
    priority_level: str
    co_occurrence_detected: bool
    compounding_factor: float
    total_defects_found: int
    defects: List[DefectItem]
    disclaimer: str
    image_width: Optional[int] = None
    image_height: Optional[int] = None
    overlay_image_base64: Optional[str] = None
    original_image_base64: Optional[str] = None
    ai_engineering_narrative: Optional[Dict[str, Any]] = None


class HealthResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    status: str
    gpu_available: bool
    gpu_name: Optional[str] = None
    pytorch_version: str
    model_loaded: bool
    architecture: Optional[str] = None
    encoder_name: Optional[str] = None
    num_classes: Optional[int] = None
    verifier_loaded: bool = False
