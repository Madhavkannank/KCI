from pathlib import Path
import warnings
import yaml

from backend.schemas import DefectItem, HealthResponse
from src.services.ai_narrative import generate_deterministic_fallback


def test_defect_item_preserves_extent_index():
    item = DefectItem(
        defect_type="Crack",
        area_pixels=100,
        area_percentage=1.0,
        confidence=0.9,
        severity_weight=0.18,
        extent_index=45.0,
        bounding_box={"x": 0, "y": 0, "width": 10, "height": 10},
        centroid={"x": 5.0, "y": 5.0},
        risk_score=8.1,
        inspection_priority=1,
        priority_rationale="Rank #1",
    )
    assert item.model_dump()["extent_index"] == 45.0


def test_health_response_no_protected_namespace_warning():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        h = HealthResponse(
            status="online",
            gpu_available=False,
            gpu_name=None,
            pytorch_version="2.5.0",
            model_loaded=False,
        )
        assert h.model_loaded is False
    model_ns_warnings = [w for w in caught if "protected namespace" in str(w.message)]
    assert not model_ns_warnings


def test_ai_narrative_zero_defects_fallback():
    fb = generate_deterministic_fallback({"defects": [], "condition_state": "CS1", "overall_risk_score": 0.0})
    assert "No structural or surface defects" in fb["root_cause_hypothesis"]
    assert "error_note" not in fb


def test_bg_collapse_yaml_ignore_index_null_safe():
    cfg_path = Path(__file__).resolve().parent.parent / "configs" / "fpn_efficientnet_b4_bg_collapse.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    ds_cfg = cfg["dataset"]
    ignore_idx = 255
    if ds_cfg.get("ignore_index") is not None:
        ignore_idx = int(ds_cfg["ignore_index"])
    assert ignore_idx == 255
