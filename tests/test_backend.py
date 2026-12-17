import os
import cv2
import numpy as np
from fastapi.testclient import TestClient

# Allow smoke testing endpoints when Git LFS checkpoint weights are not pulled
os.environ.setdefault("KCI_ALLOW_UNTRAINED", "1")

from backend.main import app
from src.services.ai_narrative import generate_deterministic_fallback

client = TestClient(app)

def test_health_endpoint():
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "online"
    assert "pytorch_version" in data

def test_inspect_upload_endpoint():
    # Create test image
    img = np.zeros((100, 100, 3), dtype=np.uint8) + 128
    _, img_bytes = cv2.imencode(".jpg", img)

    response = client.post(
        "/api/inspect/upload",
        files={"file": ("test.jpg", img_bytes.tobytes(), "image/jpeg")}
    )

    assert response.status_code == 200
    data = response.json()
    assert "overall_risk_score" in data
    assert "condition_state" in data
    assert "overlay_image_base64" in data
    assert "ai_engineering_narrative" in data
    assert "summary_narrative" in data["ai_engineering_narrative"]

def test_ai_narrative_service_fallback():
    mock_assessment = {
        "condition_state": "CS4",
        "condition_rating": "Severe",
        "overall_risk_score": 85.5,
        "co_occurrence_detected": True,
        "compounding_factor": 1.20,
        "total_defects_found": 2,
        "defects": [
            {"defect_type": "Spalling", "area_percentage": 15.0, "confidence": 0.88, "inspection_priority": 1},
            {"defect_type": "ExposedRebars", "area_percentage": 2.5, "confidence": 0.92, "inspection_priority": 2},
        ]
    }
    # Deterministic fallback test
    fallback = generate_deterministic_fallback(mock_assessment)
    assert "summary_narrative" in fallback
    assert "spatial_trajectory" in fallback
    assert "root_cause_hypothesis" in fallback
    assert len(fallback["recommended_ndt"]) > 0

def test_report_endpoint():
    img = np.zeros((100, 100, 3), dtype=np.uint8) + 128
    _, img_bytes = cv2.imencode(".jpg", img)

    inspect_res = client.post(
        "/api/inspect/upload",
        files={"file": ("test.jpg", img_bytes.tobytes(), "image/jpeg")}
    ).json()

    response = client.post("/api/inspect/report", json=inspect_res)
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/pdf"
    assert len(response.content) > 1000
