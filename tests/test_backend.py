import io
import cv2
import numpy as np
from fastapi.testclient import TestClient

from backend.main import app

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
