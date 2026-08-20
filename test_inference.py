"""
Test script to run end-to-end model inference on target defect images
"""

import os
import json
import base64
from pathlib import Path
import requests

TEST_SAMPLES = [
    ("Crack", "data/dacl10k_v2_devphase/images/validation/dacl10k_v2_validation_0011.jpg"),
    ("Rust", "data/dacl10k_v2_devphase/images/validation/dacl10k_v2_validation_0008.jpg"),
    ("Spalling", "data/dacl10k_v2_devphase/images/validation/dacl10k_v2_validation_0003.jpg"),
    ("ExposedRebars", "data/dacl10k_v2_devphase/images/validation/dacl10k_v2_validation_0034.jpg"),
]

def run_tests():
    out_dir = Path("runs/test_outputs")
    out_dir.mkdir(parents=True, exist_ok=True)
    api_url = "http://127.0.0.1:8000/api/inspect/upload"
    report_url = "http://127.0.0.1:8000/api/inspect/report"

    print("======================================================================")
    print("=== LIVE MODEL TESTING & VERIFICATION (FPN + EfficientNet-B4 640x640) ===")
    print("======================================================================")

    for defect_type, img_path_str in TEST_SAMPLES:
        img_path = Path(img_path_str)
        if not img_path.exists():
            print(f"Warning: Image {img_path} not found.")
            continue

        print(f"\n[Test Case] Target Defect: {defect_type} ({img_path.name})")
        
        # 1. Send image to FastAPI inspect endpoint
        with open(img_path, "rb") as f:
            files = {"file": (img_path.name, f, "image/jpeg")}
            response = requests.post(api_url, files=files)

        if response.status_code != 200:
            print(f"  Error: API returned status {response.status_code}: {response.text}")
            continue

        result = response.json()
        
        print(f"  -> Condition State : {result.get('condition_state')} ({result.get('condition_rating')})")
        print(f"  -> Overall Risk    : {result.get('overall_risk_score')}/100 [Priority: {result.get('priority_level')}]")
        print(f"  -> Total Defects   : {result.get('total_defects_found')} detected")
        print(f"  -> Co-occurrence   : {result.get('co_occurrence_detected')} (Compounding Factor: {result.get('compounding_factor')}x)")

        print("  Top Detected Defects:")
        for d in result.get("defects", [])[:4]:
            print(f"     * Rank #{d['inspection_priority']} [{d['defect_type']}]: Area={d['area_percentage']:.2f}%, Risk Score={d['risk_score']:.1f}, Confidence={d['confidence']*100:.0f}%")

        # 2. Save visualized overlay image
        overlay_b64 = result.get("overlay_image_base64", "")
        if overlay_b64:
            overlay_bytes = base64.b64decode(overlay_b64)
            overlay_file = out_dir / f"overlay_{defect_type}_{img_path.stem}.jpg"
            with open(overlay_file, "wb") as f:
                f.write(overlay_bytes)
            print(f"  -> [Saved Image Overlay] -> {overlay_file}")

        # 3. Generate and download PDF Inspection Report
        with open(img_path, "rb") as f:
            files = {"file": (img_path.name, f, "image/jpeg")}
            pdf_resp = requests.post(report_url, files=files)

        if pdf_resp.status_code == 200:
            pdf_file = out_dir / f"report_{defect_type}_{img_path.stem}.pdf"
            with open(pdf_file, "wb") as f:
                f.write(pdf_resp.content)
            print(f"  -> [Saved PDF Report]    -> {pdf_file} ({len(pdf_resp.content)/1024:.1f} KB)")

if __name__ == "__main__":
    run_tests()
