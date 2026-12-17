import sys
import os
sys.path.insert(0, os.path.abspath('.'))

from tests.test_rasterizer import test_rasterize_shapes_basic
from tests.test_risk_engine import test_condition_state_mapping, test_risk_evaluator_clean_image, test_risk_evaluator_multi_defect
from tests.test_backend import (
    test_health_endpoint,
    test_inspect_upload_endpoint,
    test_ai_narrative_service_fallback,
    test_report_endpoint,
)

def run_all():
    print("=== Running System Regression & Property Tests ===")
    
    print("[Test 1/6] Polygon Rasterization... ", end="")
    test_rasterize_shapes_basic()
    print("PASSED")

    print("[Test 2/6] Condition State Mapping... ", end="")
    test_condition_state_mapping()
    print("PASSED")

    print("[Test 3/6] Risk Evaluator (Clean Image)... ", end="")
    test_risk_evaluator_clean_image()
    print("PASSED")

    print("[Test 4/6] Risk Evaluator (Multi-Defect)... ", end="")
    test_risk_evaluator_multi_defect()
    print("PASSED")

    print("[Test 5/6] FastAPI Health Check... ", end="")
    test_health_endpoint()
    print("PASSED")

    print("[Test 6/7] AI Narrative Fallback... ", end="")
    test_ai_narrative_service_fallback()
    print("PASSED")

    print("[Test 7/7] FastAPI Upload & PDF Report Endpoint... ", end="")
    test_inspect_upload_endpoint()
    test_report_endpoint()
    print("PASSED")

    print("\n>>> ALL 7 REGRESSION TESTS PASSED CLEANLY! <<<")

if __name__ == "__main__":
    run_all()
