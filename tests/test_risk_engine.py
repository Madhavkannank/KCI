import numpy as np
from src.risk_engine.evaluator import evaluate_defect_risk
from src.risk_engine.rules import get_condition_state

def test_condition_state_mapping():
    assert get_condition_state(0.0)["state"] == "CS1"
    assert get_condition_state(10.0)["state"] == "CS1"
    assert get_condition_state(20.0)["state"] == "CS2"
    assert get_condition_state(30.0)["state"] == "CS2"
    assert get_condition_state(45.0)["state"] == "CS3"
    assert get_condition_state(60.0)["state"] == "CS3"
    assert get_condition_state(75.0)["state"] == "CS4"
    assert get_condition_state(85.0)["state"] == "CS4"
    assert get_condition_state(100.0)["state"] == "CS4"

def test_risk_evaluator_clean_image():
    clean_mask = np.zeros((200, 200), dtype=np.uint8)
    result = evaluate_defect_risk(clean_mask)

    assert result["overall_risk_score"] == 0.0
    assert result["condition_state"] == "CS1"
    assert result["condition_rating"] == "Good"
    assert result["total_defects_found"] == 0
    assert len(result["defects"]) == 0

def test_risk_evaluator_multi_defect():
    mask = np.zeros((200, 200), dtype=np.uint8)
    mask[10:50, 10:50] = 1 # Crack
    mask[100:180, 100:180] = 4 # ExposedRebars

    result = evaluate_defect_risk(mask)

    assert result["overall_risk_score"] > 0.0
    assert result["total_defects_found"] == 2
    assert result["co_occurrence_detected"] == True
    assert result["compounding_factor"] == 1.20
    
    # Verify priority sorting
    defects = result["defects"]
    assert defects[0]["risk_score"] >= defects[1]["risk_score"]
    assert defects[0]["inspection_priority"] == 1
    assert defects[1]["inspection_priority"] == 2
