"""
AI Structural Narrative & Engineering Insights Service
Provides grounded engineering commentary, spatial trajectory analysis,
root-cause degradation hypotheses, and recommended Non-Destructive Testing (NDT)
based on structured computer vision and deterministic risk assessment outputs.

Supports Google Gemini API with seamless deterministic offline fallback.
"""

import os
import json
from typing import Dict, Any, Optional
from dotenv import load_dotenv

load_dotenv()

def generate_deterministic_fallback(assessment: Dict[str, Any]) -> Dict[str, Any]:
    """
    Generates a rule-based deterministic engineering summary when offline or without API key.
    """
    cs = assessment.get("condition_state", "CS1")
    rating = assessment.get("condition_rating", "Good")
    score = assessment.get("overall_risk_score", 0.0)
    co_occur = assessment.get("co_occurrence_detected", False)
    defects = assessment.get("defects", [])

    defect_types = list(set(d.get("defect_type") for d in defects))
    defect_summary = ", ".join(defect_types) if defect_types else "No active defects"

    # Rule-based narrative
    if cs in ["CS4", "CS3"]:
        summary = (
            f"Structure exhibits critical deterioration rated at {cs} ({rating}) with a composite risk score of "
            f"{score:.1f}/100. Key observed anomalies include {defect_summary} covering significant load-bearing surface area."
        )
        if co_occur:
            trajectory = (
                "Multiple interacting defects detected in close proximity. Co-existence of concrete spalling "
                "and exposed reinforcement accelerates structural cross-sectional loss and active corrosion propagation."
            )
        else:
            trajectory = "Defect clusters show localized concentration requiring immediate physical delimitation."
        
        root_cause = "Advanced concrete cover delamination driven by rebar corrosion expansion, carbonation, or moisture ingress."
        ndt = ["Ultrasonic Pulse Velocity (UPV)", "Rebound Hammer Testing (IS 13311)", "Cover Meter Survey", "Half-Cell Potential Measurement"]
    elif cs == "CS2":
        summary = (
            f"Structure is in {cs} ({rating}) condition with an overall risk score of {score:.1f}/100. "
            f"Surface deterioration includes {defect_summary} indicating early-stage weathering."
        )
        trajectory = "Defects appear largely surface-level; monitoring recommended to verify if hairline cracks propagate toward joints."
        root_cause = "Early shrinkage cracking, atmospheric carbonation, or minor surface moisture staining."
        ndt = ["Visual Monitoring & Crack Width Gauge", "Phenolphthalein Carbonation Depth Test"]
    else:
        summary = f"Structure is in {cs} ({rating}) condition with low risk score ({score:.1f}/100). No significant structural degradation detected."
        trajectory = "Sound structural surface with no observable propagation pathways."
        root_cause = "Routine environmental exposure without active structural distress."
        ndt = ["Routine Scheduled Visual Inspection"]

    return {
        "summary_narrative": summary,
        "spatial_trajectory": trajectory,
        "root_cause_hypothesis": root_cause,
        "recommended_ndt": ndt,
        "source": "deterministic_rule_engine",
        "model_used": "Deterministic Rule Baseline"
    }

def generate_structural_narrative(
    assessment: Dict[str, Any],
    api_key: Optional[str] = None
) -> Dict[str, Any]:
    """
    Generates AI engineering commentary using Gemini API if key is available,
    otherwise returns deterministic fallback.
    """
    active_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    
    if not active_key:
        return generate_deterministic_fallback(assessment)

    try:
        import google.generativeai as genai
        genai.configure(api_key=active_key)
        
        # Prepare structured data payload for grounding
        payload = {
            "overall_condition_state": assessment.get("condition_state"),
            "condition_rating": assessment.get("condition_rating"),
            "overall_risk_score": assessment.get("overall_risk_score"),
            "priority_level": assessment.get("priority_level"),
            "co_occurrence_detected": assessment.get("co_occurrence_detected"),
            "compounding_factor": assessment.get("compounding_factor"),
            "total_defects_found": assessment.get("total_defects_found"),
            "defects_summary": [
                {
                    "rank": d.get("inspection_priority"),
                    "type": d.get("defect_type"),
                    "area_pct": d.get("area_percentage"),
                    "centroid": d.get("centroid"),
                    "bbox": d.get("bounding_box"),
                    "confidence": d.get("confidence")
                }
                for d in assessment.get("defects", [])[:8]
            ]
        }

        system_instruction = (
            "You are a licensed Senior Bridge & Structural Inspection AI Assistant. "
            "Analyze the provided quantitative computer vision defect metrics. "
            "Provide an objective, highly technical engineering assessment. "
            "Rules:\n"
            "1. Ground all commentary STRICTLY in the provided geometry and defect types. Do NOT invent new defects.\n"
            "2. Explain spatial trajectories (e.g. how cracks or spalls relate spatially by centroid coordinates).\n"
            "3. Provide probable civil engineering root-cause hypotheses.\n"
            "4. Recommend standard civil Non-Destructive Testing (NDT) methods.\n"
            "5. Return ONLY a valid JSON object matching this schema:\n"
            "{\n"
            '  "summary_narrative": "string (2-3 concise engineering sentences)",\n'
            '  "spatial_trajectory": "string (spatial relationship between centroids and defect spread)",\n'
            '  "root_cause_hypothesis": "string (degradation mechanism e.g. chloride attack, shear stress, cover loss)",\n'
            '  "recommended_ndt": ["string", "string", ...]\n'
            "}"
        )

        model = genai.GenerativeModel(
            model_name="gemini-1.5-flash",
            generation_config={"response_mime_type": "application/json"}
        )

        prompt = f"{system_instruction}\n\nQuantitative Inspection Data:\n{json.dumps(payload, indent=2)}"
        response = model.generate_content(prompt)
        
        result_json = json.loads(response.text)
        result_json["source"] = "gemini_ai_assistant"
        result_json["model_used"] = "gemini-1.5-flash"
        return result_json

    except Exception as e:
        print(f"[AI Narrative] API call failed or timed out ({e}). Falling back to deterministic engine.")
        fallback = generate_deterministic_fallback(assessment)
        fallback["error_note"] = str(e)
        return fallback
