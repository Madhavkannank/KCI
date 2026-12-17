"""
AI Structural Narrative & Engineering Insights Service
Provides grounded, AI-generated engineering commentary, spatial trajectory analysis,
probable root-cause degradation hypotheses, and suggested human follow-up procedures
based on structured computer vision and deterministic risk assessment outputs.

Uses Google Gemini API (configurable via GEMINI_MODEL, default gemini-2.5-flash) for dynamic, unscripted report narrative generation,
with a minimal deterministic fallback reserved exclusively for offline/no-key execution.
"""

import os
import json
from typing import Dict, Any, Optional
from dotenv import load_dotenv

load_dotenv()

def generate_deterministic_fallback(assessment: Dict[str, Any]) -> Dict[str, Any]:
    """
    OFFLINE FALLBACK ONLY:
    Generates minimal rule-based summary when offline, without internet, or without API key.
    Enforces SIH Rule #8: Core system functionality without external AI API dependencies.
    """
    cs = assessment.get("condition_state", "CS1")
    rating = assessment.get("condition_rating", "Good")
    score = assessment.get("overall_risk_score", 0.0)
    defects = assessment.get("defects", [])
    total_regions = assessment.get("total_defects_found", len(defects))

    defect_types = set(d.get("defect_type") for d in defects)
    defect_summary = ", ".join(defect_types) if defect_types else "No active defect regions"

    has_rebar = "ExposedRebars" in defect_types
    has_rust = "Rust" in defect_types
    has_spall = "Spalling" in defect_types

    summary = (
        f"Automated computer vision inspection cataloged {total_regions} defect regions. "
        f"Assessed at Prototype Condition State {cs} ({rating}) with a composite risk score of {score:.1f}/100 "
        f"driven by {defect_summary}."
    )
    trajectory = "Spatial cluster analysis indicates localized surface anomaly concentration."

    if not defect_types:
        root_cause = "No structural or surface defects detected above threshold."
        follow_up = "Continue routine scheduled visual inspection."
        ndt = ["Routine Visual Inspection"]
    elif has_rebar or has_rust:
        root_cause = "Probable Hypothesis: Active corrosion or exposed reinforcing steel causing expansive pressure and section loss."
        follow_up = "Prioritize prompt in-situ physical review and rebar caliper survey."
        ndt = ["Ultrasonic Pulse Velocity (UPV)", "Rebound Hammer (ASTM C805)", "Cover Meter GPR", "Half-Cell Potential"]
    elif has_spall:
        root_cause = "Probable Hypothesis: Surface material flaking/spalling on cement/concrete layer due to moisture stress or plaster debonding."
        follow_up = "Conduct hammer sounding to delimit delaminated surface area."
        ndt = ["Hammer Sounding Survey", "Rebound Hammer Hardness Test", "Carbonation Depth Test"]
    else:
        root_cause = "Probable Hypothesis: Surface micro-cracking or atmospheric weathering."
        follow_up = "Monitor crack propagation with optical comparator gauges."
        ndt = ["Crack Width Comparator", "Visual Inspection Cycle"]

    return {
        "summary_narrative": summary,
        "spatial_trajectory": trajectory,
        "root_cause_hypothesis": root_cause,
        "suggested_follow_up": follow_up,
        "recommended_ndt": ndt,
        "source": "offline_rule_fallback",
        "model_used": "Offline Rule Engine"
    }

def generate_structural_narrative(
    assessment: Dict[str, Any],
    api_key: Optional[str] = None
) -> Dict[str, Any]:
    """
    DYNAMIC AI REPORT NARRATIVE:
    Calls Google Gemini API (default gemini-2.5-flash, override via GEMINI_MODEL) to write a completely custom, dynamic,
    unscripted engineering inspection report narrative for the provided image analysis.
    """
    active_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    
    if not active_key:
        print("[AI Narrative] No GEMINI_API_KEY found. Using offline fallback.")
        return generate_deterministic_fallback(assessment)

    try:
        import google.generativeai as genai
        genai.configure(api_key=active_key)
        
        # Pass measured numerical/spatial data to Gemini so it writes the report dynamically
        payload = {
            "overall_condition_state": assessment.get("condition_state"),
            "condition_rating": assessment.get("condition_rating"),
            "overall_risk_score": assessment.get("overall_risk_score"),
            "priority_level": assessment.get("priority_level"),
            "co_occurrence_detected": assessment.get("co_occurrence_detected"),
            "compounding_factor": assessment.get("compounding_factor"),
            "total_defects_found": assessment.get("total_defects_found"),
            "top_defects": [
                {
                    "rank": d.get("inspection_priority"),
                    "type": d.get("defect_type"),
                    "area_pct": d.get("area_percentage"),
                    "centroid": d.get("centroid"),
                    "bbox": d.get("bounding_box"),
                    "confidence": d.get("confidence"),
                    "risk_score": d.get("risk_score")
                }
                for d in assessment.get("defects", [])[:10]
            ]
        }

        system_instruction = (
            "You are an expert AI Structural Inspection Assistant writing an official engineering inspection report narrative. "
            "Write a completely original, dynamic, and fluid engineering analysis based on the provided computer vision defect metrics.\n\n"
            "INSTRUCTIONS FOR AI REPORT WRITING:\n"
            "1. Expressively analyze the measured findings, defect spatial distribution, and composite risk score in professional engineering prose.\n"
            "2. Tailor your root-cause hypothesis strictly to what was detected in 'top_defects':\n"
            "   - If 'ExposedRebars' or 'Rust' are present, discuss reinforcement steel corrosion and expansive spalling.\n"
            "   - If only 'Spalling' or 'Crack' are present on a cement/mortar wall, discuss cement plaster debonding, moisture ingress, thermal stress, or mechanical impact (do NOT mention steel rebar unless rebar/rust are detected).\n"
            "3. Formulate custom, site-tailored NDT and field inspection recommendations.\n"
            "4. Return ONLY a valid JSON object matching this schema:\n"
            "{\n"
            '  "summary_narrative": "string (your original AI synthesis of the defect findings and risk score)",\n'
            '  "spatial_trajectory": "string (your dynamic analysis of centroid positions and defect spread patterns)",\n'
            '  "root_cause_hypothesis": "string (your original degradation hypothesis tailored to the specific defects)",\n'
            '  "suggested_follow_up": "string (your tailored field inspection recommendations)",\n'
            '  "recommended_ndt": ["string", "string", ...]\n'
            "}"
        )

        model_name = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
        model = genai.GenerativeModel(
            model_name=model_name,
            generation_config={"response_mime_type": "application/json"}
        )

        prompt = f"{system_instruction}\n\nMeasured Computer Vision Findings:\n{json.dumps(payload, indent=2)}"
        response = model.generate_content(prompt)
        
        result_json = json.loads(response.text)
        if not isinstance(result_json, dict):
            raise ValueError("Gemini response JSON must be an object")
        ndt_val = result_json.get("recommended_ndt")
        if isinstance(ndt_val, str):
            result_json["recommended_ndt"] = [ndt_val]
        elif not isinstance(ndt_val, list):
            result_json["recommended_ndt"] = []
        result_json["source"] = "gemini_ai_assistant"
        result_json["model_used"] = model_name
        return result_json

    except Exception as e:
        print(f"[AI Narrative] Gemini call failed ({e}). Falling back to offline engine.")
        return generate_deterministic_fallback(assessment)
