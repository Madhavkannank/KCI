"""
AI Structural Narrative & Engineering Insights Service
Provides grounded engineering commentary, spatial trajectory analysis,
probable root-cause degradation hypotheses, and suggested human follow-up procedures
based on structured computer vision and deterministic risk assessment outputs.

Supports Google Gemini API (gemini-3.6-flash / gemini-flash-latest) with seamless deterministic offline fallback.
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
    total_regions = assessment.get("total_defects_found", len(defects))

    defect_types = list(set(d.get("defect_type") for d in defects))
    defect_summary = ", ".join(defect_types) if defect_types else "No active defect regions"

    # Rule-based narrative
    if cs in ["CS4", "CS3"]:
        summary = (
            f"Preliminary automated visual inspection identified {total_regions} defect regions covering key structural surface areas. "
            f"The element is evaluated at Prototype Condition State {cs} ({rating}) with an overall calculated risk score of {score:.1f}/100, "
            f"primarily driven by {defect_summary}."
        )
        if co_occur:
            trajectory = (
                f"Multi-defect co-occurrence is active (1.20x compounding multiplier). Spatial clustering indicates that concrete spalling "
                f"regions are in close proximity to exposed reinforcing steel and active surface corrosion."
            )
        else:
            trajectory = "Detected defect regions show localized concentration requiring focused physical examination."
        
        root_cause = (
            "Probable Degradation Hypothesis: Visual evidence suggests concrete cover delamination, likely initiated by rebar corrosion "
            "expansion, moisture ingress, or advancing carbonation. In-situ core sampling and chemical testing required to confirm."
        )
        follow_up = "Prioritize for prompt physical inspection by a qualified structural engineer. Delimit hollow/delaminated concrete areas."
        ndt = ["Ultrasonic Pulse Velocity (UPV) testing", "Rebound Hammer Survey (IS 13311 / ASTM C805)", "Cover Meter / GPR Rebar Depth Survey", "Half-Cell Corrosion Potential Measurement (ASTM C876)"]
    elif cs == "CS2":
        summary = (
            f"Preliminary visual screening identified {total_regions} minor defect regions. Evaluated at Prototype Condition State {cs} ({rating}) "
            f"with an overall calculated risk score of {score:.1f}/100, exhibiting early-stage surface anomalies ({defect_summary})."
        )
        trajectory = "Detected anomalies appear largely superficial; spatial distribution indicates isolated weathering without extensive interconnectivity."
        root_cause = "Probable Degradation Hypothesis: Early atmospheric weathering, minor shrinkage micro-cracking, or superficial moisture stains."
        follow_up = "Schedule routine periodic visual monitoring. Install crack width monitor gauges if active propagation is suspected."
        ndt = ["Visual Monitoring & Crack Width Gauge", "Phenolphthalein Carbonation Depth Test"]
    else:
        summary = f"Preliminary visual screening evaluated the element at {cs} ({rating}) with a low risk score ({score:.1f}/100). No significant structural degradation detected."
        trajectory = "Sound structural surface with no observable propagation pathways or interconnected defect clusters."
        root_cause = "Probable Degradation Hypothesis: Nominal surface aging consistent with routine environmental exposure."
        follow_up = "Continue standard periodic inspection cycle in accordance with bridge maintenance guidelines."
        ndt = ["Routine Scheduled Visual Inspection"]

    return {
        "summary_narrative": summary,
        "spatial_trajectory": trajectory,
        "root_cause_hypothesis": root_cause,
        "suggested_follow_up": follow_up,
        "recommended_ndt": ndt,
        "source": "deterministic_rule_engine",
        "model_used": "Deterministic Rule Baseline"
    }

def generate_structural_narrative(
    assessment: Dict[str, Any],
    api_key: Optional[str] = None
) -> Dict[str, Any]:
    """
    Generates grounded AI engineering commentary using Gemini API if key is available,
    otherwise returns deterministic fallback.
    """
    active_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    
    if not active_key:
        return generate_deterministic_fallback(assessment)

    try:
        import google.generativeai as genai
        genai.configure(api_key=active_key)
        
        # Prepare structured data payload for strict grounding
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
            "You are an AI-assisted Senior Bridge Inspection Reporting Assistant for the SIH 2026 prototype (Problem T8-P4). "
            "Analyze the provided structured computer vision and deterministic risk assessment output. "
            "Generate an objective, highly technical, and professional engineering report narrative.\n\n"
            "STRICT GROUNDING & REPUTATION RULES:\n"
            "1. Ground all commentary strictly in the provided measured defect classes, centroids, and area percentages. Do NOT invent new defect types or fictional coordinates.\n"
            "2. Clarify that this is a 'Prototype Condition Assessment' and NOT a certified engineering rating.\n"
            "3. Present degradation mechanisms as 'Probable Hypotheses / Interpretations for Human Inspector Review', not confirmed facts.\n"
            "4. Frame NDT and maintenance items as 'Suggested Human Follow-Up', not automated prescriptions.\n"
            "5. Return ONLY a valid JSON object matching this schema:\n"
            "{\n"
            '  "summary_narrative": "string (2-3 concise, professional sentences summarizing measured findings and calculated risk score)",\n'
            '  "spatial_trajectory": "string (spatial relationship and proximity between defect centroids and spread patterns)",\n'
            '  "root_cause_hypothesis": "string (probable degradation mechanism hypothesis e.g. cover spalling from rebar corrosion expansion)",\n'
            '  "suggested_follow_up": "string (concrete advisory recommendations for field engineers during in-situ review)",\n'
            '  "recommended_ndt": ["string", "string", ...]\n'
            "}"
        )

        model = genai.GenerativeModel(
            model_name="gemini-3.6-flash",
            generation_config={"response_mime_type": "application/json"}
        )

        prompt = f"{system_instruction}\n\nStructured Inspection Data:\n{json.dumps(payload, indent=2)}"
        response = model.generate_content(prompt)
        
        result_json = json.loads(response.text)
        result_json["source"] = "gemini_ai_assistant"
        result_json["model_used"] = "gemini-3.6-flash"
        return result_json

    except Exception as e:
        print(f"[AI Narrative] Gemini call failed ({e}). Falling back to deterministic engine.")
        fallback = generate_deterministic_fallback(assessment)
        fallback["error_note"] = str(e)
        return fallback
