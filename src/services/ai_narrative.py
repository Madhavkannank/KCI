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

    defect_types = set(d.get("defect_type") for d in defects)
    defect_summary = ", ".join(defect_types) if defect_types else "No active defect regions"

    has_rebar = "ExposedRebars" in defect_types
    has_rust = "Rust" in defect_types
    has_spall = "Spalling" in defect_types
    has_crack = "Crack" in defect_types

    # Rule-based narrative tailored to observed defect types
    if cs in ["CS4", "CS3"]:
        summary = (
            f"Preliminary automated visual inspection identified {total_regions} defect regions covering key structural surface areas. "
            f"The element is evaluated at Prototype Condition State {cs} ({rating}) with an overall calculated risk score of {score:.1f}/100, "
            f"primarily driven by {defect_summary}."
        )
        if co_occur:
            trajectory = (
                f"Multi-defect co-occurrence is active (1.20x compounding multiplier). Spatial clustering indicates interaction between "
                f"segmented surface anomalies across nearby centroid locations."
            )
        else:
            trajectory = "Detected defect regions show localized concentration requiring focused physical examination."
        
        if has_rebar or has_rust:
            root_cause = (
                "Probable Degradation Hypothesis: Visual evidence indicates active corrosion or exposed reinforcing steel, "
                "likely driving expansive rust pressure, cover delamination, and progressive section loss. In-situ core sampling and rebar survey required."
            )
            follow_up = "Prioritize for prompt physical inspection. Measure rebar section loss and delimit hollow/delaminated areas."
            ndt = ["Ultrasonic Pulse Velocity (UPV) testing", "Rebound Hammer Survey (IS 13311 / ASTM C805)", "Cover Meter / GPR Rebar Depth Survey", "Half-Cell Corrosion Potential Measurement (ASTM C876)"]
        elif has_spall:
            root_cause = (
                "Probable Degradation Hypothesis: Surface material spalling/flaking observed on cement or concrete surface, "
                "likely caused by moisture penetration, freeze-thaw thermal stress, or poor plaster bonding. Core sampling advised to verify substrate depth."
            )
            follow_up = "Inspect surface plaster/mortar bonding integrity. Delimit delaminated cement areas with sounding hammer."
            ndt = ["Hammer Sounding Delamination Survey", "Rebound Hammer Surface Hardness Test", "Phenolphthalein Carbonation Depth Test"]
        else:
            root_cause = (
                "Probable Degradation Hypothesis: Structural surface cracking observed. Potential causes include structural load stress, "
                "shrinkage, or thermal movement. Install crack width gauges to monitor active propagation."
            )
            follow_up = "Measure crack widths and depths using optical micrometer gauges."
            ndt = ["Optical Crack Comparator Gauge", "Ultrasonic Pulse Velocity (UPV) Micro-crack Testing"]

    elif cs == "CS2":
        summary = (
            f"Preliminary visual screening identified {total_regions} minor defect regions. Evaluated at Prototype Condition State {cs} ({rating}) "
            f"with an overall calculated risk score of {score:.1f}/100, exhibiting early-stage surface anomalies ({defect_summary})."
        )
        trajectory = "Detected anomalies appear largely superficial; spatial distribution indicates isolated weathering without extensive interconnectivity."
        root_cause = "Probable Degradation Hypothesis: Early atmospheric weathering, minor shrinkage micro-cracking, or superficial plaster/cement flaking."
        follow_up = "Schedule routine periodic visual monitoring. Install crack width monitor gauges if active propagation is suspected."
        ndt = ["Visual Monitoring & Crack Width Gauge", "Phenolphthalein Carbonation Depth Test"]
    else:
        summary = f"Preliminary visual screening evaluated the element at {cs} ({rating}) with a low risk score ({score:.1f}/100). No significant structural degradation detected."
        trajectory = "Sound structural surface with no observable propagation pathways or interconnected defect clusters."
        root_cause = "Probable Degradation Hypothesis: Nominal surface aging consistent with routine environmental exposure."
        follow_up = "Continue standard periodic inspection cycle in accordance with maintenance guidelines."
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
            "You are an AI-assisted Senior Infrastructure Inspection Reporting Assistant for SIH 2026 (Problem T8-P4). "
            "Analyze the provided structured computer vision and deterministic risk assessment output. "
            "Generate an objective, highly technical, and professional engineering report narrative.\n\n"
            "STRICT GROUNDING & REPUTATION RULES:\n"
            "1. Ground all commentary strictly in the provided measured defect classes, centroids, and area percentages. Do NOT invent new defect types or fictional coordinates.\n"
            "2. Adapt your hypothesis strictly to the actual detected defect classes present in 'top_defects':\n"
            "   - Do NOT claim internal rebar corrosion or steel section loss UNLESS 'ExposedRebars' or 'Rust' are explicitly listed in the top_defects.\n"
            "   - If only 'Spalling' or 'Crack' are present on a cement/mortar/concrete surface, focus the hypothesis on surface plaster/mortar detachment, moisture freeze-thaw/efflorescence stress, thermal movement, or mechanical impact.\n"
            "3. Clarify that this is a 'Prototype Condition Assessment' and NOT a certified engineering rating.\n"
            "4. Present degradation mechanisms as 'Probable Hypotheses / Interpretations for Human Inspector Review', not confirmed facts.\n"
            "5. Frame NDT and maintenance items as 'Suggested Human Follow-Up', not automated prescriptions.\n"
            "6. Return ONLY a valid JSON object matching this schema:\n"
            "{\n"
            '  "summary_narrative": "string (2-3 concise, professional sentences summarizing measured findings and calculated risk score)",\n'
            '  "spatial_trajectory": "string (spatial relationship and proximity between defect centroids and spread patterns)",\n'
            '  "root_cause_hypothesis": "string (probable degradation mechanism hypothesis tailored strictly to observed defect types)",\n'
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
