import io
from pathlib import Path
import numpy as np
import cv2
import fitz  # PyMuPDF
from typing import Dict, Any, Optional

def generate_pdf_report(
    image_bytes: bytes,
    overlay_bytes: bytes,
    inspection_data: Dict[str, Any],
    output_path: Optional[str] = None
) -> bytes:
    """
    Generates a printable multi-page vector PDF inspection report for bridge/infrastructure defect evaluation.
    """
    doc = fitz.open()
    
    # ---------------------------------------------------------
    # PAGE 1: Executive Visual Inspection & Defect Priority Table
    # ---------------------------------------------------------
    page1 = doc.new_page(width=595, height=842) # Standard A4 (595 x 842 pt)

    # Document Header & Title Banner
    page1.draw_rect(fitz.Rect(0, 0, 595, 60), color=(0.08, 0.18, 0.36), fill=(0.08, 0.18, 0.36))
    page1.insert_text(fitz.Point(30, 38), "INFRASTRUCTURE DEFECT INSPECTION REPORT", fontsize=15, color=(1, 1, 1), fontname="helv")
    page1.insert_text(fitz.Point(410, 38), "SIH 2026 | Problem T8-P4", fontsize=10, color=(0.8, 0.85, 1), fontname="helv")

    # Overview Metadata Box
    y_offset = 75
    page1.draw_rect(fitz.Rect(30, y_offset, 565, y_offset + 65), color=(0.85, 0.88, 0.92), fill=(0.96, 0.97, 0.99))
    
    score = inspection_data.get("overall_risk_score", 0.0)
    rating = inspection_data.get("condition_rating", "Unknown")
    cs_state = inspection_data.get("condition_state", "CS1")
    priority = inspection_data.get("priority_level", "Low")
    total_defects = inspection_data.get("total_defects_found", 0)

    page1.insert_text(fitz.Point(45, y_offset + 22), f"Condition Rating: {rating} ({cs_state})", fontsize=12, color=(0.1, 0.1, 0.1))
    page1.insert_text(fitz.Point(45, y_offset + 42), f"Overall Defect Risk Score: {score} / 100", fontsize=11, color=(0.2, 0.2, 0.2))
    page1.insert_text(fitz.Point(45, y_offset + 56), f"Inspection Priority Level: {priority}", fontsize=10, color=(0.3, 0.3, 0.3))

    page1.insert_text(fitz.Point(340, y_offset + 22), f"Total Defects Segmented: {total_defects}", fontsize=11, color=(0.1, 0.1, 0.1))
    page1.insert_text(fitz.Point(340, y_offset + 42), f"Compounding Mult: {inspection_data.get('compounding_factor', 1.0)}x", fontsize=10, color=(0.3, 0.3, 0.3))
    page1.insert_text(fitz.Point(340, y_offset + 56), f"Co-occurrence: {inspection_data.get('co_occurrence_detected', False)}", fontsize=10, color=(0.3, 0.3, 0.3))

    # Two Image Panels (Original Image vs Segmented Overlay)
    img_top = y_offset + 80
    img_w = 255
    img_h = 190

    # Original Image Panel
    page1.draw_rect(fitz.Rect(30, img_top, 30 + img_w, img_top + img_h), color=(0.8, 0.8, 0.8))
    page1.insert_image(fitz.Rect(30, img_top, 30 + img_w, img_top + img_h), stream=image_bytes)
    page1.insert_text(fitz.Point(35, img_top + img_h + 15), "Figure 1: Field Source Imagery", fontsize=9, color=(0.3, 0.3, 0.3))

    # Segmented Overlay Panel
    page1.draw_rect(fitz.Rect(310, img_top, 310 + img_w, img_top + img_h), color=(0.8, 0.8, 0.8))
    page1.insert_image(fitz.Rect(310, img_top, 310 + img_w, img_top + img_h), stream=overlay_bytes)
    page1.insert_text(fitz.Point(315, img_top + img_h + 15), "Figure 2: AI Multi-Class Defect Segmentation Overlay", fontsize=9, color=(0.3, 0.3, 0.3))

    # Ranked Defect Breakdown Table
    table_top = img_top + img_h + 30
    page1.insert_text(fitz.Point(30, table_top - 8), "PRIORITIZED DEFECT BREAKDOWN (AASHTO-INFORMED)", fontsize=11, color=(0.1, 0.1, 0.1))

    # Table Header Row
    page1.draw_rect(fitz.Rect(30, table_top, 565, table_top + 20), color=(0.1, 0.2, 0.4), fill=(0.12, 0.22, 0.4))
    headers = [("Priority", 40), ("Defect Class", 140), ("Area %", 230), ("Confidence", 310), ("Severity Score", 400), ("Weight", 490)]
    for h_text, x_pos in headers:
        page1.insert_text(fitz.Point(x_pos, table_top + 14), h_text, fontsize=9, color=(1, 1, 1))

    row_y = table_top + 20
    defects = inspection_data.get("defects", [])
    
    if not defects:
        page1.draw_rect(fitz.Rect(30, row_y, 565, row_y + 25), color=(0.9, 0.9, 0.9), fill=(0.97, 0.97, 0.97))
        page1.insert_text(fitz.Point(40, row_y + 16), "No critical structural defects detected.", fontsize=10, color=(0.4, 0.4, 0.4))
        row_y += 25
    else:
        for idx, d in enumerate(defects[:8]):
            bg_color = (0.95, 0.96, 0.98) if idx % 2 == 0 else (1, 1, 1)
            page1.draw_rect(fitz.Rect(30, row_y, 565, row_y + 22), color=(0.85, 0.85, 0.85), fill=bg_color)
            
            page1.insert_text(fitz.Point(40, row_y + 15), f"#{d.get('inspection_priority', idx+1)}", fontsize=9, color=(0.1, 0.1, 0.1))
            page1.insert_text(fitz.Point(140, row_y + 15), str(d.get("defect_type")), fontsize=9, color=(0.1, 0.1, 0.1))
            page1.insert_text(fitz.Point(230, row_y + 15), f"{d.get('area_percentage')}%", fontsize=9, color=(0.2, 0.2, 0.2))
            page1.insert_text(fitz.Point(310, row_y + 15), f"{d.get('confidence', 0.85)*100:.0f}%", fontsize=9, color=(0.2, 0.2, 0.2))
            page1.insert_text(fitz.Point(410, row_y + 15), f"{d.get('risk_score')}", fontsize=9, color=(0.8, 0.1, 0.1))
            page1.insert_text(fitz.Point(490, row_y + 15), f"W={d.get('severity_weight')}", fontsize=9, color=(0.4, 0.4, 0.4))
            
            row_y += 22

    # Footer Disclaimer & Attribution
    page1.draw_rect(fitz.Rect(30, 790, 565, 825), color=(0.9, 0.9, 0.9), fill=(0.96, 0.96, 0.96))
    page1.insert_text(fitz.Point(40, 804), inspection_data.get("disclaimer", "Standards-informed prototype condition rating."), fontsize=8, color=(0.4, 0.4, 0.4))
    page1.insert_text(fitz.Point(40, 816), "Dataset Attribution: dacl10k benchmark (CC BY-NC 4.0). Core Vision: FPN-EfficientNetB4 (MIT).", fontsize=8, color=(0.4, 0.4, 0.4))

    # ---------------------------------------------------------
    # PAGE 2: AI Structural Narrative & Engineering Advisory
    # ---------------------------------------------------------
    narrative = inspection_data.get("ai_engineering_narrative")
    if narrative:
        page2 = doc.new_page(width=595, height=842)
        
        # Header Banner
        page2.draw_rect(fitz.Rect(0, 0, 595, 60), color=(0.08, 0.18, 0.36), fill=(0.08, 0.18, 0.36))
        page2.insert_text(fitz.Point(30, 38), "AI STRUCTURAL NARRATIVE & ENGINEERING ADVISORY", fontsize=14, color=(1, 1, 1), fontname="helv")
        page2.insert_text(fitz.Point(420, 38), f"Model: {narrative.get('model_used', 'AI Assistant')}", fontsize=9, color=(0.8, 0.85, 1))

        curr_y = 85

        def draw_section(title, text_content, bg_color=(0.97, 0.98, 1.0)):
            nonlocal curr_y
            page2.insert_text(fitz.Point(30, curr_y), title, fontsize=11, color=(0.1, 0.2, 0.45), fontname="helv")
            curr_y += 8
            
            # Simple text wrap
            words = str(text_content).split()
            lines = []
            cur_line = []
            for w in words:
                cur_line.append(w)
                if len(" ".join(cur_line)) > 85:
                    lines.append(" ".join(cur_line))
                    cur_line = []
            if cur_line:
                lines.append(" ".join(cur_line))

            box_h = max(35, len(lines) * 16 + 18)
            page2.draw_rect(fitz.Rect(30, curr_y, 565, curr_y + box_h), color=(0.85, 0.88, 0.94), fill=bg_color)
            
            for l_idx, line in enumerate(lines):
                page2.insert_text(fitz.Point(45, curr_y + 18 + l_idx * 15), line, fontsize=9.5, color=(0.2, 0.2, 0.2))
            
            curr_y += box_h + 20

        # Section 1: Executive Narrative Summary
        draw_section("1. EXECUTIVE STRUCTURAL SUMMARY", narrative.get("summary_narrative", "Assessment complete."))

        # Section 2: Spatial Trajectory & Defect Spread
        draw_section("2. SPATIAL TRAJECTORY & CO-OCCURRENCE ANALYSIS", narrative.get("spatial_trajectory", "Analysis complete."))

        # Section 3: Root-Cause Degradation Mechanism
        draw_section("3. PROBABLE ROOT-CAUSE DEGRADATION HYPOTHESIS", narrative.get("root_cause_hypothesis", "Inspection required."))

        # Section 4: Recommended NDT Procedures
        ndt_list = narrative.get("recommended_ndt", [])
        page2.insert_text(fitz.Point(30, curr_y), "4. RECOMMENDED NON-DESTRUCTIVE TESTING (NDT) PROCEDURES", fontsize=11, color=(0.1, 0.2, 0.45))
        curr_y += 10
        
        box_h = max(40, len(ndt_list) * 20 + 15)
        page2.draw_rect(fitz.Rect(30, curr_y, 565, curr_y + box_h), color=(0.85, 0.88, 0.94), fill=(0.96, 0.98, 0.96))
        
        for n_idx, ndt_item in enumerate(ndt_list):
            page2.insert_text(fitz.Point(45, curr_y + 18 + n_idx * 18), f"[NDT-{n_idx+1}]  {ndt_item}", fontsize=9.5, color=(0.1, 0.35, 0.15))
        
        curr_y += box_h + 25

        # Advisory Disclaimer
        page2.draw_rect(fitz.Rect(30, 790, 565, 825), color=(0.9, 0.9, 0.9), fill=(0.96, 0.96, 0.96))
        page2.insert_text(fitz.Point(40, 804), "Advisory Notice: AI engineering commentary provides preliminary decision support for human inspectors.", fontsize=8, color=(0.4, 0.4, 0.4))
        page2.insert_text(fitz.Point(40, 816), "Field engineers must perform in-situ physical validation before structural intervention.", fontsize=8, color=(0.4, 0.4, 0.4))

    pdf_bytes = doc.tobytes()
    doc.close()

    if output_path:
        Path(output_path).write_bytes(pdf_bytes)

    return pdf_bytes
