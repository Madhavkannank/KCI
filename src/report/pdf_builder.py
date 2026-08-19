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
    Generates a printable PDF inspection report for bridge/infrastructure defect evaluation.

    Args:
        image_bytes: Original RGB input image bytes.
        overlay_bytes: Segmentation overlay image bytes.
        inspection_data: JSON output from risk engine evaluation.
        output_path: Optional file path to save the PDF.

    Returns:
        PDF document content as bytes.
    """
    doc = fitz.open()
    page = doc.new_page(width=595, height=842) # Standard A4 page (595 x 842 pt)

    # Document Header & Title Banner
    # Dark blue header rectangle
    page.draw_rect(fitz.Rect(0, 0, 595, 60), color=(0.08, 0.18, 0.36), fill=(0.08, 0.18, 0.36))
    page.insert_text(fitz.Point(30, 38), "INFRASTRUCTURE DEFECT INSPECTION REPORT", fontsize=16, color=(1, 1, 1), fontname="helv", fontfile=None)
    page.insert_text(fitz.Point(400, 38), "SIH 2026 | Problem T8-P4", fontsize=10, color=(0.8, 0.85, 1), fontname="helv")

    # Overview Metadata Box
    y_offset = 80
    page.draw_rect(fitz.Rect(30, y_offset, 565, y_offset + 65), color=(0.85, 0.88, 0.92), fill=(0.96, 0.97, 0.99))
    
    score = inspection_data.get("overall_risk_score", 0.0)
    rating = inspection_data.get("condition_rating", "Unknown")
    cs_state = inspection_data.get("condition_state", "CS1")
    priority = inspection_data.get("priority_level", "Low")
    total_defects = inspection_data.get("total_defects_found", 0)

    page.insert_text(fitz.Point(45, y_offset + 22), f"Condition Rating: {rating} ({cs_state})", fontsize=12, color=(0.1, 0.1, 0.1))
    page.insert_text(fitz.Point(45, y_offset + 42), f"Overall Defect Risk Score: {score} / 100", fontsize=11, color=(0.2, 0.2, 0.2))
    page.insert_text(fitz.Point(45, y_offset + 56), f"Inspection Priority Level: {priority}", fontsize=10, color=(0.3, 0.3, 0.3))

    page.insert_text(fitz.Point(340, y_offset + 22), f"Total Defects Segmented: {total_defects}", fontsize=11, color=(0.1, 0.1, 0.1))
    page.insert_text(fitz.Point(340, y_offset + 42), f"Compounding Mult: {inspection_data.get('compounding_factor', 1.0)}x", fontsize=10, color=(0.3, 0.3, 0.3))

    # Images Section (Side by Side: Original vs Segmentation Overlay)
    y_offset += 80
    page.insert_text(fitz.Point(30, y_offset), "SOURCE IMAGE & DEFECT SEGMENTATION OVERLAY", fontsize=12, color=(0.08, 0.18, 0.36))

    y_img = y_offset + 10
    img_w, img_h = 255, 180
    
    # Original Image
    rect_orig = fitz.Rect(30, y_img, 30 + img_w, y_img + img_h)
    page.insert_image(rect_orig, stream=image_bytes)
    page.draw_rect(rect_orig, color=(0.7, 0.7, 0.7), width=1)
    page.insert_text(fitz.Point(30, y_img + img_h + 15), "Original Bridge Inspection Image", fontsize=9, color=(0.4, 0.4, 0.4))

    # Overlay Image
    rect_over = fitz.Rect(310, y_img, 310 + img_w, y_img + img_h)
    page.insert_image(rect_over, stream=overlay_bytes)
    page.draw_rect(rect_over, color=(0.7, 0.7, 0.7), width=1)
    page.insert_text(fitz.Point(310, y_img + img_h + 15), "Segmented Defect Overlay (Multi-Class)", fontsize=9, color=(0.4, 0.4, 0.4))

    # Defect Table Section
    y_offset = y_img + img_h + 35
    page.insert_text(fitz.Point(30, y_offset), "PRIORITIZED DEFECT BREAKDOWN & SEVERITY ASSESSMENT", fontsize=12, color=(0.08, 0.18, 0.36))

    table_top = y_offset + 10
    # Header row
    page.draw_rect(fitz.Rect(30, table_top, 565, table_top + 20), color=(0.08, 0.18, 0.36), fill=(0.08, 0.18, 0.36))
    headers = [("Rank", 40), ("Defect Type", 140), ("Area %", 230), ("Confidence", 310), ("Risk Score", 410), ("Rationale", 480)]
    for h_text, x_pos in headers:
        page.insert_text(fitz.Point(x_pos, table_top + 14), h_text, fontsize=9, color=(1, 1, 1))

    row_y = table_top + 20
    defects = inspection_data.get("defects", [])
    
    if not defects:
        page.draw_rect(fitz.Rect(30, row_y, 565, row_y + 25), color=(0.9, 0.9, 0.9), fill=(0.97, 0.97, 0.97))
        page.insert_text(fitz.Point(40, row_y + 16), "No critical structural defects detected.", fontsize=10, color=(0.4, 0.4, 0.4))
        row_y += 25
    else:
        for idx, d in enumerate(defects[:8]): # Fit top 8 defects on single page table
            bg_color = (0.95, 0.96, 0.98) if idx % 2 == 0 else (1, 1, 1)
            page.draw_rect(fitz.Rect(30, row_y, 565, row_y + 22), color=(0.85, 0.85, 0.85), fill=bg_color)
            
            page.insert_text(fitz.Point(40, row_y + 15), f"#{d.get('inspection_priority', idx+1)}", fontsize=9, color=(0.1, 0.1, 0.1))
            page.insert_text(fitz.Point(140, row_y + 15), str(d.get("defect_type")), fontsize=9, color=(0.1, 0.1, 0.1))
            page.insert_text(fitz.Point(230, row_y + 15), f"{d.get('area_percentage')}%", fontsize=9, color=(0.2, 0.2, 0.2))
            page.insert_text(fitz.Point(310, row_y + 15), f"{d.get('confidence', 0.85)*100:.0f}%", fontsize=9, color=(0.2, 0.2, 0.2))
            page.insert_text(fitz.Point(410, row_y + 15), f"{d.get('risk_score')}", fontsize=9, color=(0.8, 0.1, 0.1))
            page.insert_text(fitz.Point(480, row_y + 15), f"W={d.get('severity_weight')}", fontsize=9, color=(0.4, 0.4, 0.4))
            
            row_y += 22

    # Footer Disclaimer & Attribution
    page.draw_rect(fitz.Rect(30, 790, 565, 825), color=(0.9, 0.9, 0.9), fill=(0.96, 0.96, 0.96))
    page.insert_text(fitz.Point(40, 804), inspection_data.get("disclaimer", "Prototype condition rating."), fontsize=8, color=(0.4, 0.4, 0.4))
    page.insert_text(fitz.Point(40, 816), "Dataset Attribution: dacl10k benchmark dataset (CC BY-NC 4.0).", fontsize=8, color=(0.4, 0.4, 0.4))

    pdf_bytes = doc.tobytes()
    doc.close()

    if output_path:
        Path(output_path).write_bytes(pdf_bytes)

    return pdf_bytes
