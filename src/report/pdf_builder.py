"""
High-Density Multi-Page Vector PDF Inspection Report Builder
Smart India Hackathon 2026 | Problem Statement T8-P4
AI-Based Infrastructure Defect Detection & Severity Assessment

Generates a professional 3-Page Engineering Inspection Dossier:
- Page 1: Executive Inspection Summary, KPI Cards, Side-by-Side Visual Panels, Top Priority Table
- Page 2: Detailed Defect Findings, Centroid Spatial Trajectory, Mathematical Risk Formula, Grounded AI Narrative
- Page 3: Primary FPN Model Metrics, Suggested Human Follow-Up, Limitations, Licensing & Attribution
"""

import io
import time
import datetime
from pathlib import Path
from typing import Dict, Any, Optional, List
import fitz  # PyMuPDF

def draw_header_banner(page: fitz.Page, title_text: str):
    """Draws top navy header banner with document title."""
    page.draw_rect(fitz.Rect(0, 0, 595, 46), color=(0.06, 0.14, 0.28), fill=(0.06, 0.14, 0.28))
    page.insert_text(fitz.Point(30, 29), title_text, fontsize=12, color=(1, 1, 1), fontname="helv")

def draw_footer_banner(page: fitz.Page, disclaimer_text: str, page_num: int, total_pages: int = 3):
    """Draws bottom footer with standard disclaimer and dataset attribution."""
    page.draw_rect(fitz.Rect(30, 804, 565, 834), color=(0.88, 0.90, 0.94), fill=(0.96, 0.97, 0.99))
    page.insert_text(fitz.Point(38, 816), disclaimer_text, fontsize=7.8, color=(0.35, 0.35, 0.35))
    page.insert_text(fitz.Point(38, 826), "Dataset Attribution: dacl10k (CC BY-NC 4.0). Core Vision: KCI Segmentation Pipeline. SIH 2026 T8-P4.", fontsize=7.8, color=(0.35, 0.35, 0.35))
    page.insert_text(fitz.Point(515, 821), f"Page {page_num} of {total_pages}", fontsize=8.2, color=(0.4, 0.4, 0.4))

def wrap_text_lines(text: str, max_chars: int = 70) -> List[str]:
    """Wraps text into neat lines for PDF paragraph rendering."""
    lines = []
    for paragraph in str(text).splitlines() or [""]:
        words = paragraph.split()
        if not words:
            lines.append("")
            continue
        current_line: List[str] = []
        for w in words:
            candidate = " ".join(current_line + [w])
            if current_line and len(candidate) > max_chars:
                lines.append(" ".join(current_line))
                current_line = [w]
            else:
                current_line.append(w)
        if current_line:
            lines.append(" ".join(current_line))
    return lines

def generate_pdf_report(
    image_bytes: bytes,
    overlay_bytes: bytes,
    inspection_data: Dict[str, Any],
    output_path: Optional[str] = None
) -> bytes:
    """
    Generates a comprehensive 3-page vector PDF inspection report for bridge infrastructure defects.
    """
    doc = fitz.open()

    # Shared Inspection Data
    score = float(inspection_data.get("overall_risk_score", 0.0))
    rating = str(inspection_data.get("condition_rating", "Fair"))
    cs_state = str(inspection_data.get("condition_state", "CS2"))
    priority = str(inspection_data.get("priority_level", "Medium"))
    defects = inspection_data.get("defects") or []
    total_regions = int(inspection_data.get("total_defects_found") or len(defects))
    co_occur = bool(inspection_data.get("co_occurrence_detected", False))
    comp_factor = float(inspection_data.get("compounding_factor") or (1.20 if co_occur else 1.0))
    narrative = inspection_data.get("ai_engineering_narrative") or {}

    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    insp_id = f"INSP-{int(time.time()) % 1000000:06d}-T8"

    # Color definitions for Condition State
    if cs_state == "CS4":
        cs_badge_bg = (0.95, 0.85, 0.85)
        cs_badge_border = (0.85, 0.2, 0.2)
        cs_text_color = (0.75, 0.1, 0.1)
    elif cs_state == "CS3":
        cs_badge_bg = (0.98, 0.90, 0.80)
        cs_badge_border = (0.9, 0.5, 0.1)
        cs_text_color = (0.8, 0.35, 0.05)
    elif cs_state == "CS2":
        cs_badge_bg = (0.98, 0.96, 0.82)
        cs_badge_border = (0.85, 0.75, 0.1)
        cs_text_color = (0.6, 0.5, 0.0)
    else:
        cs_badge_bg = (0.85, 0.95, 0.85)
        cs_badge_border = (0.2, 0.7, 0.2)
        cs_text_color = (0.1, 0.55, 0.1)

    # =========================================================================
    # PAGE 1: EXECUTIVE INSPECTION SUMMARY & TOP PRIORITY FINDINGS
    # =========================================================================
    p1 = doc.new_page(width=595, height=842)
    draw_header_banner(p1, "KANDHARI CONSTRUCTION INTELLIGENCE — DEFECT INSPECTION DOSSIER")

    # 1. Metadata Block
    p1.draw_rect(fitz.Rect(30, 68, 565, 104), color=(0.85, 0.88, 0.92), fill=(0.97, 0.98, 0.99))
    p1.insert_text(fitz.Point(40, 83), f"Inspection ID: {insp_id}", fontsize=8.5, color=(0.1, 0.15, 0.25), fontname="helv")
    p1.insert_text(fitz.Point(40, 96), f"Timestamp: {now_str}", fontsize=8.5, color=(0.3, 0.3, 0.3))
    p1.insert_text(fitz.Point(230, 83), "Assessment Mode: Standards-Informed Prototype Condition Assessment", fontsize=8.5, color=(0.1, 0.15, 0.25))
    p1.insert_text(fitz.Point(230, 96), f"Source Target: Bridge Component Inspection Imagery (dacl10k v2)", fontsize=8.5, color=(0.3, 0.3, 0.3))

    # 2. Executive KPI Cards (4 Cards)
    card_w = 127
    card_h = 44
    card_y = 124
    
    cards_data = [
        ("PROTOTYPE CONDITION", f"{cs_state} ({rating})", cs_badge_bg, cs_badge_border, cs_text_color),
        ("COMPOSITE RISK SCORE", f"{score:.1f} / 100", (0.95, 0.96, 0.99), (0.75, 0.82, 0.95), (0.1, 0.2, 0.5)),
        ("INSPECTION PRIORITY", f"{priority} Action", (0.96, 0.96, 0.98), (0.8, 0.8, 0.88), (0.2, 0.2, 0.3)),
        ("DETECTED REGIONS", f"{total_regions} Regions ({comp_factor:.2f}x)", (0.95, 0.97, 0.96), (0.75, 0.88, 0.8), (0.1, 0.45, 0.2)),
    ]

    for idx, (label, val, bg_c, border_c, txt_c) in enumerate(cards_data):
        cx = 30 + idx * (card_w + 9)
        p1.draw_rect(fitz.Rect(cx, card_y, cx + card_w, card_y + card_h), color=border_c, fill=bg_c)
        p1.insert_text(fitz.Point(cx + 8, card_y + 14), label, fontsize=7.5, color=(0.4, 0.45, 0.5), fontname="helv")
        p1.insert_text(fitz.Point(cx + 8, card_y + 32), val, fontsize=11, color=txt_c, fontname="helv")

    # 3. Side-by-Side Visual Inspection Panels
    img_y = 188
    img_w = 260
    img_h = 160

    # Left: Field Source Image
    p1.draw_rect(fitz.Rect(30, img_y, 30 + img_w, img_y + img_h), color=(0.8, 0.85, 0.9))
    p1.insert_image(fitz.Rect(30, img_y, 30 + img_w, img_y + img_h), stream=image_bytes)
    p1.insert_text(fitz.Point(32, img_y + img_h + 14), "Figure 1: Field Source Imagery (High-Resolution Visual Capture)", fontsize=8.2, color=(0.3, 0.3, 0.3))

    # Right: AI Segmentation Overlay
    p1.draw_rect(fitz.Rect(305, img_y, 305 + img_w, img_y + img_h), color=(0.8, 0.85, 0.9))
    p1.insert_image(fitz.Rect(305, img_y, 305 + img_w, img_y + img_h), stream=overlay_bytes)
    p1.insert_text(fitz.Point(307, img_y + img_h + 14), "Figure 2: AI Multi-Class Defect Segmentation Mask Overlay", fontsize=8.2, color=(0.3, 0.3, 0.3))

    # 4. Top Priority Findings Table
    tbl_top = img_y + img_h + 38
    p1.insert_text(fitz.Point(30, tbl_top), "TOP PRIORITY DETECTED REGIONS (AASHTO-INFORMED RANKING)", fontsize=10.5, color=(0.08, 0.16, 0.32), fontname="helv")

    # Table Header Row
    tbl_header_y = tbl_top + 8
    p1.draw_rect(fitz.Rect(30, tbl_header_y, 565, tbl_header_y + 18), color=(0.12, 0.22, 0.40), fill=(0.12, 0.22, 0.40))
    
    headers_p1 = [
        ("Rank", 36),
        ("Defect Class", 72),
        ("Centroid Location (x, y)", 175),
        ("BBox [WxH]", 285),
        ("Area %", 360),
        ("Conf.", 420),
        ("Risk", 475),
        ("Weight", 525)
    ]
    for h_txt, x_p in headers_p1:
        p1.insert_text(fitz.Point(x_p, tbl_header_y + 12), h_txt, fontsize=8.2, color=(1, 1, 1), fontname="helv")

    # Table Rows (Top 10 regions)
    row_y = tbl_header_y + 18
    top_10_defects = defects[:10]
    
    if not top_10_defects:
        p1.draw_rect(fitz.Rect(30, row_y, 565, row_y + 24), color=(0.88, 0.90, 0.94), fill=(0.97, 0.98, 0.99))
        p1.insert_text(fitz.Point(40, row_y + 16), "No critical structural defect regions segmented above minimum threshold.", fontsize=9, color=(0.4, 0.4, 0.4))
        row_y += 24
    else:
        for idx, d in enumerate(top_10_defects):
            bg_c = (0.95, 0.97, 0.99) if idx % 2 == 0 else (1, 1, 1)
            p1.draw_rect(fitz.Rect(30, row_y, 565, row_y + 18), color=(0.88, 0.90, 0.94), fill=bg_c)
            
            centroid = d.get("centroid") or {}
            bbox = d.get("bounding_box") or {}
            cx = float(centroid.get("x") or 0.0)
            cy = float(centroid.get("y") or 0.0)
            bw = int(bbox.get("width") or 0)
            bh = int(bbox.get("height") or 0)
            area_pct = float(d.get("area_percentage") or 0.0)
            conf = float(d.get("confidence") if d.get("confidence") is not None else 0.85)
            sev_w = float(d.get("severity_weight") if d.get("severity_weight") is not None else 0.20)

            p1.insert_text(fitz.Point(36, row_y + 13), f"#{d.get('inspection_priority', idx+1)}", fontsize=8.2, color=(0.1, 0.1, 0.1), fontname="helv")
            p1.insert_text(fitz.Point(72, row_y + 13), str(d.get("defect_type", "Unknown")), fontsize=8.2, color=(0.1, 0.1, 0.1), fontname="helv")
            p1.insert_text(fitz.Point(175, row_y + 13), f"x: {cx:.1f}, y: {cy:.1f}", fontsize=8.2, color=(0.25, 0.25, 0.25))
            p1.insert_text(fitz.Point(285, row_y + 13), f"[{bw} x {bh}]", fontsize=8.2, color=(0.35, 0.35, 0.35))
            p1.insert_text(fitz.Point(360, row_y + 13), f"{area_pct:.3f}%", fontsize=8.2, color=(0.15, 0.15, 0.15))
            p1.insert_text(fitz.Point(420, row_y + 13), f"{conf*100:.0f}%", fontsize=8.2, color=(0.2, 0.2, 0.2))
            
            r_score = float(d.get('risk_score') or 0.0)
            score_color = (0.75, 0.1, 0.1) if r_score >= 40 else (0.2, 0.2, 0.2)
            p1.insert_text(fitz.Point(475, row_y + 13), f"{r_score:.1f}", fontsize=8.2, color=score_color, fontname="helv")
            p1.insert_text(fitz.Point(525, row_y + 13), f"W={sev_w:.2f}", fontsize=8.2, color=(0.4, 0.4, 0.4))
            
            row_y += 18

    # Note on Table Truncation
    if top_10_defects:
        p1.insert_text(fitz.Point(32, row_y + 15), f"* Displaying top {len(top_10_defects)} highest-priority defect regions. Full breakdown continued on Page 2.", fontsize=7.8, color=(0.45, 0.45, 0.45))

    draw_footer_banner(p1, "Kandhari Construction Intelligence. Standards-Informed Prototype Condition Assessment.", 1, 3)

    # =========================================================================
    # PAGE 2: DETAILED DEFECT FINDINGS, SPATIAL SPREAD & RISK FORMULATION
    # =========================================================================
    p2 = doc.new_page(width=595, height=842)
    draw_header_banner(p2, "KANDHARI CONSTRUCTION INTELLIGENCE — DETAILED DEFECT FINDINGS")

    curr_y = 72

    # 1. Secondary Defect Findings Table (Regions #11 to #18)
    secondary_defects = defects[10:18]
    p2.insert_text(fitz.Point(30, curr_y), f"SECONDARY DETECTED REGIONS ", fontsize=10.5, color=(0.08, 0.16, 0.32), fontname="helv")
    curr_y += 8

    p2.draw_rect(fitz.Rect(30, curr_y, 565, curr_y + 18), color=(0.12, 0.22, 0.40), fill=(0.12, 0.22, 0.40))
    for h_txt, x_p in headers_p1:
        p2.insert_text(fitz.Point(x_p, curr_y + 12), h_txt, fontsize=8.2, color=(1, 1, 1), fontname="helv")
    curr_y += 18

    if not secondary_defects:
        p2.draw_rect(fitz.Rect(30, curr_y, 565, curr_y + 24), color=(0.88, 0.90, 0.94), fill=(0.97, 0.98, 0.99))
        p2.insert_text(fitz.Point(40, curr_y + 16), "All detected structural defect regions completely cataloged in Page 1 primary table.", fontsize=8.8, color=(0.4, 0.4, 0.4))
        curr_y += 24
    else:
        for idx, d in enumerate(secondary_defects):
            bg_c = (0.95, 0.97, 0.99) if idx % 2 == 0 else (1, 1, 1)
            p2.draw_rect(fitz.Rect(30, curr_y, 565, curr_y + 17), color=(0.88, 0.90, 0.94), fill=bg_c)
            
            centroid = d.get("centroid") or {}
            bbox = d.get("bounding_box") or {}
            cx = float(centroid.get("x") or 0.0)
            cy = float(centroid.get("y") or 0.0)
            bw = int(bbox.get("width") or 0)
            bh = int(bbox.get("height") or 0)
            area_pct = float(d.get("area_percentage") or 0.0)
            conf = float(d.get("confidence") if d.get("confidence") is not None else 0.85)
            sev_w = float(d.get("severity_weight") if d.get("severity_weight") is not None else 0.20)

            p2.insert_text(fitz.Point(36, curr_y + 12), f"#{d.get('inspection_priority', idx+11)}", fontsize=8.0, color=(0.1, 0.1, 0.1), fontname="helv")
            p2.insert_text(fitz.Point(72, curr_y + 12), str(d.get("defect_type", "Unknown")), fontsize=8.0, color=(0.1, 0.1, 0.1), fontname="helv")
            p2.insert_text(fitz.Point(175, curr_y + 12), f"x: {cx:.1f}, y: {cy:.1f}", fontsize=8.0, color=(0.25, 0.25, 0.25))
            p2.insert_text(fitz.Point(285, curr_y + 12), f"[{bw} x {bh}]", fontsize=8.0, color=(0.35, 0.35, 0.35))
            p2.insert_text(fitz.Point(360, curr_y + 12), f"{area_pct:.3f}%", fontsize=8.0, color=(0.15, 0.15, 0.15))
            p2.insert_text(fitz.Point(420, curr_y + 12), f"{conf*100:.0f}%", fontsize=8.0, color=(0.2, 0.2, 0.2))
            p2.insert_text(fitz.Point(475, curr_y + 12), f"{float(d.get('risk_score') or 0.0):.1f}", fontsize=8.0, color=(0.2, 0.2, 0.2))
            p2.insert_text(fitz.Point(525, curr_y + 12), f"W={sev_w:.2f}", fontsize=8.0, color=(0.4, 0.4, 0.4))
            curr_y += 17

    curr_y += 28

    # 2. Section: Spatial Distribution & Trajectory Analysis
    p2.insert_text(fitz.Point(30, curr_y), "SPATIAL SPREAD & DEFECT INTERACTION ANALYSIS", fontsize=10.5, color=(0.08, 0.16, 0.32), fontname="helv")
    curr_y += 8

    spatial_text = narrative.get("spatial_trajectory", (
        "Spatial coordinate analysis indicates localized defect clustering. "
        "Interacting defect regions show close centroid proximity accelerating localized cross-sectional loss."
    ))
    spatial_lines = wrap_text_lines(spatial_text, max_chars=82)
    sp_h = max(42, len(spatial_lines) * 13 + 16)

    p2.draw_rect(fitz.Rect(30, curr_y, 565, curr_y + sp_h), color=(0.82, 0.86, 0.92), fill=(0.97, 0.98, 1.0))
    for l_idx, l in enumerate(spatial_lines):
        p2.insert_text(fitz.Point(38, curr_y + 14 + l_idx * 13), l, fontsize=8.6, color=(0.2, 0.25, 0.35))
    
    curr_y += sp_h + 28

    # 3. Section: Mathematical Risk Assessment Formulation (Single Linear Weighting)
    p2.insert_text(fitz.Point(30, curr_y), "MATHEMATICAL CONDITION / RISK FORMULATION (AASHTO-INFORMED)", fontsize=10.5, color=(0.08, 0.16, 0.32), fontname="helv")
    curr_y += 8

    formula_h = 76
    p2.draw_rect(fitz.Rect(30, curr_y, 565, curr_y + formula_h), color=(0.82, 0.86, 0.92), fill=(0.95, 0.97, 0.99))
    
    p2.insert_text(fitz.Point(38, curr_y + 14), "• Extent Index: Si = min(100, Confidence_i x sqrt(Ar_i) x 1000)", fontsize=8.5, color=(0.2, 0.25, 0.35))
    p2.insert_text(fitz.Point(38, curr_y + 28), "• Region Risk Score: Ri = Si x W_di x C_comp (Component multiplier: Bearing/EJoint 1.35x, Drainage/JTape 1.20x)", fontsize=8.5, color=(0.2, 0.25, 0.35))
    p2.insert_text(fitz.Point(38, curr_y + 42), "• Compounding Co-occurrence Multiplier: C_mult = 1.20x when 2+ structural defect classes co-occur", fontsize=8.5, color=(0.2, 0.25, 0.35))
    p2.insert_text(fitz.Point(38, curr_y + 56), "• Composite Overall Risk Score: R = min(100, Sum_class[ max(Ri) + 0.25*Sum(other Ri) ] x C_mult )", fontsize=8.5, color=(0.1, 0.15, 0.35), fontname="helv")
    p2.insert_text(fitz.Point(38, curr_y + 70), "• AASHTO Condition States: CS1 Good (0-20), CS2 Fair (20-45), CS3 Poor (45-75), CS4 Severe (>=75)", fontsize=8.5, color=(0.2, 0.25, 0.35))

    curr_y += formula_h + 28

    # 4. Section: AI-Generated Structural Narrative & Degradation Hypotheses (With Explicit Data Disclosure)
    model_source = narrative.get("model_used", "AI Advisory Assistant")
    p2.insert_text(fitz.Point(30, curr_y), f"AI-GENERATED INSPECTION NARRATIVE & HYPOTHESIS ({model_source})", fontsize=10.5, color=(0.08, 0.16, 0.32), fontname="helv")
    curr_y += 8

    # Box 1: Executive Commentary
    summary_text = narrative.get("summary_narrative", (
        f"Automated computer vision inspection segmented {total_regions} structural defect regions. "
        f"The element is evaluated at Condition State {cs_state} with a calculated composite risk score of {score:.1f}/100."
    ))
    sum_lines = wrap_text_lines(summary_text, max_chars=82)
    sum_h = max(38, len(sum_lines) * 13 + 18)

    p2.draw_rect(fitz.Rect(30, curr_y, 565, curr_y + sum_h), color=(0.80, 0.85, 0.92), fill=(0.98, 0.98, 1.0))
    p2.insert_text(fitz.Point(38, curr_y + 12), "Executive Narrative Synthesis:", fontsize=8.5, color=(0.1, 0.2, 0.4), fontname="helv")
    for l_idx, l in enumerate(sum_lines):
        p2.insert_text(fitz.Point(38, curr_y + 26 + l_idx * 13), l, fontsize=8.6, color=(0.2, 0.2, 0.2))
    
    curr_y += sum_h + 16

    # Box 2: Probable Root Cause Hypothesis & LLM Disclosure
    cause_text = narrative.get("root_cause_hypothesis", (
        "Probable Degradation Hypothesis: Visual evidence suggests concrete cover delamination, likely initiated by rebar corrosion expansion, "
        "moisture ingress, or advancing carbonation. In-situ core sampling and chemical testing required to confirm."
    ))
    cause_lines = wrap_text_lines(cause_text, max_chars=82)
    cause_h = max(38, len(cause_lines) * 13 + 28)

    p2.draw_rect(fitz.Rect(30, curr_y, 565, curr_y + cause_h), color=(0.92, 0.85, 0.80), fill=(0.99, 0.98, 0.96))
    p2.insert_text(fitz.Point(38, curr_y + 12), "Probable Degradation Mechanism (Hypothesis for Human Engineering Review):", fontsize=8.5, color=(0.6, 0.25, 0.05), fontname="helv")
    for l_idx, l in enumerate(cause_lines):
        p2.insert_text(fitz.Point(38, curr_y + 26 + l_idx * 13), l, fontsize=8.6, color=(0.25, 0.2, 0.2))
    
    # One-line LLM Data Source Disclosure
    p2.insert_text(fitz.Point(38, curr_y + cause_h - 6), "* LLM Data Source Notice: Narrative synthesis generated from structured detection metadata; not an independent visual re-analysis.", fontsize=7.5, color=(0.4, 0.3, 0.2), fontname="helv")

    draw_footer_banner(p2, "Kandhari Construction Intelligence. Grounded AI Narrative & Risk Assessment.", 2, 3)

    # =========================================================================
    # PAGE 3: METHODOLOGY, BENCHMARKS, FOLLOW-UP & LICENSING
    # =========================================================================
    p3 = doc.new_page(width=595, height=842)
    draw_header_banner(p3, "KANDHARI CONSTRUCTION INTELLIGENCE — METHODOLOGY & BENCHMARKS")

    p3_y = 72

    # 1. Section: Primary Vision Segmentation Model
    p3.insert_text(fitz.Point(30, p3_y), "1. PRIMARY VISION SEGMENTATION & COMPONENT-AWARE ENGINE", fontsize=10.5, color=(0.08, 0.16, 0.32), fontname="helv")
    p3_y += 8

    p3.draw_rect(fitz.Rect(30, p3_y, 565, p3_y + 80), color=(0.82, 0.86, 0.92), fill=(0.96, 0.97, 0.99))
    p3.insert_text(fitz.Point(38, p3_y + 14), "• Architecture: Multi-Label Semantic Segmentation (SegFormer MiT-B5 / FPN-EfficientNet-B4 fallback)", fontsize=8.5, color=(0.2, 0.25, 0.35))
    p3.insert_text(fitz.Point(38, p3_y + 29), "• Taxonomy: 15 Structural Defect Classes + 5 Bridge Component Classes (Bearing, EJoint, Drainage, JTape, PEquipment)", fontsize=8.5, color=(0.1, 0.2, 0.45), fontname="helv")
    p3.insert_text(fitz.Point(38, p3_y + 44), "• Inference Mode: Sliding-window tiled inference (25% overlap) preserving hairline cracks on high-res imagery", fontsize=8.5, color=(0.2, 0.25, 0.35))
    p3.insert_text(fitz.Point(38, p3_y + 59), "• Training Data: dacl10k v2 (19 classes) + S2DS + VT Corrosion + DeepCrack + Concrete Crack Seg + Pseudo-Bridge", fontsize=8.5, color=(0.2, 0.25, 0.35))
    p3.insert_text(fitz.Point(38, p3_y + 74), "• Risk Engine: Deterministic AASHTO-informed scoring with component overlap multipliers & cosmetic caps", fontsize=8.5, color=(0.2, 0.25, 0.35))
    
    p3_y += 80 + 26

    # 2. Section: Suggested Human Follow-Up & NDT
    p3.insert_text(fitz.Point(30, p3_y), "2. SUGGESTED HUMAN FOLLOW-UP & FIELD TESTING ACTIONS", fontsize=10.5, color=(0.08, 0.16, 0.32), fontname="helv")
    p3_y += 8

    follow_up_txt = narrative.get("suggested_follow_up", "Detailed physical examination recommended for all CS3/CS4 priority defect locations.")
    ndt_raw = narrative.get("recommended_ndt")
    if isinstance(ndt_raw, str):
        ndt_list = [ndt_raw]
    elif isinstance(ndt_raw, list) and ndt_raw:
        ndt_list = [str(item) for item in ndt_raw]
    else:
        ndt_list = [
            "Ultrasonic Pulse Velocity (UPV) testing",
            "Rebound Hammer Testing (IS 13311 / ASTM C805)",
            "Cover Meter / GPR Rebar Depth Survey",
            "Half-Cell Potential Measurement (ASTM C876)",
        ]

    fu_lines = wrap_text_lines(f"- {follow_up_txt}", max_chars=72)
    ndt_str = ", ".join(ndt_list)
    ndt_lines = wrap_text_lines(f"- {ndt_str}", max_chars=72)

    box_h = 36 + (len(fu_lines) + len(ndt_lines)) * 13
    p3.draw_rect(fitz.Rect(30, p3_y, 565, p3_y + box_h), color=(0.80, 0.88, 0.82), fill=(0.96, 0.98, 0.96))
    
    line_cur = p3_y + 14
    p3.insert_text(fitz.Point(38, line_cur), "• Recommended In-Situ Actions:", fontsize=8.5, color=(0.1, 0.4, 0.15), fontname="helv")
    line_cur += 14
    for l in fu_lines:
        p3.insert_text(fitz.Point(48, line_cur), l, fontsize=8.5, color=(0.2, 0.25, 0.2))
        line_cur += 13

    p3.insert_text(fitz.Point(38, line_cur), "• Optional Site-Specific Non-Destructive Testing (NDT) Considerations:", fontsize=8.5, color=(0.1, 0.4, 0.15), fontname="helv")
    line_cur += 14
    for l in ndt_lines:
        p3.insert_text(fitz.Point(48, line_cur), l, fontsize=8.5, color=(0.2, 0.25, 0.2))
        line_cur += 13

    p3_y += box_h + 26

    # 3. Section: Limitations & Engineering Disclaimer
    p3.insert_text(fitz.Point(30, p3_y), "3. PROTOTYPE LIMITATIONS & OPERATIONAL DISCLAIMER", fontsize=10.5, color=(0.08, 0.16, 0.32), fontname="helv")
    p3_y += 8

    lim_1 = wrap_text_lines("• Preliminary Visual Screening Only: Automated outputs provide advisory defect localization and prioritization.", max_chars=78)
    lim_2 = wrap_text_lines("• Domain & Resolution Limits: Potential domain shift under variable field lighting. Sub-millimeter hairline cracks require tactile gauge review.", max_chars=78)
    lim_3 = wrap_text_lines("• LLM Narrative Data Source: Narrative synthesis generated from structured detection data; not an independent visual re-analysis.", max_chars=78)
    lim_4 = wrap_text_lines("• Regulatory Notice: Does not constitute or replace official structural engineering certification (AASHTO / IRC / IS Standards).", max_chars=78)

    all_lim = lim_1 + lim_2 + lim_3 + lim_4
    lim_h = 16 + len(all_lim) * 13
    p3.draw_rect(fitz.Rect(30, p3_y, 565, p3_y + lim_h), color=(0.88, 0.88, 0.92), fill=(0.97, 0.97, 0.98))
    
    l_cur = p3_y + 14
    for idx, l in enumerate(all_lim):
        c_txt = (0.55, 0.1, 0.1) if "Regulatory Notice" in l or (idx >= len(lim_1) + len(lim_2) + len(lim_3)) else (0.25, 0.25, 0.3)
        p3.insert_text(fitz.Point(38, l_cur), l, fontsize=8.5, color=c_txt)
        l_cur += 13

    p3_y += lim_h + 26

    # 4. Section: Dataset Attribution & Software Licenses
    p3.insert_text(fitz.Point(30, p3_y), "4. DATASET ATTRIBUTION & OPEN-SOURCE LICENSING", fontsize=10.5, color=(0.08, 0.16, 0.32), fontname="helv")
    p3_y += 8

    lic_1 = wrap_text_lines("• Primary Dataset: dacl10k Benchmark Dataset (Roesch et al., IEEE/CVF WACV 2024), licensed under CC BY-NC 4.0 (Non-Commercial).", max_chars=78)
    lic_2 = wrap_text_lines("• Core Architecture Software Stack: PyTorch (BSD), segmentation_models_pytorch (MIT), OpenCV (Apache-2.0), FastAPI (MIT).", max_chars=78)

    all_lic = lic_1 + lic_2
    lic_h = 16 + len(all_lic) * 13
    p3.draw_rect(fitz.Rect(30, p3_y, 565, p3_y + lic_h), color=(0.85, 0.88, 0.92), fill=(0.96, 0.97, 0.99))
    
    l_cur = p3_y + 14
    for l in all_lic:
        p3.insert_text(fitz.Point(38, l_cur), l, fontsize=8.5, color=(0.25, 0.25, 0.3))
        l_cur += 13

    draw_footer_banner(p3, "Kandhari Construction Intelligence. Standards-Informed Infrastructure Defect Risk Assessment.", 3, 3)

    pdf_bytes = doc.tobytes()
    doc.close()

    if output_path:
        Path(output_path).write_bytes(pdf_bytes)

    return pdf_bytes
