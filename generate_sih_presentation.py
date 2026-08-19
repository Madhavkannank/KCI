"""
Generate factually verified, evidence-backed SIH 2026 Idea Presentation
for Problem Statement T8-P4 (AI-Based Infrastructure Defect Detection and Severity Assessment).
Source of Truth: Active SIH Project Repository & Empirical Checkpoints.
"""

from pathlib import Path
import pptx
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor

TEMPLATE_PATH = "C:/Users/madha/Downloads/SIH2026-IDEA-Presentation-Format.pptx"
OUTPUT_PATH = "C:/Users/madha/Downloads/SIH2026_T8-P4_InfraGuard_AI_Presentation.pptx"

def create_presentation():
    prs = Presentation(TEMPLATE_PATH)
    print(f"Loaded template with {len(prs.slides)} slides.")

    # ----------------------------------------------------
    # SLIDE 1: Title Page
    # ----------------------------------------------------
    slide1 = prs.slides[0]
    for shape in slide1.shapes:
        if shape.has_text_frame:
            for p in shape.text_frame.paragraphs:
                txt = p.text
                if "Problem Statement ID" in txt or "Problem Statement Title" in txt or "Theme-" in txt:
                    shape.text_frame.clear()
                    
                    lines = [
                        ("Problem Statement ID: ", "T8-P4"),
                        ("Problem Statement Title: ", "AI-Based Infrastructure Defect Detection and Severity Assessment"),
                        ("Theme: ", "Robotics & Drones (Theme 8)"),
                        ("PS Category: ", "Software"),
                        ("Team ID: ", "[Your Registered Team ID]"),
                        ("Team Name: ", "[Your Registered Team Name]"),
                    ]
                    for label, val in lines:
                        para = shape.text_frame.add_paragraph()
                        para.font.size = Pt(14)
                        r1 = para.add_run()
                        r1.text = label
                        r1.font.bold = True
                        r1.font.color.rgb = RGBColor(20, 40, 85)
                        
                        r2 = para.add_run()
                        r2.text = val
                        r2.font.bold = False
                        r2.font.color.rgb = RGBColor(50, 50, 50)
                    break

    # Helper function to populate content slides cleanly
    def fill_slide_content(slide, title_text, sections):
        # Update title
        for shape in slide.shapes:
            if shape.has_text_frame and shape.name.startswith("Title"):
                shape.text_frame.text = title_text
                if shape.text_frame.paragraphs:
                    shape.text_frame.paragraphs[0].font.bold = True
                    shape.text_frame.paragraphs[0].font.size = Pt(22)
                    shape.text_frame.paragraphs[0].font.color.rgb = RGBColor(10, 30, 80)

        # Update main text box
        for shape in slide.shapes:
            if shape.has_text_frame and shape.name.startswith("TextBox"):
                shape.text_frame.clear()
                for sec_idx, (heading, bullets) in enumerate(sections):
                    if sec_idx > 0:
                        empty_p = shape.text_frame.add_paragraph()
                        empty_p.font.size = Pt(4)
                    
                    # Section Header
                    hp = shape.text_frame.add_paragraph()
                    hp.font.size = Pt(13)
                    hr = hp.add_run()
                    hr.text = f"• {heading}: " if not heading.startswith("•") else f"{heading}: "
                    hr.font.bold = True
                    hr.font.color.rgb = RGBColor(15, 45, 110)

                    # Bullets
                    for b in bullets:
                        bp = shape.text_frame.add_paragraph()
                        bp.font.size = Pt(11)
                        bp.level = 1
                        br = bp.add_run()
                        br.text = f"  - {b}"
                        br.font.color.rgb = RGBColor(40, 40, 40)
                break

    # ----------------------------------------------------
    # SLIDE 2: Proposed Solution & Innovation
    # ----------------------------------------------------
    slide2 = prs.slides[1]
    slide2_content = [
        ("Proposed Solution (System Overview)", [
            "InfraGuard-AI is an AI-assisted infrastructure inspection system that analyzes bridge and concrete inspection imagery to segment visible deterioration, quantify defect geometry, assess condition/risk, and prioritize inspection actions.",
            "Core Capabilities: Pixel-level semantic segmentation of 4 target visual conditions (Crack, Rust, Spalling, Exposed Rebars), affected-area measurement, defect localization, deterministic condition/risk assessment, interactive dashboard, and automated PDF reporting."
        ]),
        ("How It Addresses the Problem", [
            "Assists inspectors by providing automated damage localization and objective geometric measurements (area %, bounding box, centroid) rather than subjective visual screening.",
            "Maps segmentation outputs into standards-informed prototype condition states (CS1 Good to CS4 Severe) and an explainable risk score (0 to 100) to prioritize critical repairs."
        ]),
        ("Key Technical Innovations", [
            "Dense Pixel-Level Segmentation: Employs multi-scale feature pyramids preserving micro-crack pathways and amorphous rust boundaries over coarse image classification.",
            "Deterministic Rule-Based Risk Engine: 100% explainable mathematical scoring (weights: Exposed Rebars 0.35, Spalling 0.30, Crack 0.20, Rust 0.15) with zero LLM dependency in core defect analysis.",
            "Multi-Defect Compounding Logic: Evaluates defect co-occurrence and applies a 1.20x compounding multiplier when interacting defects co-exist (e.g., Spalling exposing corroding Rebars)."
        ])
    ]
    fill_slide_content(slide2, "PROPOSED SOLUTION & INNOVATION", slide2_content)

    # ----------------------------------------------------
    # SLIDE 3: Technical Approach & Pipeline
    # ----------------------------------------------------
    slide3 = prs.slides[2]
    slide3_content = [
        ("Architecture & Pipeline Flow", [
            "Inspection Image -> Preprocessing (640x640) -> FPN (EfficientNet-B4) -> Pixel Semantic Segmentation -> Defect Geometry Extraction -> Deterministic Risk Engine -> Inspection Priority -> React Dashboard & PDF Report."
        ]),
        ("Primary Segmentation Model & Measured Results", [
            "Architecture: Feature Pyramid Network (FPN) with EfficientNet-B4 backbone (PyTorch 2.13, 640x640 input resolution).",
            "Validation Performance (975 held-out dacl10k validation images): 42.15% mIoU (Crack: 34.58% IoU, Rust: 48.86% IoU, Spalling: 46.48% IoU, Exposed Rebars: 38.69% IoU).",
            "Hardware Footprint (NVIDIA RTX 3050 6 GB): 14.2 ms model inference latency (~70.4 FPS inference throughput), 4.70 GB peak VRAM, 226.96 MB checkpoint size."
        ]),
        ("Secondary Speed/Edge Comparison & Software Stack", [
            "Secondary Edge Track: YOLO11n-Seg instance segmentation benchmarked for comparison (8.75% mAP50(M), 11.63 ms latency, ~86.0 FPS inference throughput, 5.71 MB size, 1.51 GB VRAM).",
            "Verified Stack: PyTorch, segmentation_models_pytorch, FastAPI microservice, OpenCV, NumPy, React 18 / Vite dashboard, ReportLab vector PDF builder."
        ])
    ]
    fill_slide_content(slide3, "TECHNICAL APPROACH & PIPELINE", slide3_content)

    # ----------------------------------------------------
    # SLIDE 4: Feasibility, Risks & Mitigation
    # ----------------------------------------------------
    slide4 = prs.slides[3]
    slide4_content = [
        ("Feasibility & Empirical Validation", [
            "Empirically validated on 975 held-out dacl10k validation images across 5-epoch benchmark runs on standard consumer hardware (RTX 3050 6 GB).",
            "Verified System Reliability: 6/6 automated regression tests passed covering polygon rasterization, condition mapping, risk evaluator, FastAPI endpoints, and PDF builder."
        ]),
        ("Evidence-Backed Engineering Decisions", [
            "Ignore-Index Supervision Policy: Mapping non-target structural textures to ignore_index=255 achieved a 7.40 percentage-point mIoU improvement over background collapse (40.50% vs 33.10% at 512x512) by eliminating gradient corruption.",
            "Resolution Scaling: Increasing resolution from 512x512 (40.50% mIoU) to 640x640 (42.15% mIoU) produced a +2.68 percentage-point gain on thin cracks (31.90% -> 34.58% IoU) while fitting safely within 4.70 GB VRAM."
        ]),
        ("Potential Challenges & Implemented Mitigations", [
            "Thin Micro-Cracks & Complex Textures -> Mitigated via multi-scale FPN dense feature fusion rather than bounding-box object proposals.",
            "Non-Target Surface Artifacts (weathering, efflorescence, graffiti) -> Mitigated via supervised ignore-index training policy to isolate target defect signals."
        ])
    ]
    fill_slide_content(slide4, "FEASIBILITY, RISKS & MITIGATION", slide4_content)

    # ----------------------------------------------------
    # SLIDE 5: Impact and Benefits
    # ----------------------------------------------------
    slide5 = prs.slides[4]
    slide5_content = [
        ("Value Proposition & Positioning", [
            "Positioned as an AI-assisted preliminary inspection and decision-support tool to assist civil engineers and bridge inspectors (not an autonomous replacement of professional inspection)."
        ]),
        ("Target Stakeholders", [
            "National Highways Authority of India (NHAI), Indian Railways, State Public Works Departments (PWDs), Municipal Bridge Authorities, and Infrastructure Inspection Agencies."
        ]),
        ("Key Socio-Economic & Operational Benefits", [
            "Public Safety & Early Detection: Supports earlier identification of visible load-bearing deterioration (CS4 severe spalling & exposed rebars) to prioritize high-risk structures for detailed human inspection.",
            "Operational Efficiency: Automates defect localization and quantitative affected-area measurements, accelerating preliminary visual screening workflows.",
            "Objective Decision Support: Generates a prioritized, ranked inspection action queue based on deterministic risk scoring to guide maintenance scheduling.",
            "Standardized Audit Records: Automatically produces consistent, reproducible vector PDF inspection reports with quantified defect geometries and disclaimers."
        ])
    ]
    fill_slide_content(slide5, "IMPACT, BENEFITS & VALUE PROPOSITION", slide5_content)

    # ----------------------------------------------------
    # SLIDE 6: Research and References
    # ----------------------------------------------------
    slide6 = prs.slides[5]
    slide6_content = [
        ("Primary Benchmark Dataset", [
            "dacl10k: Roesch et al., 'dacl10k: Benchmark for Semantic Segmentation of Structural Defects in Civil Infrastructure', IEEE/CVF WACV 2024 (Licensed under CC BY-NC 4.0)."
        ]),
        ("Model Architectures & Methods", [
            "Feature Pyramid Networks (FPN): Lin et al., 'Feature Pyramid Networks for Object Detection', IEEE CVPR 2017.",
            "EfficientNet Backbone: Tan & Le, 'EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks', ICML 2019."
        ]),
        ("Engineering Standards & Frameworks", [
            "Methodologically informed by AASHTO Manual for Bridge Element Inspection (Condition States CS1 to CS4) and FHWA Bridge Inspector's Reference Manual (BIRM).",
            "Engineering Disclaimer: Generates standards-informed prototype condition/risk assessments for inspection prioritization; does not constitute regulatory structural engineering certification."
        ]),
        ("Verified Software Stack", [
            "PyTorch 2.13 (CUDA 12.6), segmentation_models_pytorch, FastAPI, OpenCV, NumPy, React 18, Vite, ReportLab."
        ])
    ]
    fill_slide_content(slide6, "RESEARCH, STANDARDS & REFERENCES", slide6_content)

    prs.save(OUTPUT_PATH)
    print(f"[Success] Generated verified presentation to {OUTPUT_PATH}")

if __name__ == "__main__":
    create_presentation()
