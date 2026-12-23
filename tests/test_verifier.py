from pathlib import Path
import json
import cv2
import numpy as np
import torch
import yaml

from src.dataset import ALL_20_CLASSES
from src.dataset.prepare_gyu_det import build_gyu_crop_manifest, normalize_gyu_class
from src.models.verifier import (
    GYU_VERIFIER_CLASSES,
    build_verifier_model,
    extract_context_crop,
    CropDefectVerifier,
)
from src.risk_engine.evaluator import evaluate_defect_risk
from train_verifier import compute_metrics_and_thresholds


def test_normalize_gyu_class_mapping():
    assert normalize_gyu_class("Crack") == "Crack"
    assert normalize_gyu_class("cracks") == "Crack"
    assert normalize_gyu_class("Spalling") == "Spalling"
    assert normalize_gyu_class("Water Seepage") == "Wetspot"
    assert normalize_gyu_class("Honeycomb Surface") == "Rockpocket"
    assert normalize_gyu_class("Exposed Reinforcement") == "ExposedRebars"
    assert normalize_gyu_class("Holes") == "Cavity"
    assert normalize_gyu_class("Alligator Crack") is None


def test_evaluator_ignores_dropped_specks_for_cooccurrence():
    mask = np.zeros((len(ALL_20_CLASSES), 200, 200), dtype=np.uint8)
    crack_idx = ALL_20_CLASSES.index("Crack")
    rust_idx = ALL_20_CLASSES.index("Rust")
    # One valid Crack component (area = 400 >= 50)
    mask[crack_idx, 10:30, 10:30] = 1
    # Scattered Rust specks: 20 isolated 2x2 components (total=80 >= 50, each=4 < 50)
    for k in range(20):
        r = 50 + (k // 5) * 15
        c = 50 + (k % 5) * 15
        mask[rust_idx, r:r + 2, c:c + 2] = 1

    res = evaluate_defect_risk(mask, min_area_pixels=50, class_names=ALL_20_CLASSES)
    assert res["total_defects_found"] == 1
    assert res["defects"][0]["defect_type"] == "Crack"
    assert res["co_occurrence_detected"] is False
    assert res["compounding_factor"] == 1.0


def test_evaluator_per_region_confidence_and_verifier_rejection():
    mask = np.zeros((len(ALL_20_CLASSES), 200, 200), dtype=np.uint8)
    probs = np.zeros((len(ALL_20_CLASSES), 200, 200), dtype=np.float32)
    crack_idx = ALL_20_CLASSES.index("Crack")
    rebar_idx = ALL_20_CLASSES.index("ExposedRebars")

    mask[crack_idx, 10:30, 10:30] = 1
    probs[crack_idx, 10:30, 10:30] = 0.90
    mask[crack_idx, 100:120, 100:120] = 1
    probs[crack_idx, 100:120, 100:120] = 0.55

    mask[rebar_idx, 50:70, 50:70] = 1
    probs[rebar_idx, 50:70, 50:70] = 0.88

    # Without verifier: 2 Cracks with distinct confidences + 1 ExposedRebars
    res_no_ver = evaluate_defect_risk(mask, class_names=ALL_20_CLASSES, probs=probs)
    crack_confs = sorted(d["confidence"] for d in res_no_ver["defects"] if d["defect_type"] == "Crack")
    assert crack_confs == [0.55, 0.9]
    assert res_no_ver["co_occurrence_detected"] is True

    # With verifier rejecting ExposedRebars
    def reject_rebar(cls_name, bbox):
        if cls_name == "ExposedRebars":
            return False, 0.12
        return True, 0.91

    res_ver = evaluate_defect_risk(mask, class_names=ALL_20_CLASSES, probs=probs, verifier_fn=reject_rebar)
    assert all(d["defect_type"] != "ExposedRebars" for d in res_ver["defects"])
    assert res_ver["co_occurrence_detected"] is False
    assert res_ver["overall_risk_score"] < res_no_ver["overall_risk_score"]


def test_prepare_gyu_det_multilabel_and_split_isolation(tmp_path: Path):
    ds_root = tmp_path / "gyu"
    for split in ("train", "valid"):
        (ds_root / split / "images").mkdir(parents=True)
        (ds_root / split / "labels").mkdir(parents=True)
        img = np.full((256, 256, 3), 140, dtype=np.uint8)
        cv2.imwrite(str(ds_root / split / "images" / "bridge_1.jpg"), img)

    (ds_root / "data.yaml").write_text(yaml.safe_dump({
        "names": ["Cracks", "Spalling", "Water Seepage", "Honeycomb Surface", "Exposed Reinforcement", "Holes"]
    }))
    # Train: one plain Spalling far from one Spalling+ExposedRebars overlap
    (ds_root / "train" / "labels" / "bridge_1.txt").write_text(
        "1 0.15 0.15 0.12 0.12\n"
        "1 0.75 0.75 0.20 0.20\n"
        "4 0.75 0.75 0.10 0.10\n"
    )
    # Valid: one Crack box
    (ds_root / "valid" / "labels" / "bridge_1.txt").write_text("0 0.50 0.50 0.15 0.15\n")

    out_dir = tmp_path / "crops"
    counts = build_gyu_crop_manifest(ds_root, out_dir, context_ratio=0.25, negatives_per_image=1)
    assert counts["train"] >= 3
    assert counts["val"] >= 1

    recs = [json.loads(line) for line in (out_dir / "gyu_manifest.jsonl").read_text().splitlines() if line.strip()]
    train_pos = [r for r in recs if r["split"] == "train" and not r["is_background"]]
    val_pos = [r for r in recs if r["split"] == "val" and not r["is_background"]]

    # Plain Spalling crop MUST be negative for ExposedRebars (hard negative!)
    assert any(r["labels"] == ["Spalling"] for r in train_pos)
    # Overlapping crop MUST carry both Spalling and ExposedRebars
    assert any("Spalling" in r["labels"] and "ExposedRebars" in r["labels"] for r in train_pos)
    assert all(r["labels"] == ["Crack"] for r in val_pos)


def test_verifier_checkpoint_roundtrip_and_thresholds(tmp_path: Path):
    model = build_verifier_model(backbone="resnet18", num_classes=len(GYU_VERIFIER_CLASSES), pretrained=False)
    ckpt_path = tmp_path / "verifier.pth"
    torch.save({
        "backbone": "resnet18",
        "classes": GYU_VERIFIER_CLASSES,
        "img_size": 64,
        "context_ratio": 0.35,
        "threshold": 0.5,
        "class_thresholds": {"ExposedRebars": 0.5},
        "model_state_dict": model.state_dict(),
    }, ckpt_path)

    verifier = CropDefectVerifier(ckpt_path, device=torch.device("cpu"))
    img = np.full((120, 120, 3), 128, dtype=np.uint8)
    crop = extract_context_crop(img, {"x": 20, "y": 20, "width": 30, "height": 30})
    assert crop.shape[0] >= 64 and crop.shape[1] >= 64

    # Non-GYU class passes through untouched
    keep_rust, prob_rust = verifier.verify(img, "Rust", {"x": 10, "y": 10, "width": 20, "height": 20})
    assert keep_rust is True and prob_rust is None

    keep_rebar, prob_rebar = verifier.verify(img, "ExposedRebars", {"x": 10, "y": 10, "width": 20, "height": 20})
    assert isinstance(keep_rebar, bool)
    assert 0.0 <= prob_rebar <= 1.0

    # Threshold tuning helper smoke check
    probs = np.array([[0.9, 0.1], [0.8, 0.2], [0.1, 0.9]])
    targets = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    macro_f1, thrs, pc = compute_metrics_and_thresholds(probs, targets, ["Crack", "ExposedRebars"])
    assert macro_f1 == 1.0
    assert "Crack" in thrs and pc["ExposedRebars"]["f1"] == 1.0
