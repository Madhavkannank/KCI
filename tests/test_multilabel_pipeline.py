import json
from pathlib import Path
import cv2
import numpy as np
import torch

from src.dataset import DEFECT_15_CLASSES, DACL10K_14_DEFECT_CLASSES
from src.dataset.rasterizer import rasterize_dacl10k_multilabel
from src.dataset.unified_dataset import (
    UnifiedDefectDataset,
    build_balanced_sampler,
    pack_multilabel_mask,
    unpack_multilabel_mask,
)
from src.dataset.prepare_colab_datasets import build_unified_manifest
from src.models.metrics import MultiLabelSegmentationMetrics
from src.risk_engine.evaluator import evaluate_defect_risk


def test_dacl10k_15cls_multilabel_rasterizer():
    sample_json = {
        "imageHeight": 100,
        "imageWidth": 100,
        "shapes": [
            {"label": "Crack", "points": [[10, 10], [50, 10], [50, 50], [10, 50]]},
            {"label": "ExposedRebars", "points": [[30, 30], [70, 30], [70, 70], [30, 70]]},
            {"label": "Bearing", "points": [[0, 0], [20, 0], [20, 20], [0, 20]]},  # Hardware excluded
        ],
    }
    multi_mask, valid_mask = rasterize_dacl10k_multilabel(sample_json, target_classes=DEFECT_15_CLASSES)
    assert multi_mask.shape == (15, 100, 100)
    assert valid_mask.shape == (15,)
    # First 14 dacl10k defect classes valid, Vegetation (idx 14) invalid for dacl10k
    assert np.all(valid_mask[:14] == 1.0)
    assert valid_mask[14] == 0.0
    # Overlap preserved
    crack_idx = DEFECT_15_CLASSES.index("Crack")
    rebar_idx = DEFECT_15_CLASSES.index("ExposedRebars")
    assert multi_mask[crack_idx, 40, 40] == 1
    assert multi_mask[rebar_idx, 40, 40] == 1
    # Hardware class not in defect channels
    assert multi_mask[:, 5, 5].sum() == 0


def test_pack_unpack_roundtrip():
    mask = np.zeros((15, 64, 64), dtype=np.uint8)
    mask[0, 10:20, 10:20] = 1
    mask[14, 30:40, 30:40] = 1
    packed, shape = pack_multilabel_mask(mask)
    restored = unpack_multilabel_mask(packed, shape)
    assert np.array_equal(mask, restored)


def test_partial_multilabel_loss_zero_grad_on_unannotated_channels():
    # Pure PyTorch test of PartialMultiLabelLoss logic without requiring smp download
    import torch.nn.functional as F

    b, c, h, w = 2, 15, 32, 32
    logits = torch.randn(b, c, h, w, requires_grad=True)
    targets = torch.zeros(b, c, h, w)
    targets[0, 0, 5:15, 5:15] = 1.0  # Crack annotated on sample 0
    targets[1, 4, 5:15, 5:15] = 1.0  # Rust annotated on sample 1

    # Sample 0 only annotates Crack (ch 0); Sample 1 only annotates Rust (ch 4)
    valid_mask = torch.zeros(b, c)
    valid_mask[0, 0] = 1.0
    valid_mask[1, 4] = 1.0

    # Inline equivalent check matching PartialMultiLabelLoss math
    vm_4d = valid_mask.view(b, c, 1, 1)
    bce_map = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    loss = (bce_map * vm_4d).sum() / (vm_4d.sum() * h * w + 1e-6)
    loss.backward()

    # Unannotated channels must have exact zero gradient
    assert torch.all(logits.grad[0, 1:] == 0.0)
    assert torch.all(logits.grad[1, :4] == 0.0)
    assert torch.all(logits.grad[1, 5:] == 0.0)
    assert logits.grad[0, 0].abs().sum() > 0.0
    assert logits.grad[1, 4].abs().sum() > 0.0


def test_unified_manifest_and_dataset_end_to_end(tmp_path: Path):
    ds_root = tmp_path / "datasets"
    # 1. Synthetic dacl10k
    (ds_root / "dacl10k" / "images" / "train").mkdir(parents=True)
    (ds_root / "dacl10k" / "annotations" / "train").mkdir(parents=True)
    (ds_root / "dacl10k" / "images" / "validation").mkdir(parents=True)
    (ds_root / "dacl10k" / "annotations" / "validation").mkdir(parents=True)

    img = np.full((64, 64, 3), 120, dtype=np.uint8)
    cv2.imwrite(str(ds_root / "dacl10k" / "images" / "train" / "img1.jpg"), img)
    cv2.imwrite(str(ds_root / "dacl10k" / "images" / "validation" / "val1.jpg"), img)
    ann = {
        "imageHeight": 64,
        "imageWidth": 64,
        "shapes": [{"label": "Crack", "points": [[10, 10], [30, 10], [30, 30], [10, 30]]}],
    }
    (ds_root / "dacl10k" / "annotations" / "train" / "img1.json").write_text(json.dumps(ann))
    (ds_root / "dacl10k" / "annotations" / "validation" / "val1.json").write_text(json.dumps(ann))

    # 2. Synthetic S2DS (Vegetation = 5)
    (ds_root / "s2ds" / "images").mkdir(parents=True)
    (ds_root / "s2ds" / "masks").mkdir(parents=True)
    cv2.imwrite(str(ds_root / "s2ds" / "images" / "s1.png"), img)
    s2ds_mask = np.zeros((64, 64), dtype=np.uint8)
    s2ds_mask[10:30, 10:30] = 5  # Vegetation
    cv2.imwrite(str(ds_root / "s2ds" / "masks" / "s1.png"), s2ds_mask)

    # 3. Synthetic CrackSeg9k with capitalized Images/Masks folders and 0/1 binary mask
    (ds_root / "crackseg9k" / "Images").mkdir(parents=True)
    (ds_root / "crackseg9k" / "Masks").mkdir(parents=True)
    cv2.imwrite(str(ds_root / "crackseg9k" / "Images" / "c1.jpg"), img)
    c_mask = np.zeros((64, 64), dtype=np.uint8)
    c_mask[20:40, 20:40] = 1
    cv2.imwrite(str(ds_root / "crackseg9k" / "Masks" / "c1.png"), c_mask)

    # 4. Synthetic VT Corrosion with RGB mask (>10 -> Rust) and oversized 128x128 image
    (ds_root / "vt_corrosion" / "images").mkdir(parents=True)
    (ds_root / "vt_corrosion" / "masks").mkdir(parents=True)
    big_img = np.full((128, 128, 3), 100, dtype=np.uint8)
    cv2.imwrite(str(ds_root / "vt_corrosion" / "images" / "vt1.jpg"), big_img)
    vt_mask = np.zeros((128, 128, 3), dtype=np.uint8)
    vt_mask[20:60, 20:60] = (0, 128, 255)  # RGB corrosion color
    cv2.imwrite(str(ds_root / "vt_corrosion" / "masks" / "vt1.png"), vt_mask)

    manifest_path = tmp_path / "unified_manifest.jsonl"
    # Incremental per-dataset build (matching Colab cell-by-cell flow)
    c1 = build_unified_manifest(ds_root, manifest_path, tmp_path / "packed_masks", dataset_filter="dacl10k", append=False, max_side=64)
    assert c1 == 2
    c2 = build_unified_manifest(ds_root, manifest_path, tmp_path / "packed_masks", dataset_filter="s2ds", append=True, max_side=64)
    assert c2 == 3
    c3 = build_unified_manifest(ds_root, manifest_path, tmp_path / "packed_masks", dataset_filter="crackseg9k", append=True, max_side=64)
    assert c3 == 4
    count = build_unified_manifest(ds_root, manifest_path, tmp_path / "packed_masks", dataset_filter="vt_corrosion", append=True, max_side=64)
    assert count == 5  # 1 dacl train + 1 dacl val + 1 s2ds + 1 crackseg9k + 1 vt_corrosion

    train_ds = UnifiedDefectDataset(
        manifest_path=str(manifest_path),
        split="train",
        target_classes=DEFECT_15_CLASSES,
        image_size=(64, 64),
        is_train=True,
        use_albumentations=False,
    )
    val_ds = UnifiedDefectDataset(
        manifest_path=str(manifest_path),
        split="val",
        target_classes=DEFECT_15_CLASSES,
        image_size=(64, 64),
        is_train=False,
        use_albumentations=False,
    )
    assert len(train_ds) == 4
    assert len(val_ds) == 1

    # Verify VT Corrosion sample loads Rust channel properly
    vt_idx = next(i for i, r in enumerate(train_ds.records) if r["dataset"] == "vt_corrosion")
    vt_sample = train_ds[vt_idx]
    rust_ch = DEFECT_15_CLASSES.index("Rust")
    assert vt_sample["valid_mask"][rust_ch] == 1.0
    assert vt_sample["valid_mask"].sum() == 1.0
    assert vt_sample["mask"][rust_ch].sum() > 0.0

    # Verify 0/1 binary CrackSeg9k mask loads Crack channel properly
    cs_idx = next(i for i, r in enumerate(train_ds.records) if r["dataset"] == "crackseg9k")
    cs_sample = train_ds[cs_idx]
    crack_ch = DEFECT_15_CLASSES.index("Crack")
    assert cs_sample["valid_mask"][crack_ch] == 1.0
    assert cs_sample["mask"][crack_ch].sum() > 0.0

    sampler = build_balanced_sampler(train_ds.records, DEFECT_15_CLASSES)
    assert len(sampler) == 4

    sample = val_ds[0]
    assert sample["image"].shape == (3, 64, 64)
    assert sample["mask"].shape == (15, 64, 64)
    assert sample["valid_mask"].shape == (15,)
    assert sample["valid_mask"][14] == 0.0  # Vegetation masked out on dacl10k val


def test_multilabel_metrics_and_risk_evaluator():
    metrics = MultiLabelSegmentationMetrics(class_names=DEFECT_15_CLASSES, threshold=0.5)
    probs = torch.zeros(1, 15, 32, 32)
    targets = torch.zeros(1, 15, 32, 32)
    valid_mask = torch.zeros(1, 15)

    # Only Crack (0) is valid and perfectly predicted; Vegetation (14) is invalid and wrong
    probs[0, 0, 5:15, 5:15] = 0.9
    targets[0, 0, 5:15, 5:15] = 1.0
    valid_mask[0, 0] = 1.0
    probs[0, 14, :, :] = 0.9  # Should be ignored because valid_mask[0, 14] == 0

    metrics.update(probs, targets, valid_mask=valid_mask)
    res = metrics.compute()
    assert res["Crack_IoU"] == 1.0
    assert res["mIoU"] == 1.0

    # 3D multi-label risk evaluation with overlapping Crack + ExposedRebars
    mask_3d = np.zeros((15, 200, 200), dtype=np.uint8)
    mask_3d[0, 20:80, 20:80] = 1  # Crack
    mask_3d[3, 20:80, 20:80] = 1  # ExposedRebars overlapping same region
    risk = evaluate_defect_risk(mask_3d, class_names=DEFECT_15_CLASSES)
    assert risk["total_defects_found"] == 2
    assert risk["co_occurrence_detected"] is True
    assert risk["overall_risk_score"] > 0.0
