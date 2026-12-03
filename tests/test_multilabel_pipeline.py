import json
from pathlib import Path
import cv2
import numpy as np
import torch

from src.dataset import ALL_20_CLASSES, DEFECT_15_CLASSES
from src.dataset.rasterizer import rasterize_dacl10k_multilabel
from src.dataset.unified_dataset import (
    UnifiedDefectDataset,
    build_balanced_sampler,
    pack_multilabel_mask,
    unpack_multilabel_mask,
)
from src.dataset.prepare_colab_datasets import build_unified_manifest
from src.models.metrics import MultiLabelSegmentationMetrics
from src.models.thresholds import PerClassThresholdTuner
from src.risk_engine.evaluator import evaluate_defect_risk


def test_dacl10k_20cls_multilabel_rasterizer():
    sample_json = {
        "imageHeight": 100,
        "imageWidth": 100,
        "shapes": [
            {"label": "Crack", "points": [[10, 10], [50, 10], [50, 50], [10, 50]]},
            {"label": "ExposedRebars", "points": [[30, 30], [70, 30], [70, 70], [30, 70]]},
            {"label": "Bearing", "points": [[0, 0], [20, 0], [20, 20], [0, 20]]},
        ],
    }
    multi_mask, valid_mask = rasterize_dacl10k_multilabel(sample_json, target_classes=ALL_20_CLASSES)
    assert multi_mask.shape == (20, 100, 100)
    assert valid_mask.shape == (20,)
    veg_idx = ALL_20_CLASSES.index("Vegetation")
    bearing_idx = ALL_20_CLASSES.index("Bearing")
    assert valid_mask[veg_idx] == 0.0
    assert valid_mask[bearing_idx] == 1.0
    assert multi_mask[bearing_idx, 10, 10] == 1

    crack_idx = ALL_20_CLASSES.index("Crack")
    rebar_idx = ALL_20_CLASSES.index("ExposedRebars")
    assert multi_mask[crack_idx, 40, 40] == 1
    assert multi_mask[rebar_idx, 40, 40] == 1


def test_pack_unpack_roundtrip():
    mask = np.zeros((20, 64, 64), dtype=np.uint8)
    mask[0, 10:20, 10:20] = 1
    mask[19, 30:40, 30:40] = 1
    packed, shape = pack_multilabel_mask(mask)
    restored = unpack_multilabel_mask(packed, shape)
    assert np.array_equal(mask, restored)


def test_partial_multilabel_loss_zero_grad_on_unannotated_channels():
    import torch.nn.functional as F

    b, c, h, w = 2, 20, 32, 32
    logits = torch.randn(b, c, h, w, requires_grad=True)
    targets = torch.zeros(b, c, h, w)
    targets[0, 0, 5:15, 5:15] = 1.0
    targets[1, 4, 5:15, 5:15] = 1.0

    valid_mask = torch.zeros(b, c)
    valid_mask[0, 0] = 1.0
    valid_mask[1, 4] = 1.0

    vm_4d = valid_mask.view(b, c, 1, 1)
    bce_map = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    loss = (bce_map * vm_4d).sum() / (vm_4d.sum() * h * w + 1e-6)
    loss.backward()

    assert torch.all(logits.grad[0, 1:] == 0.0)
    assert torch.all(logits.grad[1, :4] == 0.0)
    assert torch.all(logits.grad[1, 5:] == 0.0)
    assert logits.grad[0, 0].abs().sum() > 0.0
    assert logits.grad[1, 4].abs().sum() > 0.0


def test_unified_manifest_and_dataset_end_to_end(tmp_path: Path):
    ds_root = tmp_path / "datasets"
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
        "shapes": [
            {"label": "Crack", "points": [[10, 10], [30, 10], [30, 30], [10, 30]]},
            {"label": "Bearing", "points": [[5, 5], [25, 5], [25, 25], [5, 25]]},
        ],
    }
    (ds_root / "dacl10k" / "annotations" / "train" / "img1.json").write_text(json.dumps(ann))
    (ds_root / "dacl10k" / "annotations" / "validation" / "val1.json").write_text(json.dumps(ann))

    (ds_root / "s2ds" / "images").mkdir(parents=True)
    (ds_root / "s2ds" / "masks").mkdir(parents=True)
    cv2.imwrite(str(ds_root / "s2ds" / "images" / "s1.png"), img)
    s2ds_mask = np.zeros((64, 64), dtype=np.uint8)
    s2ds_mask[10:30, 10:30] = 5
    cv2.imwrite(str(ds_root / "s2ds" / "masks" / "s1.png"), s2ds_mask)

    (ds_root / "deepcrack" / "Images").mkdir(parents=True)
    (ds_root / "deepcrack" / "Masks").mkdir(parents=True)
    cv2.imwrite(str(ds_root / "deepcrack" / "Images" / "c1.jpg"), img)
    c_mask = np.zeros((64, 64), dtype=np.uint8)
    c_mask[20:40, 20:40] = 1
    cv2.imwrite(str(ds_root / "deepcrack" / "Masks" / "c1.png"), c_mask)

    (ds_root / "vt_corrosion" / "images").mkdir(parents=True)
    (ds_root / "vt_corrosion" / "masks").mkdir(parents=True)
    big_img = np.full((128, 128, 3), 100, dtype=np.uint8)
    cv2.imwrite(str(ds_root / "vt_corrosion" / "images" / "vt1.jpg"), big_img)
    vt_mask = np.zeros((128, 128, 3), dtype=np.uint8)
    vt_mask[20:60, 20:60] = (0, 128, 255)
    cv2.imwrite(str(ds_root / "vt_corrosion" / "masks" / "vt1.png"), vt_mask)

    # Asphalt dataset should be excluded by default when dataset_filter="all"
    (ds_root / "crackseg9k" / "images").mkdir(parents=True)
    (ds_root / "crackseg9k" / "masks").mkdir(parents=True)
    cv2.imwrite(str(ds_root / "crackseg9k" / "images" / "a1.jpg"), img)
    cv2.imwrite(str(ds_root / "crackseg9k" / "masks" / "a1.png"), c_mask)

    manifest_path = tmp_path / "unified_manifest.jsonl"
    count = build_unified_manifest(ds_root, manifest_path, tmp_path / "packed_masks", dataset_filter="all", max_side=64)
    assert count == 5  # dacl train + dacl val + s2ds + deepcrack + vt_corrosion (crackseg9k excluded)

    train_ds = UnifiedDefectDataset(
        manifest_path=str(manifest_path),
        split="train",
        target_classes=ALL_20_CLASSES,
        image_size=(64, 64),
        is_train=True,
        use_albumentations=False,
    )
    val_ds = UnifiedDefectDataset(
        manifest_path=str(manifest_path),
        split="val",
        target_classes=ALL_20_CLASSES,
        image_size=(64, 64),
        is_train=False,
        use_albumentations=False,
    )
    assert len(train_ds) == 4
    assert len(val_ds) == 1

    vt_idx = next(i for i, r in enumerate(train_ds.records) if r["dataset"] == "vt_corrosion")
    vt_sample = train_ds[vt_idx]
    rust_ch = ALL_20_CLASSES.index("Rust")
    assert vt_sample["valid_mask"][rust_ch] == 1.0
    assert vt_sample["valid_mask"].sum() == 1.0
    assert vt_sample["mask"][rust_ch].sum() > 0.0

    dc_idx = next(i for i, r in enumerate(train_ds.records) if r["dataset"] == "deepcrack")
    dc_sample = train_ds[dc_idx]
    crack_ch = ALL_20_CLASSES.index("Crack")
    assert dc_sample["valid_mask"][crack_ch] == 1.0
    assert dc_sample["mask"][crack_ch].sum() > 0.0

    sampler = build_balanced_sampler(train_ds.records, ALL_20_CLASSES)
    assert len(sampler) == 4


def test_component_aware_risk_and_cosmetic_cap_and_thresholds():
    # 1. Per-class threshold tuner
    tuner = PerClassThresholdTuner(class_names=ALL_20_CLASSES)
    probs = torch.zeros(1, 20, 32, 32)
    targets = torch.zeros(1, 20, 32, 32)
    vm = torch.ones(1, 20)
    probs[0, 0, 5:15, 5:15] = 0.32
    targets[0, 0, 5:15, 5:15] = 1.0
    tuner.update(probs, targets, valid_mask=vm)
    best_t = tuner.compute_best_thresholds()
    assert best_t["Crack"] <= 0.30

    # 2. Component-aware multiplier: Rust on Bearing > Rust alone, and Bearing not listed as defect
    rust_ch = ALL_20_CLASSES.index("Rust")
    bearing_ch = ALL_20_CLASSES.index("Bearing")
    mask_plain = np.zeros((20, 200, 200), dtype=np.uint8)
    mask_plain[rust_ch, 20:60, 20:60] = 1
    risk_plain = evaluate_defect_risk(mask_plain, class_names=ALL_20_CLASSES)

    mask_bearing = mask_plain.copy()
    mask_bearing[bearing_ch, 15:65, 15:65] = 1
    risk_bearing = evaluate_defect_risk(mask_bearing, class_names=ALL_20_CLASSES)
    assert risk_bearing["total_defects_found"] == 1
    assert risk_bearing["defects"][0]["affected_component"] == "Bearing"
    assert risk_bearing["overall_risk_score"] > risk_plain["overall_risk_score"]

    # 3. Cosmetic cap: 16 separate Weathering patches must NOT saturate bridge to CS4 Severe
    weather_ch = ALL_20_CLASSES.index("Weathering")
    mask_cosmetic = np.zeros((20, 400, 400), dtype=np.uint8)
    for r in range(4):
        for c in range(4):
            y0, x0 = r * 90 + 10, c * 90 + 10
            mask_cosmetic[weather_ch, y0:y0 + 40, x0:x0 + 40] = 1
    risk_cosmetic = evaluate_defect_risk(mask_cosmetic, class_names=ALL_20_CLASSES)
    assert risk_cosmetic["overall_risk_score"] <= 15.0
    assert risk_cosmetic["condition_state"] == "CS1"


def test_multilabel_metrics():
    metrics = MultiLabelSegmentationMetrics(class_names=DEFECT_15_CLASSES, threshold=0.5)
    probs = torch.zeros(1, 15, 32, 32)
    targets = torch.zeros(1, 15, 32, 32)
    valid_mask = torch.zeros(1, 15)

    probs[0, 0, 5:15, 5:15] = 0.9
    targets[0, 0, 5:15, 5:15] = 1.0
    valid_mask[0, 0] = 1.0
    probs[0, 14, :, :] = 0.9

    metrics.update(probs, targets, valid_mask=valid_mask)
    res = metrics.compute()
    assert res["Crack_IoU"] == 1.0
    assert res["mIoU"] == 1.0


def test_voxel51_dacl10k_ingestion(tmp_path: Path):
    ds_root = tmp_path / "datasets"
    dacl_dir = ds_root / "dacl10k"
    (dacl_dir / "data" / "data_0").mkdir(parents=True)
    img = np.full((100, 100, 3), 120, dtype=np.uint8)
    cv2.imwrite(str(dacl_dir / "data" / "data_0" / "tr1.jpg"), img)
    cv2.imwrite(str(dacl_dir / "data" / "data_0" / "val1.jpg"), img)
    cv2.imwrite(str(dacl_dir / "data" / "data_0" / "td1.jpg"), img)

    samples_payload = {
        "samples": [
            {
                "filepath": "data/data_0/tr1.jpg",
                "tags": ["train"],
                "metadata": {"width": 100, "height": 100},
                "semseg_ground_truth_filled": {
                    "polylines": [
                        {"label": "Crack", "points": [[[0.1, 0.1], [0.5, 0.1], [0.5, 0.5], [0.1, 0.5]]]}
                    ]
                },
            },
            {
                "filepath": "data/data_0/val1.jpg",
                "tags": ["validation"],
                "metadata": {"width": 100, "height": 100},
                "semseg_ground_truth_filled": {
                    "polylines": [
                        {"label": "Bearing", "points": [[[0.2, 0.2], [0.6, 0.2], [0.6, 0.6], [0.2, 0.6]]]}
                    ]
                },
            },
            {
                "filepath": "data/data_0/td1.jpg",
                "tags": ["testdev"],
                "metadata": {"width": 100, "height": 100},
                "semseg_ground_truth_filled": None,
            },
        ]
    }
    (dacl_dir / "samples.json").write_text(json.dumps(samples_payload))

    manifest_path = tmp_path / "manifest.jsonl"
    count = build_unified_manifest(ds_root, manifest_path, tmp_path / "packed", dataset_filter="dacl10k", max_side=1024)
    assert count == 2  # 1 train + 1 val
    assert (ds_root / "dacl10k_unlabeled" / "td1.jpg").exists()

    train_ds = UnifiedDefectDataset(str(manifest_path), split="train", target_classes=ALL_20_CLASSES, image_size=(64, 64), is_train=False, use_albumentations=False)
    assert len(train_ds) == 1
    assert train_ds[0]["mask"][ALL_20_CLASSES.index("Crack")].sum() > 0

