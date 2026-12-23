"""
Prepares a YOLO-format GYU-DET bridge defect dataset (11,123 real bridge images)
into context-padded multi-label crop samples for training `CropDefectVerifier`.

Key properties:
  - Preserves official train / val / test splits strictly (zero cross-split leakage).
  - Multi-label crop targets: a crop around a Spalling box gets ExposedRebars=1 ONLY if
    an ExposedRebars GT box overlaps the crop; otherwise ExposedRebars=0 (hard negative!).
  - Adds optional background-only negative crops from non-defect areas of bridge photos.
"""

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import yaml
from tqdm import tqdm

from src.models.verifier import GYU_VERIFIER_CLASSES

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def normalize_gyu_class(raw_name: str) -> Optional[str]:
    low = raw_name.strip().lower().replace("_", " ").replace("-", " ")
    if "alligator" in low:
        return None
    if "crack" in low:
        return "Crack"
    if "spall" in low:
        return "Spalling"
    if "seepage" in low or "wetspot" in low or "wet spot" in low or "water" in low or "leak" in low:
        return "Wetspot"
    if "honeycomb" in low or "rockpocket" in low or "rock pocket" in low:
        return "Rockpocket"
    if "rebar" in low or "reinforce" in low or "exposed" in low or "steel" in low:
        return "ExposedRebars"
    if "hole" in low or "cavity" in low or "void" in low:
        return "Cavity"
    return None


def _box_intersection_area(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    x0 = max(a[0], b[0])
    y0 = max(a[1], b[1])
    x1 = min(a[2], b[2])
    y1 = min(a[3], b[3])
    if x1 <= x0 or y1 <= y0:
        return 0.0
    return (x1 - x0) * (y1 - y0)


def _box_area(a: Tuple[float, float, float, float]) -> float:
    return max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])


def _load_yolo_boxes(label_path: Path, img_w: int, img_h: int, class_map: Dict[int, str]) -> List[Tuple[str, Tuple[int, int, int, int]]]:
    boxes: List[Tuple[str, Tuple[int, int, int, int]]] = []
    if not label_path.exists():
        return boxes
    for line in label_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        try:
            cls_id = int(float(parts[0]))
            xc, yc, bw, bh = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
        except ValueError:
            continue
        cls_name = class_map.get(cls_id)
        if cls_name is None:
            continue
        x0 = max(0, int(round((xc - 0.5 * bw) * img_w)))
        y0 = max(0, int(round((yc - 0.5 * bh) * img_h)))
        x1 = min(img_w, int(round((xc + 0.5 * bw) * img_w)))
        y1 = min(img_h, int(round((yc + 0.5 * bh) * img_h)))
        if x1 - x0 >= 4 and y1 - y0 >= 4:
            boxes.append((cls_name, (x0, y0, x1, y1)))
    return boxes


def _read_class_map(ds_root: Path, override_names: Optional[List[str]] = None) -> Dict[int, str]:
    raw_names: List[str] = []
    if override_names:
        raw_names = override_names
    else:
        data_yaml = next(iter(sorted(ds_root.rglob("data.yaml"))), None)
        if data_yaml is not None:
            cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8")) or {}
            names = cfg.get("names")
            if isinstance(names, dict):
                raw_names = [names[k] for k in sorted(names.keys(), key=lambda x: int(x))]
            elif isinstance(names, list):
                raw_names = [str(n) for n in names]
    if not raw_names:
        raise RuntimeError(f"Could not find class names in {ds_root}/data.yaml. Pass --names explicitly.")

    class_map: Dict[int, str] = {}
    for idx, rname in enumerate(raw_names):
        mapped = normalize_gyu_class(rname)
        if mapped is not None:
            class_map[idx] = mapped
    return class_map


def _find_split_dirs(ds_root: Path) -> Dict[str, Tuple[Path, Path]]:
    found: Dict[str, Tuple[Path, Path]] = {}
    candidates = {
        "train": ("train",),
        "val": ("valid", "val", "validation"),
        "test": ("test",),
    }
    for norm_split, folder_names in candidates.items():
        for fname in folder_names:
            for split_dir in sorted(ds_root.rglob(fname)):
                if not split_dir.is_dir():
                    continue
                img_dir = split_dir / "images"
                lbl_dir = split_dir / "labels"
                if img_dir.is_dir() and lbl_dir.is_dir():
                    found[norm_split] = (img_dir, lbl_dir)
                    break
            if norm_split in found:
                break
    return found


def build_gyu_crop_manifest(
    ds_root: Path,
    out_dir: Path,
    context_ratio: float = 0.35,
    min_side: int = 64,
    crop_save_size: int = 256,
    negatives_per_image: int = 1,
    seed: int = 42,
    override_names: Optional[List[str]] = None,
) -> Dict[str, int]:
    rng = random.Random(seed)
    class_map = _read_class_map(ds_root, override_names=override_names)
    split_dirs = _find_split_dirs(ds_root)
    if not split_dirs:
        raise RuntimeError(f"No YOLO split directories (train/valid/test with images/ and labels/) found in {ds_root}")

    print(f"[GYU-DET] Class mapping: {class_map}")
    print(f"[GYU-DET] Splits found: { {k: str(v[0]) for k, v in split_dirs.items()} }")

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "gyu_manifest.jsonl"
    counts: Dict[str, int] = {"train": 0, "val": 0, "test": 0}
    class_pos_counts = {c: 0 for c in GYU_VERIFIER_CLASSES}

    with open(manifest_path, "w", encoding="utf-8") as mf:
        for split, (img_dir, lbl_dir) in split_dirs.items():
            crops_dir = out_dir / "crops" / split
            crops_dir.mkdir(parents=True, exist_ok=True)
            img_paths = sorted(p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)

            crop_idx = 0
            for img_p in tqdm(img_paths, desc=f"GYU-DET crops ({split})"):
                img_bgr = cv2.imread(str(img_p))
                if img_bgr is None:
                    continue
                img_h, img_w = img_bgr.shape[:2]
                lbl_p = lbl_dir / f"{img_p.stem}.txt"
                boxes = _load_yolo_boxes(lbl_p, img_w, img_h, class_map)

                # 1. Positive / overlapping multi-label crops around every GT defect box
                for primary_cls, (x0, y0, x1, y1) in boxes:
                    bw = float(x1 - x0)
                    bh = float(y1 - y0)
                    cx = 0.5 * (x0 + x1)
                    cy = 0.5 * (y0 + y1)
                    pad_w = max(bw * (1.0 + 2.0 * context_ratio), float(min_side))
                    pad_h = max(bh * (1.0 + 2.0 * context_ratio), float(min_side))
                    cx0 = max(0, int(round(cx - 0.5 * pad_w)))
                    cy0 = max(0, int(round(cy - 0.5 * pad_h)))
                    cx1 = min(img_w, int(round(cx + 0.5 * pad_w)))
                    cy1 = min(img_h, int(round(cy + 0.5 * pad_h)))
                    if cx1 - cx0 < 8 or cy1 - cy0 < 8:
                        continue

                    crop_box = (float(cx0), float(cy0), float(cx1), float(cy1))
                    labels_set = {primary_cls}
                    for other_cls, ob in boxes:
                        inter = _box_intersection_area(crop_box, (float(ob[0]), float(ob[1]), float(ob[2]), float(ob[3])))
                        ob_area = _box_area((float(ob[0]), float(ob[1]), float(ob[2]), float(ob[3])))
                        if ob_area > 0 and (inter / ob_area) >= 0.40:
                            labels_set.add(other_cls)

                    crop = img_bgr[cy0:cy1, cx0:cx1]
                    if max(crop.shape[:2]) > crop_save_size:
                        crop = cv2.resize(crop, (crop_save_size, crop_save_size), interpolation=cv2.INTER_AREA)

                    out_p = crops_dir / f"{crop_idx:07d}_{img_p.stem}.jpg"
                    cv2.imwrite(str(out_p), crop, [cv2.IMWRITE_JPEG_QUALITY, 90])
                    crop_idx += 1

                    labels_list = sorted(labels_set)
                    for c in labels_list:
                        if c in class_pos_counts:
                            class_pos_counts[c] += 1

                    mf.write(json.dumps({
                        "crop_path": str(out_p.relative_to(out_dir)),
                        "split": split,
                        "labels": labels_list,
                        "source_image": img_p.name,
                        "is_background": False,
                    }) + "\n")
                    counts[split] += 1

                # 2. Random background-only negative crops (zero overlap with any GT box)
                if negatives_per_image > 0 and img_w >= min_side and img_h >= min_side:
                    saved_negs = 0
                    for _ in range(negatives_per_image * 6):
                        if saved_negs >= negatives_per_image:
                            break
                        side = rng.randint(min_side, max(min_side, min(img_w, img_h) // 2))
                        nx0 = rng.randint(0, img_w - side)
                        ny0 = rng.randint(0, img_h - side)
                        nbox = (float(nx0), float(ny0), float(nx0 + side), float(ny0 + side))
                        if any(_box_intersection_area(nbox, (float(b[0]), float(b[1]), float(b[2]), float(b[3]))) > 0 for _, b in boxes):
                            continue
                        crop = img_bgr[ny0:ny0 + side, nx0:nx0 + side]
                        if max(crop.shape[:2]) > crop_save_size:
                            crop = cv2.resize(crop, (crop_save_size, crop_save_size), interpolation=cv2.INTER_AREA)
                        out_p = crops_dir / f"{crop_idx:07d}_bg_{img_p.stem}.jpg"
                        cv2.imwrite(str(out_p), crop, [cv2.IMWRITE_JPEG_QUALITY, 90])
                        crop_idx += 1
                        saved_negs += 1
                        mf.write(json.dumps({
                            "crop_path": str(out_p.relative_to(out_dir)),
                            "split": split,
                            "labels": [],
                            "source_image": img_p.name,
                            "is_background": True,
                        }) + "\n")
                        counts[split] += 1

    print(f"[GYU-DET] Wrote manifest {manifest_path} | counts={counts} | positives={class_pos_counts}")
    return counts


def main():
    parser = argparse.ArgumentParser(description="Prepare GYU-DET YOLO dataset as multi-label verifier crops")
    parser.add_argument("--dataset-root", type=str, required=True)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--context-ratio", type=float, default=0.35)
    parser.add_argument("--min-side", type=int, default=64)
    parser.add_argument("--crop-save-size", type=int, default=256)
    parser.add_argument("--negatives-per-image", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--names", nargs="*", default=None)
    args = parser.parse_args()

    build_gyu_crop_manifest(
        ds_root=Path(args.dataset_root),
        out_dir=Path(args.out_dir),
        context_ratio=args.context_ratio,
        min_side=args.min_side,
        crop_save_size=args.crop_save_size,
        negatives_per_image=args.negatives_per_image,
        seed=args.seed,
        override_names=args.names,
    )


if __name__ == "__main__":
    main()
