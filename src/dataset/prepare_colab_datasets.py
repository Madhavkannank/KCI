"""
Dataset Preparation & Google Drive / Colab Cloud Staging Pipeline for KCI (Option 1: 20 Classes).

Pure bridge/concrete domain selection by default:
  - dacl10k v2 (19 classes: 14 defects + 5 bridge components)
  - S2DS (Crack, Spalling, Rust/Corrosion, Efflorescence, Vegetation)
  - VT Corrosion (Rust condition states)
  - DeepCrack, Concrete Crack Seg, CCNY CSSC, Corrosion & Spalling

Road-asphalt / synthetic-repeat datasets (CrackSeg9k, Crack500, CConCrack) are excluded
from default `"all"` ingestion to prevent asphalt false positives, and can be opted in
explicitly via `--include-asphalt` or `--dataset <name>`.
"""

import argparse
import gc
import json
import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

import cv2
import numpy as np
from tqdm import tqdm

from src.dataset import ALL_20_CLASSES, DACL10K_19_CLASSES
from src.dataset.rasterizer import rasterize_dacl10k_multilabel
from src.dataset.unified_dataset import pack_multilabel_mask

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

CORE_BRIDGE_DATASETS = {
    "dacl10k",
    "s2ds",
    "vt_corrosion",
    "deepcrack",
    "concrete_crack_seg",
    "ccny_cssc",
    "corrosion_spalling",
}
ASPHALT_OR_SYNTHETIC_DATASETS = {"crackseg9k", "crack500", "cconcrack"}


def _rel_or_abs(path: Path, base_dir: Optional[Path]) -> str:
    if base_dir is not None:
        try:
            return str(path.resolve().relative_to(base_dir.resolve()))
        except ValueError:
            pass
    return str(path)


def _resize_pair_if_needed(
    img_path: Path,
    mask_arr: Optional[np.ndarray],
    out_img_path: Path,
    max_side: int,
) -> Tuple[Path, Optional[np.ndarray], Tuple[int, int]]:
    img = cv2.imread(str(img_path))
    if img is None:
        raise RuntimeError(f"Failed to read image: {img_path}")
    h, w = img.shape[:2]
    if max_side > 0 and max(h, w) > max_side:
        scale = max_side / float(max(h, w))
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
        out_img_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_img_path), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        if mask_arr is not None:
            if mask_arr.ndim == 3 and mask_arr.shape[0] <= 32:
                mask_arr = np.stack(
                    [cv2.resize(mask_arr[c], (new_w, new_h), interpolation=cv2.INTER_NEAREST) for c in range(mask_arr.shape[0])],
                    axis=0,
                )
            else:
                mask_arr = cv2.resize(mask_arr, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
        return out_img_path, mask_arr, (new_h, new_w)
    return img_path, mask_arr, (h, w)


def _index_masks_by_stem(masks_root: Path) -> Dict[str, Path]:
    lookup: Dict[str, Path] = {}
    if not masks_root.exists():
        return lookup
    for p in sorted(masks_root.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in IMAGE_EXTS:
            continue
        stem = p.stem
        lookup[stem] = p
        for suffix in ("_mask", "_lab", "_label", "_gt", "-mask"):
            if stem.lower().endswith(suffix):
                lookup[stem[: -len(suffix)]] = p
        for prefix in ("mask_", "lab_"):
            if stem.lower().startswith(prefix):
                lookup[stem[len(prefix) :]] = p
    return lookup


def _collect_image_mask_pairs(ds_dir: Path) -> List[Tuple[Path, Path]]:
    pairs: List[Tuple[Path, Path]] = []
    if not ds_dir.exists():
        return pairs

    img_dirs = [
        p for p in ds_dir.rglob("*")
        if p.is_dir() and p.name.lower() in {"images", "image", "img", "imgs", "train_img", "test_img", "val_img"}
    ]
    mask_dirs = [
        p for p in ds_dir.rglob("*")
        if p.is_dir() and p.name.lower() in {"masks", "mask", "labels", "label", "lab", "gt", "train_lab", "test_lab", "val_lab"}
    ]

    if img_dirs and mask_dirs:
        # Pair each image dir with a sibling/same-parent mask dir first to avoid cross-split stem collisions
        mask_dir_by_parent = {md.parent: md for md in mask_dirs}
        global_mask_lookup: Dict[str, Path] = {}
        for md in mask_dirs:
            global_mask_lookup.update(_index_masks_by_stem(md))
        for idir in img_dirs:
            local_md = mask_dir_by_parent.get(idir.parent)
            local_lookup = _index_masks_by_stem(local_md) if local_md is not None else global_mask_lookup
            for img_p in sorted(idir.rglob("*")):
                if img_p.is_file() and img_p.suffix.lower() in IMAGE_EXTS:
                    m = local_lookup.get(img_p.stem)
                    if m is not None:
                        pairs.append((img_p, m))
        if pairs:
            return pairs

    all_imgs = [p for p in sorted(ds_dir.rglob("*")) if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    mask_lookup = _index_masks_by_stem(ds_dir)
    for img_p in all_imgs:
        low = img_p.stem.lower()
        if any(low.endswith(s) for s in ("_mask", "_lab", "_label", "_gt")):
            continue
        m = mask_lookup.get(img_p.stem)
        if m is not None and m != img_p:
            pairs.append((img_p, m))
    return pairs


def _ingest_dacl10k_voxel51(
    dacl_root: Path,
    out_cache_dir: Path,
    max_side: int = 1024,
) -> List[Dict[str, Any]]:
    """Ingests Hugging Face Voxel51/dacl10k (`samples.json` + `data/`)."""
    samples_json = dacl_root / "samples.json"
    records: List[Dict[str, Any]] = []
    unlabeled_dir = out_cache_dir / "dacl10k_unlabeled"

    with open(samples_json, "r", encoding="utf-8") as f:
        payload = json.load(f)
    samples = payload.get("samples", [])
    del payload

    for idx, s in enumerate(tqdm(samples, desc="dacl10k (Voxel51 HF)")):
        rel_fp = s.get("filepath", "")
        img_p = dacl_root / rel_fp
        if not img_p.exists():
            continue

        tags = [t.lower() for t in s.get("tags", [])]
        semseg = s.get("semseg_ground_truth_filled")

        if "validation" in tags or "val" in tags:
            split = "validation"
            norm_split = "val"
        elif "train" in tags:
            split = "train"
            norm_split = "train"
        else:
            # Unlabeled testdev/testchallenge -> stage symlink/copy for Stage-2 pseudo-labeling
            unlabeled_dir.mkdir(parents=True, exist_ok=True)
            dst = unlabeled_dir / img_p.name
            if not dst.exists():
                shutil.copy2(img_p, dst)
            continue

        if not semseg or not isinstance(semseg, dict):
            continue

        meta = s.get("metadata") or {}
        w = int(meta.get("width") or 0)
        h = int(meta.get("height") or 0)
        if w <= 0 or h <= 0:
            hdr = cv2.imread(str(img_p))
            if hdr is None:
                continue
            h, w = hdr.shape[:2]

        shapes = []
        present_set = set()
        for poly in semseg.get("polylines", []):
            label = poly.get("label", "")
            if label in DACL10K_19_CLASSES:
                present_set.add(label)
            for ring in poly.get("points", []):
                if len(ring) >= 3:
                    pts = [[float(pt[0]) * w, float(pt[1]) * h] for pt in ring]
                    shapes.append({"label": label, "points": pts})

        split_mask_out = out_cache_dir / "masks" / "dacl10k" / split
        split_img_out = out_cache_dir / "images" / "dacl10k" / split
        split_mask_out.mkdir(parents=True, exist_ok=True)

        npz_p = split_mask_out / f"{img_p.stem}.npz"
        resized_img_p = split_img_out / f"{img_p.stem}.jpg"
        final_img_p = resized_img_p if resized_img_p.exists() else img_p

        if not npz_p.exists():
            labelme_like = {"imageHeight": h, "imageWidth": w, "shapes": shapes}
            multi_mask, _ = rasterize_dacl10k_multilabel(labelme_like, target_classes=ALL_20_CLASSES)
            final_img_p, multi_mask, _ = _resize_pair_if_needed(img_p, multi_mask, resized_img_p, max_side)
            packed, shape = pack_multilabel_mask(multi_mask)
            np.savez_compressed(str(npz_p), packed_mask=packed, shape=np.array(shape, dtype=np.int32))
            del multi_mask, packed

        records.append({
            "sample_id": f"dacl10k_{split}_{img_p.stem}",
            "dataset": "dacl10k",
            "split": norm_split,
            "image_path": str(final_img_p),
            "mask_path": str(npz_p),
            "mask_format": "npz",
            "mask_classes": ALL_20_CLASSES,
            "valid_classes": DACL10K_19_CLASSES,
            "present_classes": sorted(present_set),
        })
        if (idx + 1) % 500 == 0:
            gc.collect()

    del samples
    gc.collect()
    return records


def ingest_dacl10k(
    dacl_root: Path,
    out_cache_dir: Path,
    max_side: int = 1024,
    splits: Tuple[str, ...] = ("train", "validation"),
) -> List[Dict[str, Any]]:
    """Converts dacl10k (Labelme JSONs OR Voxel51/dacl10k samples.json) into bit-packed 20-channel .npz masks."""
    if (dacl_root / "samples.json").exists():
        return _ingest_dacl10k_voxel51(dacl_root, out_cache_dir, max_side=max_side)

    records: List[Dict[str, Any]] = []
    root = dacl_root / "dacl10k_v2_devphase" if (dacl_root / "dacl10k_v2_devphase").exists() else dacl_root

    for split in splits:
        img_dir = root / "images" / split
        ann_dir = root / "annotations" / split
        if not img_dir.exists() or not ann_dir.exists():
            continue

        split_mask_out = out_cache_dir / "masks" / "dacl10k" / split
        split_img_out = out_cache_dir / "images" / "dacl10k" / split
        split_mask_out.mkdir(parents=True, exist_ok=True)
        norm_split = "val" if split == "validation" else split

        img_files = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)

        def _proc_labelme(img_p: Path) -> Optional[Dict[str, Any]]:
            json_p = ann_dir / f"{img_p.stem}.json"
            if not json_p.exists():
                return None
            npz_p = split_mask_out / f"{img_p.stem}.npz"
            resized_img_p = split_img_out / f"{img_p.stem}.jpg"
            with open(json_p, "r", encoding="utf-8") as f:
                data = json.load(f)
            present = sorted({
                s.get("label", "")
                for s in data.get("shapes", [])
                if s.get("label", "") in DACL10K_19_CLASSES
            })
            final_img_p = resized_img_p if resized_img_p.exists() else img_p
            if not npz_p.exists():
                multi_mask, _ = rasterize_dacl10k_multilabel(data, target_classes=ALL_20_CLASSES)
                final_img_p, multi_mask, _ = _resize_pair_if_needed(img_p, multi_mask, resized_img_p, max_side)
                packed, shape = pack_multilabel_mask(multi_mask)
                np.savez_compressed(str(npz_p), packed_mask=packed, shape=np.array(shape, dtype=np.int32))
                del multi_mask, packed
            return {
                "sample_id": f"dacl10k_{split}_{img_p.stem}",
                "dataset": "dacl10k",
                "split": norm_split,
                "image_path": str(final_img_p),
                "mask_path": str(npz_p),
                "mask_format": "npz",
                "mask_classes": ALL_20_CLASSES,
                "valid_classes": DACL10K_19_CLASSES,
                "present_classes": present,
            }

        workers = min(4, os.cpu_count() or 2)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for idx, rec in enumerate(tqdm(pool.map(_proc_labelme, img_files), total=len(img_files), desc=f"dacl10k ({split})")):
                if rec is not None:
                    records.append(rec)
                if (idx + 1) % 500 == 0:
                    gc.collect()
    return records


def ingest_s2ds(s2ds_dir: Path, out_cache_dir: Path, max_side: int = 1024) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    pairs = _collect_image_mask_pairs(s2ds_dir)
    if not pairs:
        return records

    pixel_to_class = {"1": "Crack", "2": "Spalling", "3": "Rust", "4": "Efflorescence", "5": "Vegetation"}
    valid_classes = ["Crack", "Spalling", "Rust", "Efflorescence", "Vegetation"]

    for idx, (img_p, mask_p) in enumerate(tqdm(pairs, desc="s2ds (train)")):
        raw = cv2.imread(str(mask_p), cv2.IMREAD_UNCHANGED)
        if raw is None:
            continue

        out_img = out_cache_dir / "images" / "s2ds" / f"{idx:06d}_{img_p.stem}.jpg"
        out_msk = out_cache_dir / "masks" / "s2ds" / f"{idx:06d}_{img_p.stem}.png"
        final_img_p, resized_msk, _ = _resize_pair_if_needed(img_p, raw, out_img, max_side)
        if final_img_p == out_img:
            out_msk.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out_msk), resized_msk)
            final_msk_p = out_msk
        else:
            final_msk_p = mask_p

        check_arr = resized_msk[:, :, 0] if resized_msk.ndim == 3 else resized_msk
        unique_vals = set(int(v) for v in np.unique(check_arr))
        present = sorted({
            cls_name for pix_str, cls_name in pixel_to_class.items() if int(pix_str) in unique_vals
        })

        parts_lower = {p.lower() for p in img_p.parts}
        inferred_split = "val" if ("val" in parts_lower or "validation" in parts_lower or "val_img" in parts_lower) else ("test" if ("test" in parts_lower or "test_img" in parts_lower) else "train")
        records.append({
            "sample_id": f"s2ds_{inferred_split}_{idx:06d}_{img_p.stem}",
            "dataset": "s2ds",
            "split": inferred_split,
            "image_path": str(final_img_p),
            "mask_path": str(final_msk_p),
            "mask_format": "png",
            "pixel_to_class": pixel_to_class,
            "valid_classes": valid_classes,
            "present_classes": present,
        })
        if (idx + 1) % 250 == 0:
            gc.collect()
    return records


def ingest_vt_corrosion(vt_dir: Path, out_cache_dir: Path, max_side: int = 1024) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    pairs = _collect_image_mask_pairs(vt_dir)
    for idx, (img_p, mask_p) in enumerate(tqdm(pairs, desc="vt_corrosion (train)")):
        raw = cv2.imread(str(mask_p), cv2.IMREAD_UNCHANGED)
        if raw is None:
            continue
        gray = raw.max(axis=2) if raw.ndim == 3 else raw
        has_rust = bool(np.any(gray > 10))

        out_img = out_cache_dir / "images" / "vt_corrosion" / f"{idx:06d}_{img_p.stem}.jpg"
        out_msk = out_cache_dir / "masks" / "vt_corrosion" / f"{idx:06d}_{img_p.stem}.png"
        final_img_p, resized_msk, _ = _resize_pair_if_needed(img_p, gray, out_img, max_side)
        if final_img_p == out_img:
            out_msk.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out_msk), resized_msk)
            final_msk_p = out_msk
        else:
            final_msk_p = mask_p

        parts_lower = {p.lower() for p in img_p.parts}
        inferred_split = "val" if ("val" in parts_lower or "validation" in parts_lower or "val_img" in parts_lower) else ("test" if ("test" in parts_lower or "test_img" in parts_lower) else "train")
        records.append({
            "sample_id": f"vt_corrosion_{inferred_split}_{idx:06d}_{img_p.stem}",
            "dataset": "vt_corrosion",
            "split": inferred_split,
            "image_path": str(final_img_p),
            "mask_path": str(final_msk_p),
            "mask_format": "png",
            "nonzero_class": "Rust",
            "binary_threshold": 10,
            "valid_classes": ["Rust"],
            "present_classes": ["Rust"] if has_rust else [],
        })
        if (idx + 1) % 250 == 0:
            gc.collect()
    return records


def ingest_indexed_dataset(
    dataset_name: str,
    ds_dir: Path,
    out_cache_dir: Path,
    pixel_to_class: Dict[str, str],
    valid_classes: List[str],
    max_side: int = 1024,
    split: str = "train",
) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    pairs = _collect_image_mask_pairs(ds_dir)
    for idx, (img_p, mask_p) in enumerate(tqdm(pairs, desc=f"{dataset_name} ({split})")):
        raw = cv2.imread(str(mask_p), cv2.IMREAD_UNCHANGED)
        if raw is None:
            continue
        if raw.ndim == 3:
            raw = raw[:, :, 0]

        out_img = out_cache_dir / "images" / dataset_name / f"{idx:06d}_{img_p.stem}.jpg"
        out_msk = out_cache_dir / "masks" / dataset_name / f"{idx:06d}_{img_p.stem}.png"
        final_img_p, resized_msk, _ = _resize_pair_if_needed(img_p, raw, out_img, max_side)
        if final_img_p == out_img:
            out_msk.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out_msk), resized_msk)
            final_msk_p = out_msk
        else:
            final_msk_p = mask_p

        unique_vals = set(int(v) for v in np.unique(resized_msk))
        present = sorted({
            cls_name for pix_str, cls_name in pixel_to_class.items() if int(pix_str) in unique_vals
        })
        records.append({
            "sample_id": f"{dataset_name}_{split}_{idx:06d}_{img_p.stem}",
            "dataset": dataset_name,
            "split": split,
            "image_path": str(final_img_p),
            "mask_path": str(final_msk_p),
            "mask_format": "png",
            "pixel_to_class": pixel_to_class,
            "valid_classes": valid_classes,
            "present_classes": present,
        })
        if (idx + 1) % 500 == 0:
            gc.collect()
    return records


def ingest_binary_crack_dataset(
    dataset_name: str,
    ds_dir: Path,
    out_cache_dir: Path,
    max_side: int = 1024,
    split: str = "train",
    binary_class: str = "Crack",
) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    pairs = _collect_image_mask_pairs(ds_dir)
    for idx, (img_p, mask_p) in enumerate(tqdm(pairs, desc=f"{dataset_name} ({split})")):
        out_img = out_cache_dir / "images" / dataset_name / f"{idx:06d}_{img_p.stem}.jpg"
        out_msk = out_cache_dir / "masks" / dataset_name / f"{idx:06d}_{img_p.stem}.png"

        img_hdr = cv2.imread(str(img_p))
        if img_hdr is None:
            continue
        raw_msk = cv2.imread(str(mask_p), cv2.IMREAD_GRAYSCALE)
        if raw_msk is None:
            continue
        h, w = img_hdr.shape[:2]
        if max_side > 0 and max(h, w) > max_side:
            final_img_p, resized_msk, _ = _resize_pair_if_needed(img_p, raw_msk, out_img, max_side)
            out_msk.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out_msk), resized_msk)
            final_msk_p = out_msk
            has_defect = bool(np.any(resized_msk > 127))
        else:
            final_img_p = img_p
            final_msk_p = mask_p
            has_defect = bool(np.any(raw_msk > 127))

        records.append({
            "sample_id": f"{dataset_name}_{split}_{idx:06d}_{img_p.stem}",
            "dataset": dataset_name,
            "split": split,
            "image_path": str(final_img_p),
            "mask_path": str(final_msk_p),
            "mask_format": "png",
            "binary_class": binary_class,
            "binary_threshold": 127,
            "valid_classes": [binary_class],
            "present_classes": [binary_class] if has_defect else [],
        })
        if (idx + 1) % 500 == 0:
            gc.collect()
    return records


def build_unified_manifest(
    datasets_root: Path,
    output_manifest: Path,
    masks_cache_dir: Path,
    dataset_filter: str = "all",
    append: bool = False,
    max_side: int = 1024,
    include_asphalt: bool = False,
) -> int:
    existing_by_id: Dict[str, Dict[str, Any]] = {}
    if append and output_manifest.exists():
        with open(output_manifest, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rec = json.loads(line)
                    existing_by_id[rec["sample_id"]] = rec

    new_records: List[Dict[str, Any]] = []
    if dataset_filter.lower() == "all":
        targets = set(CORE_BRIDGE_DATASETS)
        if include_asphalt:
            targets |= ASPHALT_OR_SYNTHETIC_DATASETS
    else:
        targets = {dataset_filter.lower()}

    if "dacl10k" in targets and (datasets_root / "dacl10k").exists():
        new_records.extend(ingest_dacl10k(datasets_root / "dacl10k", masks_cache_dir, max_side=max_side))
        gc.collect()

    if "s2ds" in targets and (datasets_root / "s2ds").exists():
        new_records.extend(ingest_s2ds(datasets_root / "s2ds", masks_cache_dir, max_side=max_side))
        gc.collect()

    if "vt_corrosion" in targets and (datasets_root / "vt_corrosion").exists():
        new_records.extend(ingest_vt_corrosion(datasets_root / "vt_corrosion", masks_cache_dir, max_side=max_side))
        gc.collect()

    for ds_name in ("deepcrack", "concrete_crack_seg", "crackseg9k", "crack500"):
        if ds_name in targets and (datasets_root / ds_name).exists():
            new_records.extend(ingest_binary_crack_dataset(ds_name, datasets_root / ds_name, masks_cache_dir, max_side=max_side))
            gc.collect()

    for ds_name in ("ccny_cssc", "cconcrack"):
        if ds_name in targets and (datasets_root / ds_name).exists():
            new_records.extend(ingest_indexed_dataset(
                ds_name,
                datasets_root / ds_name,
                masks_cache_dir,
                pixel_to_class={"1": "Crack", "2": "Spalling"},
                valid_classes=["Crack", "Spalling"],
                max_side=max_side,
            ))
            gc.collect()

    if "corrosion_spalling" in targets and (datasets_root / "corrosion_spalling").exists():
        new_records.extend(ingest_indexed_dataset(
            "corrosion_spalling",
            datasets_root / "corrosion_spalling",
            masks_cache_dir,
            pixel_to_class={"1": "Rust", "2": "Spalling"},
            valid_classes=["Rust", "Spalling"],
            max_side=max_side,
        ))
        gc.collect()

    manifest_base = output_manifest.parent
    for rec in new_records:
        rec["image_path"] = _rel_or_abs(Path(rec["image_path"]), manifest_base)
        if rec.get("mask_path"):
            rec["mask_path"] = _rel_or_abs(Path(rec["mask_path"]), manifest_base)
        existing_by_id[rec["sample_id"]] = rec

    output_manifest.parent.mkdir(parents=True, exist_ok=True)
    with open(output_manifest, "w", encoding="utf-8") as f:
        for rec in existing_by_id.values():
            f.write(json.dumps(rec) + "\n")

    print(f"[Prepare] Added/updated {len(new_records)} records -> total {len(existing_by_id)} in {output_manifest}")
    return len(existing_by_id)


def stage_drive_archives_to_local(drive_archives_dir: Path, local_data_dir: Path) -> None:
    local_data_dir.mkdir(parents=True, exist_ok=True)
    if not drive_archives_dir.exists():
        raise FileNotFoundError(f"Drive directory not found: {drive_archives_dir}")

    for archive in sorted(drive_archives_dir.iterdir()):
        if archive.suffix in (".zip", ".tar", ".gz", ".tgz"):
            marker = local_data_dir / f".extracted_{archive.name}"
            if marker.exists():
                print(f"[Stage] Already extracted: {archive.name}")
                continue
            local_arc = local_data_dir / archive.name
            print(f"[Stage] Copying {archive.name} from Drive to local SSD...")
            shutil.copy2(archive, local_arc)
            print(f"[Stage] Extracting {archive.name}...")
            if archive.suffix == ".zip":
                subprocess.run(["unzip", "-q", "-o", str(local_arc), "-d", str(local_data_dir)], check=True)
            else:
                subprocess.run(["tar", "-xf", str(local_arc), "-C", str(local_data_dir)], check=True)
            local_arc.unlink(missing_ok=True)
            marker.touch()


def main():
    parser = argparse.ArgumentParser(description="Prepare unified multi-dataset manifest for KCI cloud training")
    parser.add_argument("--datasets-root", type=str, required=True, help="Root directory containing extracted datasets")
    parser.add_argument("--output-manifest", type=str, default="data/unified_manifest.jsonl")
    parser.add_argument("--masks-cache-dir", type=str, default="data/packed_masks")
    parser.add_argument("--dataset", type=str, default="all", help="Process a single dataset or 'all'")
    parser.add_argument("--append", action="store_true", help="Merge into existing manifest instead of overwriting")
    parser.add_argument("--max-side", type=int, default=1024, help="Resize images/masks larger than max_side")
    parser.add_argument("--include-asphalt", action="store_true", help="Include road-asphalt/synthetic datasets (CrackSeg9k, Crack500, CConCrack)")
    parser.add_argument("--stage-from-drive", type=str, default=None, help="Optional Drive archive folder to stage to --datasets-root")
    args = parser.parse_args()

    datasets_root = Path(args.datasets_root)
    if args.stage_from_drive:
        stage_drive_archives_to_local(Path(args.stage_from_drive), datasets_root)

    build_unified_manifest(
        datasets_root,
        Path(args.output_manifest),
        Path(args.masks_cache_dir),
        dataset_filter=args.dataset,
        append=args.append,
        max_side=args.max_side,
        include_asphalt=args.include_asphalt,
    )


if __name__ == "__main__":
    main()
