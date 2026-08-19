import os
import zipfile
import json
from pathlib import Path
from tqdm import tqdm
import cv2
import numpy as np

from src.dataset.rasterizer import rasterize_shapes

DATASET_ZIP_PATH = r"C:\Users\madha\OneDrive\Documents\dacl10k_v2_devphase.zip"
WORKSPACE_DATA_DIR = Path("data/dacl10k_v2_devphase")
WORKSPACE_MASKS_DIR = Path("data/masks")

def extract_dataset(zip_path: str = DATASET_ZIP_PATH, target_dir: Path = WORKSPACE_DATA_DIR):
    """
    Extracts the dacl10k dataset zip file if not already extracted.
    """
    target_dir.mkdir(parents=True, exist_ok=True)
    images_dir = target_dir / "images"
    annotations_dir = target_dir / "annotations"

    if images_dir.exists() and annotations_dir.exists():
        print(f"[Dataset] Data already extracted at {target_dir}")
        return

    print(f"[Dataset] Extracting {zip_path} to {target_dir}...")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(target_dir.parent)
    print(f"[Dataset] Extraction complete.")

def prepare_masks(
    data_dir: Path = WORKSPACE_DATA_DIR,
    output_masks_dir: Path = WORKSPACE_MASKS_DIR,
    ignore_nontarget: bool = True
):
    """
    Pre-generates single-channel semantic masks and 4-channel multi-label masks for train and validation splits.
    """
    root = data_dir / "dacl10k_v2_devphase" if (data_dir / "dacl10k_v2_devphase").exists() else data_dir
    ann_dir = root / "annotations"
    
    for split in ["train", "validation"]:
        split_ann_dir = ann_dir / split
        if not split_ann_dir.exists():
            continue

        split_mask_dir = output_masks_dir / split
        split_mask_dir.mkdir(parents=True, exist_ok=True)

        json_files = list(split_ann_dir.glob("*.json"))
        print(f"[Dataset] Generating masks for '{split}' ({len(json_files)} files)...")

        for json_file in tqdm(json_files, desc=f"Mask Gen ({split})"):
            mask_out_path = split_mask_dir / f"{json_file.stem}_mask.png"
            multi_out_path = split_mask_dir / f"{json_file.stem}_multi.npz"

            if mask_out_path.exists() and multi_out_path.exists():
                continue

            with open(json_file, 'r', encoding='utf-8') as f:
                data = json.load(f)

            semantic_mask, multi_mask = rasterize_shapes(data, ignore_nontarget=ignore_nontarget)

            # Save 1-channel uint8 mask PNG
            cv2.imwrite(str(mask_out_path), semantic_mask)
            # Save 4-channel uint8 binary mask npz
            np.savez_compressed(str(multi_out_path), mask=multi_mask)

    print("[Dataset] Mask pre-generation finished.")

if __name__ == "__main__":
    extract_dataset()
    prepare_masks()
