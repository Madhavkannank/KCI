import json
from pathlib import Path
from tqdm import tqdm
import cv2
import numpy as np

from src.dataset.rasterizer import rasterize_shapes

WORKSPACE_DATA_DIR = Path("data/dacl10k_v2_devphase")
WORKSPACE_MASKS_DIR = Path("data/masks_bg_collapse")

def prepare_bg_collapse_masks():
    ann_dir = WORKSPACE_DATA_DIR / "annotations"
    
    for split in ["train", "validation"]:
        split_ann_dir = ann_dir / split
        if not split_ann_dir.exists():
            continue

        split_mask_dir = WORKSPACE_MASKS_DIR / split
        split_mask_dir.mkdir(parents=True, exist_ok=True)

        json_files = list(split_ann_dir.glob("*.json"))
        print(f"[Dataset EXP-002] Generating background-collapsed masks for '{split}' ({len(json_files)} files)...")

        for json_file in tqdm(json_files, desc=f"Mask Gen BG Collapse ({split})"):
            mask_out_path = split_mask_dir / f"{json_file.stem}_mask.png"
            multi_out_path = split_mask_dir / f"{json_file.stem}_multi.npz"

            if mask_out_path.exists() and multi_out_path.exists():
                continue

            with open(json_file, 'r', encoding='utf-8') as f:
                data = json.load(f)

            # ignore_nontarget = False -> Collapses all non-target dacl10k classes into background (0)
            semantic_mask, multi_mask = rasterize_shapes(data, ignore_nontarget=False)

            cv2.imwrite(str(mask_out_path), semantic_mask)
            np.savez_compressed(str(multi_out_path), mask=multi_mask)

    print("[Dataset EXP-002] Background-collapsed mask generation finished.")

if __name__ == "__main__":
    prepare_bg_collapse_masks()
