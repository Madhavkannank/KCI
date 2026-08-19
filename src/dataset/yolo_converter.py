"""
YOLO-Seg Dataset Converter for dacl10k
Converts dacl10k polygon annotations into Ultralytics YOLO segmentation format:
<class_id> <x1_norm> <y1_norm> <x2_norm> <y2_norm> ... <xn_norm> <yn_norm>
"""

import os
import json
import shutil
from pathlib import Path
from tqdm import tqdm
from PIL import Image

TARGET_CLASSES = ["Crack", "Rust", "Spalling", "ExposedRebars"]
CLASS_TO_YOLO_ID = {name: idx for idx, name in enumerate(TARGET_CLASSES)}

def convert_dacl_to_yolo(
    data_dir: Path = Path("data/dacl10k_v2_devphase"),
    output_dir: Path = Path("data/yolo_dacl10k")
):
    root = data_dir / "dacl10k_v2_devphase" if (data_dir / "dacl10k_v2_devphase").exists() else data_dir
    ann_dir = root / "annotations"
    img_dir = root / "images"

    for split in ["train", "validation"]:
        split_ann_dir = ann_dir / split
        split_img_dir = img_dir / split
        
        out_img_dir = output_dir / "images" / split
        out_lbl_dir = output_dir / "labels" / split
        out_img_dir.mkdir(parents=True, exist_ok=True)
        out_lbl_dir.mkdir(parents=True, exist_ok=True)

        ann_files = list(split_ann_dir.glob("*.json"))
        print(f"[YOLO Converter] Converting {len(ann_files)} files for {split} split...")

        for ann_file in tqdm(ann_files, desc=f"Converting {split}"):
            stem = ann_file.stem
            img_file = split_img_dir / f"{stem}.jpg"
            if not img_file.exists():
                continue

            with open(ann_file, "r", encoding="utf-8") as f:
                data = json.load(f)

            img_w = data.get("imageWidth")
            img_h = data.get("imageHeight")
            if not img_w or not img_h:
                with Image.open(img_file) as im:
                    img_w, img_h = im.size

            yolo_lines = []
            for shape in data.get("shapes", []):
                label = shape.get("label", "")
                if label not in CLASS_TO_YOLO_ID:
                    continue

                cls_id = CLASS_TO_YOLO_ID[label]
                points = shape.get("points", [])
                if len(points) < 3:
                    continue

                # Normalize points to [0, 1]
                norm_coords = []
                for pt in points:
                    nx = min(max(pt[0] / img_w, 0.0), 1.0)
                    ny = min(max(pt[1] / img_h, 0.0), 1.0)
                    norm_coords.extend([f"{nx:.6f}", f"{ny:.6f}"])

                line = f"{cls_id} " + " ".join(norm_coords)
                yolo_lines.append(line)

            # Write label file (even if empty, for background samples)
            lbl_file = out_lbl_dir / f"{stem}.txt"
            with open(lbl_file, "w", encoding="utf-8") as f:
                if yolo_lines:
                    f.write("\n".join(yolo_lines) + "\n")

            # Symlink or copy image file
            dst_img = out_img_dir / f"{stem}.jpg"
            if not dst_img.exists():
                try:
                    os.link(str(img_file), str(dst_img)) # Fast hard link on Windows NTFS
                except Exception:
                    shutil.copy2(str(img_file), str(dst_img))

    # Generate data.yaml config
    yaml_content = f"""# YOLO-Seg dacl10k 4-class defect dataset
path: {output_dir.resolve().as_posix()}
train: images/train
val: images/validation

names:
  0: Crack
  1: Rust
  2: Spalling
  3: ExposedRebars
"""
    yaml_path = output_dir / "dacl10k_yolo.yaml"
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write(yaml_content)

    print(f"[YOLO Converter] Dataset converted successfully. Config saved to {yaml_path}")

if __name__ == "__main__":
    convert_dacl_to_yolo()
