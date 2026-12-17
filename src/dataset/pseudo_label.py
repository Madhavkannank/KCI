"""
Semi-Supervised Confidence-Gated Pseudo-Labeling for Unlabeled Bridge Imagery.

Runs a trained Stage-1 teacher checkpoint (with H-flip TTA) over unlabeled real bridge
images (e.g. dacl10k testdev + testchallenge = 2,010 images, CODEBRIM = 1,590 images)
and emits bit-packed `.npz` pseudo-masks + manifest records for Stage-2 training.

Only classes where >= `min_confident_ratio` of pixels fall outside the uncertain band
`(neg_thresh, pos_thresh)` are marked in `valid_classes`, preventing noisy pseudo-labels
from corrupting Stage-2 training.
"""

import argparse
import gc
import json
from pathlib import Path
from typing import Dict, Any, List, Optional

import cv2
import numpy as np
import torch
from tqdm import tqdm

from src.dataset import ALL_20_CLASSES
from src.dataset.unified_dataset import pack_multilabel_mask
from src.models.segmentor import DefectSegmentor

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _detect_device(requested: str = "auto") -> torch.device:
    if requested == "auto":
        try:
            import torch_xla.core.xla_model as xm
            return xm.xla_device()
        except Exception:
            pass
        if hasattr(torch, "tpu") and torch.tpu.is_available():
            return torch.device("tpu")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    if requested == "xla":
        import torch_xla.core.xla_model as xm
        return xm.xla_device()
    return torch.device(requested)


def _strip_state_dict_prefixes(state_dict: Dict[str, Any]) -> Dict[str, Any]:
    cleaned = {}
    for k, v in state_dict.items():
        nk = k
        for prefix in ("module.", "_orig_mod."):
            if nk.startswith(prefix):
                nk = nk[len(prefix):]
        cleaned[nk] = v
    return cleaned


def _rel_or_abs(path: Path, base_dir: Optional[Path]) -> str:
    if base_dir is not None:
        try:
            return str(path.resolve().relative_to(base_dir.resolve()))
        except ValueError:
            pass
    return str(path)


@torch.no_grad()
def generate_pseudo_labels(
    checkpoint_path: Path,
    unlabeled_dirs: List[Path],
    output_manifest: Path,
    masks_cache_dir: Path,
    dataset_name: str = "pseudo_bridge",
    pos_thresh: float = 0.85,
    neg_thresh: float = 0.15,
    min_confident_ratio: float = 0.95,
    max_side: int = 1024,
    append: bool = True,
    device_str: str = "auto",
) -> int:
    device = _detect_device(device_str)
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    classes = list(ckpt.get("classes", ALL_20_CLASSES))
    multi_label = bool(ckpt.get("multi_label", True))
    arch = ckpt.get("architecture", "Segformer")
    encoder = ckpt.get("encoder_name", "mit_b5")
    img_size = int(ckpt.get("img_size", 768))
    num_out = len(classes) if multi_label else (len(classes) + 1)

    model = DefectSegmentor(
        architecture=arch,
        encoder_name=encoder,
        encoder_weights=None,
        in_channels=3,
        num_classes=num_out,
    ).to(device)
    model.load_state_dict(_strip_state_dict_prefixes(ckpt["model_state_dict"]))
    model.eval()

    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    img_paths: List[Path] = []
    for d in unlabeled_dirs:
        if d.exists():
            img_paths.extend(sorted(p for p in d.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS))

    out_img_dir = masks_cache_dir / "images" / dataset_name
    out_msk_dir = masks_cache_dir / "masks" / dataset_name
    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_msk_dir.mkdir(parents=True, exist_ok=True)

    existing_by_id: Dict[str, Dict[str, Any]] = {}
    if append and output_manifest.exists():
        with open(output_manifest, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rec = json.loads(line)
                    existing_by_id[rec["sample_id"]] = rec

    added = 0
    for idx, img_p in enumerate(tqdm(img_paths, desc=f"Pseudo-labeling ({dataset_name})")):
        img_bgr = cv2.imread(str(img_p))
        if img_bgr is None:
            continue
        h, w = img_bgr.shape[:2]
        if max_side > 0 and max(h, w) > max_side:
            scale = max_side / float(max(h, w))
            new_w, new_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
            img_bgr = cv2.resize(img_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
            h, w = new_h, new_w

        final_img_p = out_img_dir / f"{idx:06d}_{img_p.stem}.jpg"
        if not final_img_p.exists():
            cv2.imwrite(str(final_img_p), img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])

        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        # Aspect-ratio-preserving LongestMaxSize + PadIfNeeded matching UnifiedDefectDataset
        scale_in = img_size / float(max(h, w))
        in_w = max(1, int(round(w * scale_in)))
        in_h = max(1, int(round(h * scale_in)))
        resized = cv2.resize(img_rgb, (in_w, in_h), interpolation=cv2.INTER_LINEAR)
        padded = np.zeros((img_size, img_size, 3), dtype=np.uint8)
        padded[:in_h, :in_w] = resized
        norm = (padded.astype(np.float32) / 255.0 - mean) / std
        tensor_in = torch.from_numpy(norm.transpose(2, 0, 1)).unsqueeze(0).to(device)

        use_amp = device.type in ("cuda", "tpu", "xla")
        amp_dtype = torch.float16 if device.type == "cuda" else torch.bfloat16
        try:
            amp_ctx_a = torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp)
        except (RuntimeError, ValueError):
            amp_ctx_a = torch.amp.autocast("cpu", enabled=False)
        with amp_ctx_a:
            logits = model(tensor_in)
        probs_a = torch.sigmoid(logits.float()) if multi_label else torch.softmax(logits.float(), dim=1)
        del logits
        try:
            amp_ctx_b = torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp)
        except (RuntimeError, ValueError):
            amp_ctx_b = torch.amp.autocast("cpu", enabled=False)
        with amp_ctx_b:
            flipped = model(torch.flip(tensor_in, dims=[3]))
        probs_b = torch.flip(
            torch.sigmoid(flipped.float()) if multi_label else torch.softmax(flipped.float(), dim=1),
            dims=[3],
        )
        del flipped
        probs_full = (0.5 * (probs_a + probs_b)).squeeze(0).cpu().numpy()[:, :in_h, :in_w]
        if not multi_label:
            probs_full = probs_full[1:]
        probs = np.stack(
            [cv2.resize(probs_full[c], (w, h), interpolation=cv2.INTER_LINEAR) for c in range(probs_full.shape[0])],
            axis=0,
        )

        valid_classes: List[str] = []
        present_classes: List[str] = []
        pseudo_mask = np.zeros((len(classes), h, w), dtype=np.uint8)

        for c_idx, cls_name in enumerate(classes):
            p_map = probs[c_idx]
            confident_ratio = float(np.mean((p_map >= pos_thresh) | (p_map <= neg_thresh)))
            if confident_ratio >= min_confident_ratio:
                valid_classes.append(cls_name)
                bin_small = (p_map >= pos_thresh).astype(np.uint8)
                if np.any(bin_small):
                    present_classes.append(cls_name)
                    pseudo_mask[c_idx] = cv2.resize(bin_small, (w, h), interpolation=cv2.INTER_NEAREST)

        if not valid_classes or not present_classes:
            continue

        npz_p = out_msk_dir / f"{idx:06d}_{img_p.stem}.npz"
        packed, shape = pack_multilabel_mask(pseudo_mask)
        np.savez_compressed(str(npz_p), packed_mask=packed, shape=np.array(shape, dtype=np.int32))

        manifest_base = output_manifest.parent
        sample_id = f"{dataset_name}_train_{idx:06d}_{img_p.stem}"
        existing_by_id[sample_id] = {
            "sample_id": sample_id,
            "dataset": dataset_name,
            "split": "train",
            "image_path": _rel_or_abs(final_img_p, manifest_base),
            "mask_path": _rel_or_abs(npz_p, manifest_base),
            "mask_format": "npz",
            "mask_classes": classes,
            "valid_classes": valid_classes,
            "present_classes": present_classes,
        }
        added += 1
        if (idx + 1) % 250 == 0:
            gc.collect()

    output_manifest.parent.mkdir(parents=True, exist_ok=True)
    with open(output_manifest, "w", encoding="utf-8") as f:
        for rec in existing_by_id.values():
            f.write(json.dumps(rec) + "\n")

    print(f"[PseudoLabel] Added {added} confident pseudo-labeled bridge images -> total {len(existing_by_id)}")
    return added


def main():
    parser = argparse.ArgumentParser(description="Generate confidence-gated pseudo-labels for unlabeled bridge images")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--unlabeled-dirs", type=str, nargs="+", required=True)
    parser.add_argument("--output-manifest", type=str, required=True)
    parser.add_argument("--masks-cache-dir", type=str, required=True)
    parser.add_argument("--dataset-name", type=str, default="pseudo_bridge")
    parser.add_argument("--pos-thresh", type=float, default=0.85)
    parser.add_argument("--neg-thresh", type=float, default=0.15)
    parser.add_argument("--min-confident-ratio", type=float, default=0.95)
    parser.add_argument("--max-side", type=int, default=1024)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    generate_pseudo_labels(
        checkpoint_path=Path(args.checkpoint),
        unlabeled_dirs=[Path(d) for d in args.unlabeled_dirs],
        output_manifest=Path(args.output_manifest),
        masks_cache_dir=Path(args.masks_cache_dir),
        dataset_name=args.dataset_name,
        pos_thresh=args.pos_thresh,
        neg_thresh=args.neg_thresh,
        min_confident_ratio=args.min_confident_ratio,
        max_side=args.max_side,
        device_str=args.device,
    )


if __name__ == "__main__":
    main()
