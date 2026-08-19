"""
Phase 10: YOLO-Seg Secondary Comparison Track Training & Benchmark Script
Trains YOLO11n-Seg on dacl10k 4-class defect dataset and benchmarks:
- Segmentation accuracy (mAP50-95-Mask, per-class metrics)
- Inference latency (ms per image)
- Model disk size & parameter count
- Peak GPU VRAM
"""

import os
import time
import json
from pathlib import Path
import torch
from ultralytics import YOLO

def benchmark_yolo():
    data_yaml = Path("data/yolo_dacl10k/dacl10k_yolo.yaml")
    if not data_yaml.exists():
        raise FileNotFoundError(f"YOLO dataset config not found at {data_yaml}. Run yolo_converter.py first.")

    os.makedirs("checkpoints", exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"=== Starting YOLO-Seg Benchmark on Device: {device} ===")

    # Reset peak memory
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(torch.device("cuda"))

    start_train_time = time.time()

    # Initialize model
    model = YOLO("yolo11n-seg.pt")
    
    # Train model
    results = model.train(
        data=str(data_yaml.resolve()),
        epochs=5,
        imgsz=640,
        batch=8,
        device=device,
        seed=42,
        project="runs/segment",
        name="yolo11n_seg_dacl10k",
        exist_ok=True,
        plots=False,
        save=True,
        verbose=True
    )

    train_duration = time.time() - start_train_time
    peak_vram_gb = (torch.cuda.max_memory_allocated(0) / (1024**3)) if torch.cuda.is_available() else 0.0

    print(f"\n[YOLO-Seg] Training completed in {train_duration:.1f}s | Peak VRAM: {peak_vram_gb:.2f} GB")

    # Run validation
    val_results = model.val(data=str(data_yaml.resolve()), imgsz=640, device=device)

    # Benchmark inference speed over 100 images
    dummy_input = torch.randn(1, 3, 640, 640).to(device)
    # Warmup
    for _ in range(20):
        _ = model(dummy_input, verbose=False)

    torch.cuda.synchronize() if torch.cuda.is_available() else None
    start_lat = time.time()
    num_runs = 100
    for _ in range(num_runs):
        _ = model(dummy_input, verbose=False)
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    avg_latency_ms = ((time.time() - start_lat) / num_runs) * 1000.0

    # Model size
    best_pt_path = Path("runs/segment/yolo11n_seg_dacl10k/weights/best.pt")
    model_size_mb = (best_pt_path.stat().st_size / (1024**2)) if best_pt_path.exists() else 0.0

    # Extract metrics
    metrics = {
        "architecture": "YOLO11n-Seg",
        "task": "instance-segmentation",
        "epochs": 5,
        "image_size": [640, 640],
        "batch_size": 8,
        "train_time_seconds": round(train_duration, 1),
        "peak_vram_gb": round(peak_vram_gb, 2),
        "avg_latency_ms": round(avg_latency_ms, 2),
        "model_size_mb": round(model_size_mb, 2),
        "box_map50_95": round(float(val_results.box.map), 4),
        "box_map50": round(float(val_results.box.map50), 4),
        "seg_map50_95": round(float(val_results.seg.map), 4),
        "seg_map50": round(float(val_results.seg.map50), 4),
        "per_class_seg_map50": {
            "Crack": round(float(val_results.seg.maps[0]) if len(val_results.seg.maps) > 0 else 0.0, 4),
            "Rust": round(float(val_results.seg.maps[1]) if len(val_results.seg.maps) > 1 else 0.0, 4),
            "Spalling": round(float(val_results.seg.maps[2]) if len(val_results.seg.maps) > 2 else 0.0, 4),
            "ExposedRebars": round(float(val_results.seg.maps[3]) if len(val_results.seg.maps) > 3 else 0.0, 4),
        }
    }

    # Save to disk
    output_metrics_path = Path("checkpoints/yolo_seg_metrics.json")
    with open(output_metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("\n=== YOLO-Seg Benchmark Results Saved to disk ===")
    print(json.dumps(metrics, indent=2))

if __name__ == "__main__":
    benchmark_yolo()
