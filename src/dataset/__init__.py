"""
Dataset module for dacl10k infrastructure defect detection.
"""

TARGET_CLASSES = ["Crack", "Rust", "Spalling", "ExposedRebars"]
CLASS_TO_IDX = {
    "Background": 0,
    "Crack": 1,
    "Rust": 2,
    "Spalling": 3,
    "ExposedRebars": 4,
}
IDX_TO_CLASS = {v: k for k, v in CLASS_TO_IDX.items()}
IGNORE_INDEX = 255

# Severity hierarchy for single-channel rasterization (higher index takes precedence)
RASTER_PRIORITY = ["Rust", "Crack", "Spalling", "ExposedRebars"]
