"""
Dataset module for KCI infrastructure defect detection.
Supports:
  - 4cls: Legacy 4-class dacl10k subset (EXP-001..EXP-004)
  - 15cls: 15 defect-only classes (14 dacl10k defects + Vegetation)
  - 20cls: Full Option 1 schema (14 dacl10k defects + 5 bridge components + Vegetation)
"""

# Legacy 4-class schema (kept for backward compatibility with EXP-001..EXP-004)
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

# 14 dacl10k structural defect classes
DACL10K_14_DEFECT_CLASSES = [
    "Crack",
    "ACrack",
    "Spalling",
    "ExposedRebars",
    "Rust",
    "Efflorescence",
    "Hollowareas",
    "Cavity",
    "Rockpocket",
    "WConccor",
    "Wetspot",
    "Weathering",
    "Restformwork",
    "Graffiti",
]

# 5 dacl10k bridge component / hardware classes
DACL10K_HARDWARE_CLASSES = [
    "Bearing",
    "EJoint",
    "Drainage",
    "JTape",
    "PEquipment",
]

DACL10K_19_CLASSES = DACL10K_14_DEFECT_CLASSES + DACL10K_HARDWARE_CLASSES

# 15 defect-only classes (14 dacl10k defects + Vegetation from S2DS)
DEFECT_15_CLASSES = DACL10K_14_DEFECT_CLASSES + ["Vegetation"]

# Full 20-class schema (14 dacl10k defects + Vegetation + 5 bridge components)
ALL_20_CLASSES = DEFECT_15_CLASSES + DACL10K_HARDWARE_CLASSES

DEFECT_15_TO_IDX = {name: idx for idx, name in enumerate(DEFECT_15_CLASSES)}
IDX_TO_DEFECT_15 = {idx: name for idx, name in enumerate(DEFECT_15_CLASSES)}

ALL_20_TO_IDX = {name: idx for idx, name in enumerate(ALL_20_CLASSES)}
IDX_TO_ALL_20 = {idx: name for idx, name in enumerate(ALL_20_CLASSES)}

# BGR colors for OpenCV overlay rendering (all 20 classes)
ALL_20_COLORS_BGR = {
    "Crack": (48, 59, 255),          # Red/Coral
    "ACrack": (85, 45, 255),         # Crimson
    "Spalling": (0, 204, 255),       # Yellow
    "ExposedRebars": (222, 82, 175), # Purple/Magenta
    "Rust": (0, 149, 255),           # Orange
    "Efflorescence": (255, 240, 200),# Ice White/Cyan
    "Hollowareas": (255, 180, 0),    # Deep Sky Blue
    "Cavity": (180, 0, 255),         # Hot Pink
    "Rockpocket": (120, 160, 255),   # Peach
    "WConccor": (200, 120, 50),      # Steel Blue
    "Wetspot": (255, 120, 0),        # Azure Blue
    "Weathering": (140, 180, 140),   # Sage
    "Restformwork": (180, 180, 180), # Silver
    "Graffiti": (255, 0, 180),       # Violet
    "Vegetation": (60, 200, 60),     # Green
    # Bridge components (subtle cool tones)
    "Bearing": (255, 220, 100),      # Light Cyan
    "EJoint": (220, 255, 120),       # Mint
    "Drainage": (255, 160, 120),     # Sky
    "JTape": (200, 220, 255),        # Cream
    "PEquipment": (160, 160, 200),   # Muted Rose
}

DEFECT_15_COLORS_BGR = {k: ALL_20_COLORS_BGR[k] for k in DEFECT_15_CLASSES}

ALL_20_COLORS_HEX = {
    name: f"#{r:02x}{g:02x}{b:02x}"
    for name, (b, g, r) in ALL_20_COLORS_BGR.items()
}
DEFECT_15_COLORS_HEX = {k: ALL_20_COLORS_HEX[k] for k in DEFECT_15_CLASSES}


def get_target_classes(mode: str = "20cls"):
    if mode in ("4cls", "legacy", "4"):
        return list(TARGET_CLASSES)
    if mode in ("15cls", "option2", "15"):
        return list(DEFECT_15_CLASSES)
    if mode in ("20cls", "option1", "20"):
        return list(ALL_20_CLASSES)
    raise ValueError(f"Unknown class schema mode: {mode}")
