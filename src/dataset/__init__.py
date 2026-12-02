"""
Dataset module for KCI infrastructure defect detection.
Supports both the legacy 4-class dacl10k subset and the upgraded 15-class
multi-dataset defect taxonomy (Option 2).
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

# Upgraded Option 2: 15 Defect-Only Classes (14 dacl10k defect classes + Vegetation from S2DS)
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

DEFECT_15_CLASSES = DACL10K_14_DEFECT_CLASSES + ["Vegetation"]

# Non-defect bridge hardware classes in dacl10k (excluded in Option 2 defect-only mode)
DACL10K_HARDWARE_CLASSES = [
    "Bearing",
    "EJoint",
    "Drainage",
    "JTape",
    "PEquipment",
]

DEFECT_15_TO_IDX = {name: idx for idx, name in enumerate(DEFECT_15_CLASSES)}
IDX_TO_DEFECT_15 = {idx: name for idx, name in enumerate(DEFECT_15_CLASSES)}

# BGR colors for OpenCV overlay rendering (15 defect classes)
DEFECT_15_COLORS_BGR = {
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
}

DEFECT_15_COLORS_HEX = {
    name: f"#{r:02x}{g:02x}{b:02x}"
    for name, (b, g, r) in DEFECT_15_COLORS_BGR.items()
}


def get_target_classes(mode: str = "15cls"):
    if mode in ("4cls", "legacy", "4"):
        return list(TARGET_CLASSES)
    if mode in ("15cls", "option2", "15"):
        return list(DEFECT_15_CLASSES)
    raise ValueError(f"Unknown class schema mode: {mode}")
