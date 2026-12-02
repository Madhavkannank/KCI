"""
AASHTO / FHWA informed defect severity weights and condition state mappings.
Supports both the legacy 4-class subset and the expanded 15-class defect taxonomy.
"""

# Base Severity Weights (0.0 to 1.0)
SEVERITY_WEIGHTS = {
    # Critical structural / section-loss defects
    "ExposedRebars": 0.35,  # Structural section loss, active corrosion hazard
    "Spalling": 0.30,       # Delamination / loss of concrete cover
    "Hollowareas": 0.28,    # Subsurface delamination prior to spalling
    "Cavity": 0.28,         # Deep void / structural section loss
    "WConccor": 0.26,       # Washouts / concrete corrosion
    "ACrack": 0.24,         # Alligator / map cracking (advanced fatigue/ASR)
    "Crack": 0.20,          # Water ingress, tension strain indicator
    "Rockpocket": 0.18,     # Honeycombing / consolidation void
    "Rust": 0.15,           # Surface oxidation, early corrosion marker
    "Efflorescence": 0.12,  # Salt/mineral leaching (moisture transport)
    "Wetspot": 0.12,        # Active moisture / seepage
    "Vegetation": 0.10,     # Biological root/moisture intrusion
    "Weathering": 0.08,     # Surface erosion / aging
    "Restformwork": 0.06,   # Leftover formwork / construction artifact
    "Graffiti": 0.02,       # Cosmetic surface vandalism
}

# Multi-defect compounding multiplier
COMPOUND_MUTIPLIER = 1.20

# Condition State Thresholds (Risk Score 0-100)
CONDITION_STATES = [
    {"state": "CS1", "rating": "Good", "min_score": 0.0, "max_score": 20.0, "priority": "Low"},
    {"state": "CS2", "rating": "Fair", "min_score": 20.0, "max_score": 45.0, "priority": "Medium"},
    {"state": "CS3", "rating": "Poor", "min_score": 45.0, "max_score": 75.0, "priority": "High"},
    {"state": "CS4", "rating": "Severe", "min_score": 75.0, "max_score": 100.0, "priority": "Critical"},
]


def get_condition_state(risk_score: float) -> dict:
    """
    Returns the Condition State dict (state, rating, priority) for a given risk score (0-100).
    """
    score = max(0.0, min(100.0, risk_score))
    for cs in CONDITION_STATES:
        if cs["min_score"] <= score <= cs["max_score"]:
            return cs
    return CONDITION_STATES[-1]
