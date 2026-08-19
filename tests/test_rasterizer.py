import numpy as np
from src.dataset.rasterizer import rasterize_shapes
from src.dataset import CLASS_TO_IDX, IGNORE_INDEX

def test_rasterize_shapes_basic():
    sample_json = {
        "imageHeight": 100,
        "imageWidth": 100,
        "shapes": [
            {
                "label": "Crack",
                "points": [[10, 10], [50, 10], [50, 50], [10, 50]]
            },
            {
                "label": "ExposedRebars",
                "points": [[30, 30], [70, 30], [70, 70], [30, 70]]
            },
            {
                "label": "Weathering", # Non-target class
                "points": [[80, 80], [90, 80], [90, 90], [80, 90]]
            }
        ]
    }

    semantic_mask, multi_mask = rasterize_shapes(sample_json, ignore_nontarget=True)

    assert semantic_mask.shape == (100, 100)
    assert multi_mask.shape == (4, 100, 100)

    # ExposedRebars (4) has higher priority over Crack (1) in overlap region [30:50, 30:50]
    assert semantic_mask[40, 40] == CLASS_TO_IDX["ExposedRebars"]
    assert semantic_mask[20, 20] == CLASS_TO_IDX["Crack"]
    assert semantic_mask[85, 85] == IGNORE_INDEX # Non-target ignore_index

    # Multi-mask retains both active in overlap region
    assert multi_mask[0, 40, 40] == 1 # Crack channel
    assert multi_mask[3, 40, 40] == 1 # ExposedRebars channel
