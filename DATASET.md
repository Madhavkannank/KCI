# Dataset Documentation — dacl10k & Derived Target Subset

## 1. Primary Dataset Overview
* **Dataset**: `dacl10k` (v2 Dev Phase)
* **License**: Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)
* **Source Location**: `C:\Users\madha\OneDrive\Documents\dacl10k_v2_devphase.zip` (5.11 GB)
* **Format**: Labelme JSON annotations per image (polygon coordinates, class labels, image dimensions).

---

## 2. Dataset Split Statistics

| Split | Images | Annotated Images | JSON Annotations | Target Defect Images |
| :--- | :--- | :--- | :--- | :--- |
| **Train** | 6,935 | 6,935 | 6,935 | 5,339 (77.0%) |
| **Validation** | 975 | 975 | 975 | 744 (76.3%) |
| **Test (testdev)** | 1,012 | Unlabeled | 0 | - |
| **Total** | **8,922** | **7,910** | **7,910** | - |

---

## 3. Four Target Classes Audit

The initial 4 structural defect target classes derived from `dacl10k` are:

| Target Class | JSON Label | Train Polygons | Val Polygons | Train Images | Val Images | Severity Weight ($W_c$) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Crack** | `Crack` | 3,154 | 472 | 1,727 | 254 | 0.20 |
| **Rust** | `Rust` | 12,837 | 1,883 | 3,450 | 465 | 0.15 |
| **Spalling** | `Spalling` | 8,484 | 1,400 | 3,262 | 477 | 0.30 |
| **Exposed Rebars** | `ExposedRebars` | 1,753 | 247 | 773 | 104 | 0.35 |

---

## 4. Multi-Defect Co-Occurrence Matrix (Train Split)

In the train split, **2,646 images (38.2%)** contain multiple co-occurring target defects:

| Defect Pair | Image Co-occurrences (Train) | Image Co-occurrences (Val) |
| :--- | :--- | :--- |
| **Rust + Spalling** | 1,957 | 289 |
| **Crack + Spalling** | 936 | 137 |
| **ExposedRebars + Rust** | 766 | 102 |
| **Crack + Rust** | 739 | 111 |
| **ExposedRebars + Spalling** | 689 | 100 |
| **Crack + ExposedRebars** | 151 | 31 |

---

## 5. Non-Target Class Handling Policy

The remaining 15 dacl10k classes (`Cavity`, `Weathering`, `Efflorescence`, `Graffiti`, `PEquipment`, `Wetspot`, `Drainage`, `Hollowareas`, `Bearing`, `JTape`, `Restformwork`, `Rockpocket`, `EJoint`, `ACrack`, `WConccor`) are preserved in raw annotations.

* **Baseline Preprocessing Policy**: Known non-target dacl10k classes are mapped to `ignore_index = 255` during multi-class semantic segmentation training.
* **Background Policy**: Background pixels without any dacl10k annotation are mapped to class `0` (Background).
