# Explainable Condition & Risk Assessment Methodology

## 1. Overview
The condition and risk assessment engine evaluates predicted defect masks produced by the segmentation model. It computes a quantitative **Risk Score (0 - 100)** and maps structural condition to an **AASHTO-informed Condition State (CS1 - CS4)**.

The scoring system is **100% deterministic, explainable, and fully reproducible**.

---

## 2. Mathematical Formulation

### 2.1 Defect Area Coverage ($A_r$)
Let $A_d$ be the area in pixels of defect class $d$, and $A_{img}$ be total image resolution:
$$A_r = \frac{A_d}{A_{img}}$$

### 2.2 Base Severity Weights ($W_d$)

| Defect Class | Base Severity Weight ($W_d$) | Structural Rationale |
| :--- | :--- | :--- |
| **Exposed Rebars** | `0.35` | Immediate loss of rebar section, corrosion acceleration, structural strength loss |
| **Spalling** | `0.30` | Concrete cover delamination, exposure of internal reinforcement |
| **Crack** | `0.20` | Water ingress pathway, active stress/load cracking |
| **Rust** | `0.15` | Surface corrosion indication, early degradation warning |

### 2.3 Compounding Multiplier ($C_{mult}$)
If severe defects co-occur (e.g. `Exposed Rebars` + `Rust` or `Spalling` + `Crack`):
$$C_{mult} = 1.20$$
Otherwise $C_{mult} = 1.00$.

### 2.4 Composite Risk Score ($R_{score}$)
For detected defect regions $i = 1 \dots K$ with segmentation confidence $C_i$:
$$R_{score} = \min\left(100, \sum_{i=1}^{K} \left[ C_i \times W_{d_i} \times \sqrt{A_{r_i}} \times 100 \right] \times C_{mult} \right)$$

---

## 3. AASHTO-Informed Prototype Condition States

| Condition State | Risk Score Range | Structural Rating | Description | Priority |
| :--- | :--- | :--- | :--- | :--- |
| **CS1** | $0 \le R < 20$ | **Good** | Minor surface discoloration or non-structural rust stain | Low |
| **CS2** | $20 \le R < 45$ | **Fair** | Narrow surface cracking or isolated minor spall | Medium |
| **CS3** | $45 \le R < 75$ | **Poor** | Moderate spalling, extensive cracking, or rust bleeding | High |
| **CS4** | $R \ge 75$ | **Severe** | Exposed rebar with active corrosion and deep concrete delamination | Critical |

---

## 4. Engineering Disclaimer
> **Disclaimer**: This assessment is a standards-informed prototype condition rating designed for automated inspection prioritization. It does not replace or constitute an official structural engineering certification.
