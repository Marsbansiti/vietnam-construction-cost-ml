<div align="center">

# Project Explainer — Vietnam Construction Cost ML

**English** &nbsp; / &nbsp; [Tiếng Việt](PROJECT.vi.md) &nbsp; · &nbsp; [Back to README](../README.md)

</div>

## 1. End-to-End Trace: 180 m² Townhouse in Ho Chi Minh City

Using [`predict_cost.py`](../ml/predict_cost.py), the same property (`Townhouse`, `HCMC`, `tier = 2`, `180 m²`) passes through the `RidgeCV` pipeline (`α = 0.3162`, `log(VND/m²)` target) and optional DLS quarterly escalation (`2026_Q1`–`2026_Q4`):

1. **One-hot categorical features:** `category_group`, `property_class`, `region`.
2. **Standardized numeric/flag features:** `tier_score` (`1–3`), `is_design_only`, `is_turnkey`, `is_commercial`, `is_trade`.
3. **Model prediction:** `exp(log_pred) × escalation_multiplier` gives the expected `VND/m²`.
4. **Uncertainty bands:**
   - Companion `min`/`max` Ridge models estimate the **tier band**.
   - Out-of-fold 5-fold CV residuals (`q10 = -0.5596`, `q90 = +0.4559`) produce the **80% conformal interval**.

## 2. CLI Flags & Valid Values

| Flag | Default | Valid Values |
| --- | --- | --- |
| `--service` | required | 21 groups including `Architecture Design`, `Interior Design`, `Rough Construction`, `Turnkey Construction`, `Turnkey Renovation`, `Commercial Fit-Out (Office)`, `Trade:*` |
| `--property` | required | `Apartment`, `Cafe/F&B`, `General Residential`, `Hotel/Resort`, `Office`, `Permit`, `Townhouse`, `Trade Work`, `Villa` |
| `--region` | `HCMC` | `Da Nang`, `HCMC`, `HCMC/Hanoi`, `Hanoi`, `Nationwide` |
| `--tier` | `2` | `1` (Basic/Modern), `2` (Mid/Neoclassical), `3` (High/Luxury/Classical) |
| `--area` | required | Positive floor area in `m²` |
| `--quarter` | `2026_Q1` | `2026_Q1` (`×1.000`), `2026_Q2` (`×1.0259`), `2026_Q3` (`×1.0519`), `2026_Q4` (`×1.0784`) |
| `--json` | off | Prints machine-readable JSON |

## 3. Error Analysis & Why 99% Point Accuracy Is Impossible

On the **107 comparable `m²` rows** in [`vietnam_pricing_benchmarks_2026.csv`](../vietnam_pricing_benchmarks_2026.csv):
- **71 / 107 rows** are published as ranges inside one firm's own quote (median half-spread `±18.5%`, max `±51.5%`).
- Across **22 exact-feature-collision groups** (`52` rows), real quotes vary **2–3×** for identical inputs — imposing an irreducible **Bayes error floor** of `MdAPE ≥ 11.1%` / `MAPE ≥ 22.6%`.
- Adding richer specification keywords lowers unseen-firm `MdAPE` to **`22.4%`**; adding known firm identity (`company_source`) lowers it to **`17.9%`** (`R²_log = 0.933`).
- An unregularized `DecisionTreeRegressor` hits fake `R²_log = 0.9995` on training data but degrades to **`0.848`** on 5-fold CV.

To push project error into the **3–8%** range of licensed quantity surveyors, collect itemized BOQ quantities (concrete `m³`, rebar `kg`, brick `m²`, cable `m`, labour days) paired with live supplier rates from [`dls_2026q1_labour_and_materials.csv`](../dls_2026q1_labour_and_materials.csv) and closed contracts containing floor count, foundation type, alley access width, and finish brand specs.
