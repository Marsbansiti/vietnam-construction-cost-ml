# Vietnam Construction Cost ML Pipeline

Trains, cross-validates, and serves ML cost predictions built on the verified 2025–2026 Vietnamese AEC datasets in the parent folder.

## Files
- `train_cost_models.py` — Runs 5-fold CV + LOO-CV across 8 regressors/baselines (`n=107` comparable `m²` rows), fits conformal 80% residual intervals, and backtests/forecasts the DLS Q1 2026 institutional index (`31` building types × `4` quarters).
- `predict_cost.py` — CLI estimator applying the trained `RidgeCV` model + optional DLS quarterly escalation (`2026_Q1`–`2026_Q4`).
- `artifacts/` — Saved `unit_rate_model.joblib`, `model_evaluation.json`, `unit_rate_training_clean.csv`, and `dls_forecast_2026.csv`.

## Quick Start
```bash
# Train / retrain
.venv/bin/python train_cost_models.py

# Predict cost for a 180 m² townhouse renovation in HCMC for 2026 Q3
.venv/bin/python predict_cost.py \
  --service "Turnkey Renovation" \
  --property "Townhouse" \
  --region "HCMC" \
  --tier 2 \
  --area 180 \
  --quarter 2026_Q3
```

## Improving Accuracy Beyond This Prototype
Current `RidgeCV` 5-fold CV: `RMSE_log = 0.4609`, `R²_log = 0.919`, `MdAPE = 24.8%` (`57%` within ±30%). To push MdAPE under **10–12%**, expand the dataset with closed BOQ contracts adding:
- exact floor area (`m²`) & floor count / basement depth
- foundation type (`móng đơn`, `móng cọc`, `móng băng`)
- street/alley width (affects crane/hauling access in HCMC & Hanoi)
- structural scope (demolition %, MEP replacement %, finish brand tier)
- itemized material specs (An Cường MDF vs. solid wood, Xingfa, tile grade)
