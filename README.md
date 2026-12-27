# Vietnam Construction Cost Research & ML Estimator

Source-verified 2025–2026 Vietnamese architecture, interior design, home renovation, and construction pricing data, a Dockerized SearXNG/Trang Vàng harvester to scale beyond 1,000+ firms, an evaluated scikit-learn cost prediction pipeline, and an interactive web estimator.

## Repository Structure
- `vietnam_pricing_benchmarks_2026.csv` — 113 verified unit-rate & package benchmarks from 22 primary firms and advisories (Cushman & Wakefield, AKITEK, Gia Bảo Group, Mai Việt, NEOHouse, SBS HOUSE, Hometalk, ATZ Luxury, etc.).
- `dls_2026q1_building_costs_m2.csv` — 31 institutional building types × 4 quarters (`2025-Q2` → `2026-Q1`, `Mil VND/m²`) from DLS Consultant Q1 2026.
- `dls_2026q1_labour_and_materials.csv` — 10 private construction labour trades (`VND/day` × 4 quarters) + 29 Q1 2026 material/MEP unit prices.
- `vietnam_websites_discovered.csv` — 410 unique real domains (203 with direct pricing pages).
- `vietnam_companies_directory.csv` — 274 unique named Vietnamese companies from Trang Vàng Việt Nam & rankings.
- `search_docker_harvester/` — Docker Compose stack (SearXNG + Python harvester) + 45+ Vietnamese/English search dorks to scale to 1,000–5,000+ firms.
- `ml/` — `train_cost_models.py`, `predict_cost.py`, and saved `RidgeCV` (`CV R²_log = 0.919`, `MdAPE = 24.8%`) + DLS holdout forecaster (`MAPE = 2.67%`).
- `dashboard/index.html` — Self-contained interactive ML cost estimator running the exact trained `RidgeCV` coefficients in-browser.

## Quick Start
```bash
# Run CLI estimator
cd ml
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python train_cost_models.py
.venv/bin/python predict_cost.py --service "Turnkey Renovation" --property "Townhouse" --region "HCMC" --tier 2 --area 180 --quarter 2026_Q3
```

Open `dashboard/index.html` in any browser for the interactive estimator, CV benchmarks, and DLS 2026 forecast chart.
