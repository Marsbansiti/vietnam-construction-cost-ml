<p align="right">
  <strong>English</strong> | <a href="README.vi.md">Tiếng Việt</a>
</p>

# Vietnam Construction Cost Research & ML Estimator

> **Source-verified 2025–2026 Vietnamese architecture, interior design, home renovation, and construction cost datasets, paired with a Dockerized SearXNG/Trang Vàng harvester, a cross-validated scikit-learn cost estimator, and an interactive web dashboard.**

![Project Explainer GIF](assets/project_explainer.gif)

---

## Project Description

This repository brings together real, published Vietnamese construction pricing data and turns it into reproducible cost-estimation tools:

1. **Verified Market Datasets (2025–2026):** Unit rates (`VND/m²`, `USD/m²`) gathered from **22 Vietnamese design-build firms, renovation contractors, and global real estate advisories** (including **Cushman & Wakefield**, **DLS Consultant Q1 2026**, **AKITEK**, **Gia Bảo Group**, **Mai Việt**, **NEOHouse**, **SBS HOUSE**, **Hometalk**, **ATZ Luxury**, **AKISA**, **Royal Palace Design**, and more), plus **410 unique real AEC domains** and **274 named companies** from **Trang Vàng Việt Nam**.
2. **Dockerized Search Dorker & Harvester (`search_docker_harvester/`):** A ready-to-run **SearXNG + Python** stack with **45+ curated Vietnamese & English search dorks** and polite **Trang Vàng** category pagination to scale the company directory beyond 1,000–5,000+ firms.
3. **Evaluated Machine Learning Pipeline (`ml/`):** Two honest, leak-free models:
   - **Unit-Rate Predictor (`RidgeCV`, log target):** Predicts `low / expected / high` `VND/m²` and **80% conformal prediction intervals** across design fees, construction, renovation, fit-out, and itemized trades (`5-fold CV R²_log = 0.919`, `MdAPE = 24.8%`, **25.5%** lower RMSE than the category-median baseline).
   - **Institutional Cost-Index Forecaster:** Backtested on unseen **Q1 2026** across 31 building types (`MAPE = 2.67%` / **97.33% accuracy**), projecting `2026 Q2–Q4` escalation (`+7.8%` average Q1 → Q4 scenario).
4. **Interactive Web Dashboard (`dashboard/index.html`):** Zero-backend standalone HTML app running the exact trained `RidgeCV` weights in the browser, with live VND/USD estimates, uncertainty bands, CV benchmark charts, and DLS forecast curves.

---

## Visual Overview & Charts

### 1. 2026 Vietnam Market Unit Rates (Min–Max & Median)
![Vietnam 2026 Market Unit Rates](assets/chart_unit_rates_2026.png)

### 2. ML Model Cross-Validation Benchmarks
![ML Model Cross-Validation Benchmarks](assets/chart_model_cv_benchmark.png)

### 3. DLS Institutional Construction Cost Index & 2026 Forecast
![DLS Institutional Cost Index Forecast](assets/chart_dls_forecast_2026.png)

### 4. Q1 2026 Labour & Material Cost Inflation
![Q1 2026 Labour and Material Inflation](assets/chart_labour_and_materials_2026q1.png)

### 5. Discovered Vietnamese AEC Landscape (410 Unique Domains + 274 Firms)
![Discovered Vietnamese AEC Landscape](assets/chart_companies_breakdown.png)

---

## Datasets Summary

| File | Rows | Description |
|---|---:|---|
| [`vietnam_pricing_benchmarks_2026.csv`](vietnam_pricing_benchmarks_2026.csv) | **113** | Verified unit rates & packages across architecture, interior, rough/turnkey build, renovation, trades, and commercial fit-out |
| [`dls_2026q1_building_costs_m2.csv`](dls_2026q1_building_costs_m2.csv) | **31** | Institutional full-build costs (`Mil VND/m²`) across `2025 Q2 – 2026 Q1` (excl. VAT & contingencies) |
| [`dls_2026q1_labour_and_materials.csv`](dls_2026q1_labour_and_materials.csv) | **39** | 10 private construction labour trades (`VND/day` × 4 quarters) + 29 Q1 2026 material/MEP unit prices |
| [`vietnam_websites_discovered.csv`](vietnam_websites_discovered.csv) | **410** | Unique real domains (**204** with direct pricing pages) from 956 discovered URLs |
| [`vietnam_companies_directory.csv`](vietnam_companies_directory.csv) | **274** | Unique named companies extracted from Trang Vàng Việt Nam & rankings |
| [`ml/artifacts/dls_forecast_2026.csv`](ml/artifacts/dls_forecast_2026.csv) | **31** | Backtested `2026 Q2 – Q4` escalation forecasts for all 31 DLS building types |

---

## Repository Structure

```text
.
├── assets/                                 # Animated explainer GIF & 5 data-backed PNG charts
├── dashboard/index.html                    # Standalone interactive ML cost estimator web UI
├── docs/generate_assets.py                 # Reproducible matplotlib + Pillow chart/GIF generator
├── ml/
│   ├── train_cost_models.py                # 5-fold CV + LOO-CV training & DLS backtest pipeline
│   ├── predict_cost.py                     # CLI cost estimator with quarterly escalation
│   ├── requirements.txt                    # Python ML dependencies
│   ├── README.md                           # ML documentation & accuracy roadmap
│   └── artifacts/                          # Trained RidgeCV bundle, metrics JSON, clean CSV & forecasts
├── search_docker_harvester/
│   ├── docker-compose.yml                  # SearXNG + Python harvester stack
│   ├── Dockerfile                          # Harvester container image
│   ├── searxng_settings.yml                # Enables JSON output on local SearXNG
│   ├── dorks_vietnam_aec.txt               # 45+ Vietnamese & English AEC search dorks
│   ├── harvest_vietnam_aec.py              # Polite SearXNG + Trang Vàng company harvester
│   ├── requirements.txt                    # Harvester dependencies
│   └── README.md                           # Harvester setup guide
├── vietnam_pricing_benchmarks_2026.csv
├── dls_2026q1_building_costs_m2.csv
├── dls_2026q1_labour_and_materials.csv
├── vietnam_websites_discovered.csv
├── vietnam_companies_directory.csv
├── README.md                               # English documentation
└── README.vi.md                            # Vietnamese documentation (Tiếng Việt)
```

---

## Quick Start

### 1. Run the ML Cost Estimator (CLI)
```bash
cd ml
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python train_cost_models.py

.venv/bin/python predict_cost.py \
  --service "Turnkey Renovation" \
  --property "Townhouse" \
  --region "HCMC" \
  --tier 2 \
  --area 180 \
  --quarter 2026_Q3
```

### 2. Open the Interactive Web Dashboard
Open [`dashboard/index.html`](dashboard/index.html) directly in any browser — no server required.

### 3. Scale Beyond 1,000+ Companies (Docker Harvester)
```bash
cd search_docker_harvester
# Replace secret_key in searxng_settings.yml with a random string first
docker compose up --build
```

### 4. Regenerate Charts & Explainer GIF
```bash
ml/.venv/bin/pip install matplotlib pillow
ml/.venv/bin/python docs/generate_assets.py
```

---

## Model Performance & Honest Limitations

| Model (Suite A, 5-Fold CV, `n = 107`) | RMSE (log) | R² (log) | MdAPE % | Within ±30% |
|---|---:|---:|---:|---:|
| **`RidgeCV (Tuned L2)` ★** | **0.4609** | **0.919** | 24.8% | 57.0% |
| `GradientBoosting` | 0.5022 | 0.904 | **22.0%** | **60.7%** |
| `RandomForest` | 0.5172 | 0.898 | 23.5% | 58.9% |
| `Category Median Baseline` | 0.6190 | 0.854 | 29.4% | 53.3% |
| `Dummy (Global Median)` | 1.7890 | -0.224 | 87.1% | 22.4% |

- **Why not 99% point accuracy?** Published Vietnamese quotes vary **2–3×** for identical inputs (e.g., Modern Villa architecture design in HCMC ranges from `100,000` to `315,000 VND/m²`), and single-company quotes themselves carry a median `±18.5%` range width. The empirical irreducible floor on exact-feature collisions is `MdAPE ≥ 11.1%` / `MAPE ≥ 22.6%`.
- **How to get tighter estimates (~3–8% error):** Pair itemized BOQ quantities (concrete m³, rebar kg, brick m², cable m, labour days) with unit prices like [`dls_2026q1_labour_and_materials.csv`](dls_2026q1_labour_and_materials.csv), and expand with closed contract data capturing floor count, foundation type (`móng đơn/cọc/băng`), alley access width, and finish-brand specs.

---

## Key Sources

- **DLS Consultant** — *Quarterly Cost Report 2026Q1* (PDF)
- **Cushman & Wakefield** — *Vietnam Office Fit Out Cost Guide* (March 2026)
- **VnEconomy** — *Vietnam Office Construction & Renovation Benchmarks*
- **Vietnamese Firms & Directories:** AKITEK, Gia Bảo Group, Kiến trúc Mai Việt, NEOHouse JSC, SBS HOUSE, Hometalk, ATZ Luxury, Thiết Kế Nhà 365, AKISA, Royal Palace Design, Đại Phong Group, Nội Thất Điểm Nhấn, Ngôi Nhà Hoàn Hảo Cons, Xây Dựng Nhân Thủy, An Mộc, Hùng Anh Groups, TDA CARE, Xây Dựng Nguyên, Thạch Cao Hoàng Gia Phát, Huynchi, AIC JSC, RED Interior Design, Trang Vàng Việt Nam.
