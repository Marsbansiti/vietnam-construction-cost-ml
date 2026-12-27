<div align="center">

# Vietnam Construction Cost ML

**English** &nbsp; / &nbsp; [Tiếng Việt](README.vi.md)

**A source-verified cost estimation pipeline for Vietnamese architecture, interior design, renovation and construction data**

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-RidgeCV-CC7629?style=flat-square&logo=scikitlearn&logoColor=white)](ml/train_cost_models.py)
[![Docker](https://img.shields.io/badge/Docker-SearXNG_Harvester-2496ED?style=flat-square&logo=docker&logoColor=white)](search_docker_harvester/docker-compose.yml)
[![Benchmarks](https://img.shields.io/badge/Data-2026_Q1_Verified-008675?style=flat-square)](vietnam_pricing_benchmarks_2026.csv)

[Run the estimator](#run-the-estimator) &nbsp; · &nbsp; [Project explainer](docs/PROJECT.md) &nbsp; · &nbsp; [Dashboard](dashboard/index.html) &nbsp; · &nbsp; [Evaluation](#evaluation)

</div>

## Project description

Vietnam Construction Cost ML is a **Python research and machine learning project** built on published 2025–2026 pricing from Vietnamese architecture studios, interior design-build firms, renovation contractors and global quantity surveyors. It predicts unit rates (`VND/m²`), estimates total project budgets with uncertainty intervals and projects quarterly cost escalation. It is a budgeting prototype, not a binding contractor quotation.

### Data sources behind the project

Rather than using synthetic prices, the dataset combines **primary published rate cards** from **22 Vietnamese firms and real estate advisories** alongside **institutional quarterly benchmarks**. Here are the **5 major cost-estimator sources**:

| # | Source | Scope & Coverage | Link |
| --- | --- | --- | --- |
| 1 | **DLS Consultant (Q1 2026)** | Institutional build costs (31 types × 4 quarters), 10 labour trades & 29 material/MEP prices | [Quarterly Cost Report 2026Q1 (PDF)](https://dlsconsultant.com/wp-content/uploads/2026/06/DLS-Quarterly-Cost-Report-2026Q1-published.pdf) |
| 2 | **Cushman & Wakefield (Mar 2026)** | APAC commercial office fit-out benchmarks (Hanoi `USD 678/m²`, HCMC `USD 657/m²`) | [Vietnam Fit Out Cost Guide](https://cw-prod-amrgws-a-cd.cushwake.com/en/vietnam/news/2026/03/vietnam-fit-out-cost-guide) |
| 3 | **AKITEK (2026)** | 10 rows: architecture, interior, rough build, turnkey house, renovation & commercial fit-out (HCMC) | [akitek.vn pricing 2026](https://akitek.vn/bao-gia-thiet-ke-thi-cong-2026) |
| 4 | **Kiến trúc Mai Việt (2026)** | 9 rows: townhouse/villa design fees, rough build & turnkey packages | [maiviet.vn pricing 2026](https://maiviet.vn/bao-gia/thiet-ke-xay-dung-tron-goi.html) |
| 5 | **Ngôi Nhà Hoàn Hảo Cons (2026)** | 9 rows: turnkey old-house renovation & itemized demolition, masonry, tiling, MEP (HCMC) | [ngoinhahoanhao.vn pricing 2026](https://ngoinhahoanhao.vn/bao-gia-cai-tao-nha-pho-cu-tphcm) |

See all verified source URLs in [`docs/SOURCES.md`](docs/SOURCES.md). The repository also includes a Dockerized **SearXNG + Trang Vàng Việt Nam** harvester to expand discovery beyond the **410 unique domains** and **274 named companies** already collected.

## One townhouse, three scopes

Consider a **180 m² townhouse** in Ho Chi Minh City at a mid-range finish (`tier 2`). Depending on whether the owner needs drawings, a full remodel or a ground-up build, the expected rate spans a **30× range**:

| Scope (`180 m²`, Townhouse, HCMC, Tier 2) | Quarter | Expected rate | Expected total | 80% Conformal band |
| --- | --- | ---: | ---: | ---: |
| Architecture design only | `2026_Q1` | `218,000 VND/m²` | **39.3M VND** (`USD 1,518`) | `22.5M – 62.0M VND` |
| Turnkey renovation (`×1.0519` escalation) | `2026_Q3` | `3,984,000 VND/m²` | **717.1M VND** (`USD 27,686`) | `409.7M – 1,131.2M VND` |
| Turnkey new construction | `2026_Q1` | `6,584,000 VND/m²` | **1.19B VND** (`USD 45,760`) | `677.2M – 1,869.7M VND` |

![Animated five-slide overview covering collected Vietnamese pricing datasets, 2026 unit rate ranges, 5-fold CV benchmarks, DLS forecast trends and end-to-end pipeline.](assets/project_explainer.gif)

[Trace this example and error analysis](docs/PROJECT.md) · [Open the interactive HTML estimator](dashboard/index.html)

## What the estimator answers

| Question | How this project answers it |
| --- | --- |
| What is the expected unit rate in `VND/m²`? | A regularized `RidgeCV` model trained on **107 comparable `m²` rows** predicts `log(VND/m²)` from service scope, property type, region and finish tier. |
| How wide is the real market range? | Companion `min`/`max` Ridge models estimate the tier band, while out-of-fold log residuals (`q10 = -0.560`, `q90 = +0.456`) form an **80% conformal prediction interval**. |
| How might costs shift in Q2–Q4 2026? | A backtested time-series forecaster projects quarterly escalation from DLS Q1 2026 data (`×1.0259` Q2, `×1.0519` Q3, `×1.0784` Q4 median). |

The discovery pass gathered **956 unique URLs**, **410 unique domains** (**204** with direct pricing pages) and **274 named companies** from Trang Vàng Việt Nam directories.

![Breakdown of 410 discovered Vietnamese AEC domains by category and city mentions, with Ho Chi Minh City, Hanoi and Da Nang leading.](assets/chart_companies_breakdown.png)

![Log-scale min-max range and median unit rates across 13 Vietnamese construction, design, renovation and trade groups in 2026.](assets/chart_unit_rates_2026.png)

## Run the estimator

The trained [model bundle](ml/artifacts/unit_rate_model.joblib) and [evaluation metrics](ml/artifacts/model_evaluation.json) are included. You can run predictions immediately without retraining or scraping.

**Windows PowerShell** · Python 3.12

```powershell
git clone https://github.com/Marsbansiti/vietnam-construction-cost-ml.git
cd vietnam-construction-cost-ml\ml
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe predict_cost.py --service "Turnkey Renovation" --property "Townhouse" --region "HCMC" --tier 2 --area 180 --quarter 2026_Q3 --json
```

<details>
<summary><strong>macOS or Linux</strong></summary>

```bash
git clone https://github.com/Marsbansiti/vietnam-construction-cost-ml.git
cd vietnam-construction-cost-ml/ml
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python predict_cost.py --service "Turnkey Renovation" --property "Townhouse" --region "HCMC" --tier 2 --area 180 --quarter 2026_Q3 --json
```

</details>

<details>
<summary><strong>Docker Harvester (scale past 1,000+ companies)</strong></summary>

From `search_docker_harvester/`, replace `secret_key` in [`searxng_settings.yml`](search_docker_harvester/searxng_settings.yml) with a random string and launch SearXNG + the polite Trang Vàng harvester.

```bash
cd search_docker_harvester
docker compose up --build
```

Outputs deduplicated UTF-8-BOM CSVs under `search_docker_harvester/output/`.

</details>

<details>
<summary><strong>Interactive Web Dashboard (no server required)</strong></summary>

Open [`dashboard/index.html`](dashboard/index.html) directly in any browser. It runs the exact exported `RidgeCV` weights client-side with instant VND/USD toggles, uncertainty bands, CV benchmark bars and DLS 2026 forecast curves.

</details>

### Read the output

Below is the actual JSON output from `predict_cost.py --json` for a **180 m² townhouse turnkey renovation** in Ho Chi Minh City projected for `2026_Q3` (USD converted at `25,900 VND/USD`, implied by RED Interior Design's published VND/USD table):

```json
{
  "model": "RidgeCV (Tuned L2)",
  "inputs": {
    "service": "Turnkey Renovation",
    "property_class": "Townhouse",
    "region": "HCMC",
    "tier": 2,
    "area_m2": 180.0,
    "quarter": "2026_Q3",
    "escalation_multiplier": 1.0519
  },
  "unit_rate_vnd_m2": {
    "low": 3566000.0,
    "expected": 3984000.0,
    "high": 4343000.0,
    "pi80_low": 2276000.0,
    "pi80_high": 6285000.0
  },
  "total_cost_vnd": {
    "low": 641940000.0,
    "expected": 717060000.0,
    "high": 781730000.0,
    "pi80_low": 409740000.0,
    "pi80_high": 1131230000.0
  },
  "total_cost_usd": {
    "low": 24785,
    "expected": 27686,
    "high": 30183
  }
}
```

**Try changing `--quarter` to `2026_Q1`:** the escalation multiplier drops from `1.0519` to `1.0`, showing the unescalated baseline (`3.79M VND/m²`). Change `--service` to `"Turnkey Construction"` for a new build (`6.58M VND/m²`).

| Dataset / Output | Rows | Contents |
| --- | ---: | --- |
| [`vietnam_pricing_benchmarks_2026.csv`](vietnam_pricing_benchmarks_2026.csv) | 113 | Verified unit rates & packages from 22 primary firms and advisories |
| [`dls_2026q1_building_costs_m2.csv`](dls_2026q1_building_costs_m2.csv) | 31 | Institutional full-build costs (`Mil VND/m²`), `2025 Q2 – 2026 Q1` |
| [`dls_2026q1_labour_and_materials.csv`](dls_2026q1_labour_and_materials.csv) | 39 | 10 labour trades (`VND/day` × 4 quarters) + 29 Q1 2026 materials/MEP |
| [`vietnam_websites_discovered.csv`](vietnam_websites_discovered.csv) | 410 | Unique AEC domains (`204` with direct pricing page signals) |
| [`vietnam_companies_directory.csv`](vietnam_companies_directory.csv) | 274 | Named Vietnamese companies from Trang Vàng & rankings |
| [`ml/artifacts/dls_forecast_2026.csv`](ml/artifacts/dls_forecast_2026.csv) | 31 | Backtested `2026 Q2 – Q4` forecasts for all 31 DLS building types |

[CLI flags, input validation & feature engineering →](docs/PROJECT.md)

## Evaluation

Models were evaluated strictly on out-of-fold **5-fold cross-validation** (and verified with leave-one-out CV for the winner). The DLS cost-index forecaster was trained on `2025 Q2–Q4` and backtested on unseen `2026 Q1`.

| Suite A Model (`n = 107`, 5-Fold CV) | RMSE (log) | MAE (log) | R² (log) | MdAPE % | Within ±30% |
| --- | ---: | ---: | ---: | ---: | ---: |
| **`RidgeCV (Tuned L2)` ★** | **0.4609** | **0.3301** | **0.919** | 24.8% | 57.0% |
| `Ridge (L2 Linear)` | 0.4642 | 0.3317 | 0.918 | 24.1% | 57.0% |
| `GradientBoosting` | 0.5022 | 0.3568 | 0.904 | **22.0%** | **60.7%** |
| `ElasticNet` | 0.5034 | 0.3650 | 0.903 | 25.5% | 55.1% |
| `RandomForest` | 0.5172 | 0.3760 | 0.898 | 23.5% | 58.9% |
| `ExtraTrees` | 0.5304 | 0.3796 | 0.892 | 25.3% | 55.1% |
| `Category Median Baseline` | 0.6190 | 0.4024 | 0.854 | 29.4% | 53.3% |
| `Dummy (Global Median)` | 1.7890 | 1.3202 | -0.224 | 87.1% | 22.4% |

![5-fold CV comparison chart showing RidgeCV achieving the lowest RMSE log error at 0.4609, 25.5% better than the category median baseline.](assets/chart_model_cv_benchmark.png)

### Machine learning diagnostic plots (matplotlib)

![RidgeCV actual vs predicted unit rates scatter plot from 5-fold out-of-fold CV with a shaded plus or minus 30 percent band.](assets/ml_actual_vs_predicted.png)

![RidgeCV residual diagnostics showing residuals vs predicted values with 80 percent conformal bands and the residual histogram with normal fit.](assets/ml_residuals_diagnostics.png)

![Diverging horizontal bar chart of the top 14 RidgeCV log coefficients and multiplicative effects on VND per square metre.](assets/ml_feature_coefficients.png)

![RidgeCV learning curve comparing training RMSE and 5-fold CV RMSE across increasing sample sizes.](assets/ml_learning_curve.png)

| Suite B Forecaster (Holdout `2026 Q1`, 31 types) | RMSE (Mil VND/m²) | MAE | MAPE % |
| --- | ---: | ---: | ---: |
| **Last-Quarter Momentum (`Q3→Q4`) ★** | **0.755** | **0.679** | **2.67%** |
| Trailing Avg Growth (`Q2–Q4`) | 1.040 | 0.950 | 3.81% |
| Pooled Ridge Log-Growth | 1.224 | 1.126 | 4.55% |
| Naive Persistence (`Q4 = Q1`) | 1.364 | 1.251 | 5.04% |

![DLS institutional construction cost index chart with actual Q2 2025 to Q1 2026 lines and dashed Q2 to Q4 2026 forecast projections across six building types.](assets/chart_dls_forecast_2026.png)

![Dual panel chart of Vietnam Q1 2026 private construction labour wages and top material/MEP price inflation movers from DLS Consultant.](assets/chart_labour_and_materials_2026q1.png)

**The main limitation is irreducible quote dispersion.** Published quotes from different Vietnamese firms vary **2–3×** for identical inputs (e.g., Modern Villa architecture design in HCMC ranges from `100,000` to `315,000 VND/m²`), and **71 of 107 rows** are published as ranges carrying a median half-spread of `±18.5%`. Exact-feature collisions alone impose a Bayes error floor of `MdAPE ≥ 11.1%` / `MAPE ≥ 22.6%`, so **99% point accuracy is mathematically impossible** without itemized BOQ quantities and closed-contract data (floor count, foundation type, alley access width, finish-brand specs).

[Inspect the metrics](ml/artifacts/model_evaluation.json) · [Understand the errors](docs/PROJECT.md)

## Reproduce the pipeline

Use the same Python 3.12 environment from the repository root. On macOS or Linux, replace `.\.venv\Scripts\python.exe` with `.venv/bin/python`.

```powershell
cd ml
.\.venv\Scripts\python.exe -m pip install -r requirements.txt matplotlib pillow
.\.venv\Scripts\python.exe train_cost_models.py
.\.venv\Scripts\python.exe ..\docs\generate_assets.py
.\.venv\Scripts\python.exe ..\docs\generate_ml_charts.py
```

Training refreshes `ml/artifacts/unit_rate_model.joblib`, `model_evaluation.json`, `unit_rate_training_clean.csv` and `dls_forecast_2026.csv`. The asset scripts regenerate all nine PNG charts and `assets/project_explainer.gif`.

| Follow the code | Files |
| --- | --- |
| Explore verified datasets | [Pricing CSV](vietnam_pricing_benchmarks_2026.csv) · [DLS Building CSV](dls_2026q1_building_costs_m2.csv) · [DLS Labour/Materials CSV](dls_2026q1_labour_and_materials.csv) |
| Discover 1,000+ firms | [harvest_vietnam_aec.py](search_docker_harvester/harvest_vietnam_aec.py) · [dorks_vietnam_aec.txt](search_docker_harvester/dorks_vietnam_aec.txt) · [docker-compose.yml](search_docker_harvester/docker-compose.yml) |
| Train, validate and forecast | [train_cost_models.py](ml/train_cost_models.py) · [model_evaluation.json](ml/artifacts/model_evaluation.json) · [dls_forecast_2026.csv](ml/artifacts/dls_forecast_2026.csv) |
| Run CLI & web inference | [predict_cost.py](ml/predict_cost.py) · [dashboard/index.html](dashboard/index.html) |
| Regenerate charts & GIF | [generate_assets.py](docs/generate_assets.py) · [generate_ml_charts.py](docs/generate_ml_charts.py) · [assets/](assets/) |

> [!IMPORTANT]
> Use estimates for early budgeting and research only. Always verify structural scope, foundations, MEP specifications and site conditions with a licensed Vietnamese quantity surveyor or contractor before signing a contract.
