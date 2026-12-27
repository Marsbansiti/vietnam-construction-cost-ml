<div align="center">

# Vietnam Construction Cost ML

[English](README.md) &nbsp; / &nbsp; **Tiếng Việt**

**Quy trình dự toán chi phí bằng Machine Learning trên dữ liệu thiết kế kiến trúc, nội thất, cải tạo và xây dựng thực tế tại Việt Nam**

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-RidgeCV-CC7629?style=flat-square&logo=scikitlearn&logoColor=white)](ml/train_cost_models.py)
[![Docker](https://img.shields.io/badge/Docker-SearXNG_Harvester-2496ED?style=flat-square&logo=docker&logoColor=white)](search_docker_harvester/docker-compose.yml)
[![Benchmarks](https://img.shields.io/badge/Data-2026_Q1_Verified-008675?style=flat-square)](vietnam_pricing_benchmarks_2026.csv)

[Chạy dự toán](#chạy-dự-toán) &nbsp; · &nbsp; [Thuyết minh dự án](docs/PROJECT.vi.md) &nbsp; · &nbsp; [Giao diện web](dashboard/index.html) &nbsp; · &nbsp; [Kết quả kiểm thử](#kết-quả-kiểm-thử)

</div>

## Giới thiệu dự án

Vietnam Construction Cost ML là **dự án nghiên cứu và học máy bằng Python** xây dựng từ bảng giá công khai giai đoạn 2025–2026 của các công ty kiến trúc, thiết kế – thi công nội thất, nhà thầu cải tạo Việt Nam và tổ chức tư vấn quốc tế. Hệ thống dự đoán đơn giá (`VNĐ/m²`), ước tính tổng ngân sách kèm khoảng bất định và dự báo trượt giá theo quý. Đây là công cụ tham khảo lập ngân sách ban đầu, không thay thế báo giá ràng buộc của nhà thầu.

### Nguồn dữ liệu nghiên cứu

Thay vì dùng dữ liệu giả lập, dự án tổng hợp **đơn giá công khai trực tiếp** từ **22 doanh nghiệp và tổ chức tư vấn tại Việt Nam** cùng **chỉ số chi phí định kỳ**. Dưới đây là **5 nguồn dự toán chi phí chính**:

| # | Nguồn | Phạm vi dữ liệu | Liên kết |
| --- | --- | --- | --- |
| 1 | **DLS Consultant (Q1 2026)** | Suất đầu tư 31 loại công trình × 4 quý, 10 nhóm nhân công & 29 vật tư/MEP | [Quarterly Cost Report 2026Q1 (PDF)](https://dlsconsultant.com/wp-content/uploads/2026/06/DLS-Quarterly-Cost-Report-2026Q1-published.pdf) |
| 2 | **Cushman & Wakefield (03/2026)** | Chi phí hoàn thiện văn phòng APAC (Hà Nội `USD 678/m²`, TP.HCM `USD 657/m²`) | [Vietnam Fit Out Cost Guide](https://cw-prod-amrgws-a-cd.cushwake.com/en/vietnam/news/2026/03/vietnam-fit-out-cost-guide) |
| 3 | **AKITEK (2026)** | 10 dòng: thiết kế kiến trúc/nội thất, phần thô, xây trọn gói, cải tạo & văn phòng (TP.HCM) | [Bảng giá akitek.vn 2026](https://akitek.vn/bao-gia-thiet-ke-thi-cong-2026) |
| 4 | **Kiến trúc Mai Việt (2026)** | 9 dòng: thiết kế nhà phố/biệt thự, xây thô & xây nhà trọn gói | [Bảng giá maiviet.vn 2026](https://maiviet.vn/bao-gia/thiet-ke-xay-dung-tron-goi.html) |
| 5 | **Ngôi Nhà Hoàn Hảo Cons (2026)** | 9 dòng: cải tạo nhà phố cũ trọn gói & đơn giá phá dỡ, xây tô, ốp lát, MEP (TP.HCM) | [Bảng giá ngoinhahoanhao.vn 2026](https://ngoinhahoanhao.vn/bao-gia-cai-tao-nha-pho-cu-tphcm) |

Xem toàn bộ URL đã xác minh tại [`docs/SOURCES.md`](docs/SOURCES.md). Kho mã còn tích hợp công cụ thu thập dữ liệu Docker (**SearXNG + Trang Vàng Việt Nam**) để mở rộng vượt mốc **410 tên miền** và **274 công ty** đã thu thập.

## Cùng một căn nhà phố, ba mức ngân sách

Xét một căn **nhà phố 180 m²** tại TP.HCM với mức hoàn thiện trung bình (`tier 2`). Tùy chủ nhà chỉ thuê thiết kế, cải tạo trọn gói hay xây mới, đơn giá kỳ vọng chênh nhau tới **30 lần**:

| Hạng mục (`180 m²`, Nhà phố, TP.HCM, Tier 2) | Quý | Đơn giá kỳ vọng | Tổng dự toán kỳ vọng | Khoảng Conformal 80% |
| --- | --- | ---: | ---: | ---: |
| Chỉ thiết kế kiến trúc | `2026_Q1` | `218.000 VNĐ/m²` | **39,3 triệu VNĐ** (`USD 1.518`) | `22,5 – 62,0 triệu VNĐ` |
| Cải tạo trọn gói (trượt giá `×1,0519`) | `2026_Q3` | `3.984.000 VNĐ/m²` | **717,1 triệu VNĐ** (`USD 27.686`) | `409,7 – 1.131,2 triệu VNĐ` |
| Xây nhà trọn gói mới | `2026_Q1` | `6.584.000 VNĐ/m²` | **1,19 tỷ VNĐ** (`USD 45.760`) | `677,2 – 1.869,7 triệu VNĐ` |

![GIF động gồm 5 slide giới thiệu dữ liệu giá xây dựng Việt Nam 2026, đơn giá theo nhóm, kết quả kiểm định chéo 5-fold, dự báo trượt giá DLS và quy trình tổng thể.](assets/project_explainer.gif)

[Phân tích chi tiết ví dụ & sai số](docs/PROJECT.vi.md) · [Mở Dashboard web tương tác](dashboard/index.html)

## Hệ thống trả lời những câu hỏi nào?

| Câu hỏi | Cách xử lý |
| --- | --- |
| Đơn giá kỳ vọng là bao nhiêu (`VNĐ/m²`)? | Mô hình `RidgeCV` huấn luyện trên **107 mẫu `m²` cùng hệ quy chiếu** dự đoán `log(VNĐ/m²)` từ loại dịch vụ, loại công trình, khu vực và phân khúc hoàn thiện. |
| Biên độ giá thị trường rộng tới mức nào? | Hai mô hình Ridge `min`/`max` ước tính dải giá theo phân khúc, kết hợp phần dư kiểm định chéo (`q10 = -0,560`, `q90 = +0,456`) tạo **khoảng dự đoán Conformal 80%**. |
| Chi phí có thể tăng ra sao trong Q2–Q4 2026? | Mô hình dự báo chuỗi thời gian (backtest Q1 2026) tính hệ số trượt giá trung vị (`×1,0259` Q2, `×1,0519` Q3, `×1,0784` Q4). |

Đợt khảo sát đã thu thập **956 URL duy nhất**, **410 tên miền thực** (**204** trang có dấu hiệu báo giá trực tiếp) và **274 tên công ty** từ Trang Vàng Việt Nam.

![Biểu đồ phân bố 410 tên miền ngành kiến trúc – nội thất – xây dựng Việt Nam theo phân loại và thành phố, dẫn đầu là TP.HCM, Hà Nội và Đà Nẵng.](assets/chart_companies_breakdown.png)

![Biểu đồ thang log thể hiện biên độ Min-Max và trung vị của 13 nhóm dịch vụ thiết kế, thi công, cải tạo và hạng mục lẻ tại Việt Nam năm 2026.](assets/chart_unit_rates_2026.png)

## Chạy dự toán

Dự án đã có sẵn [tệp mô hình huấn luyện](ml/artifacts/unit_rate_model.joblib) và [chỉ số đánh giá](ml/artifacts/model_evaluation.json). Bạn có thể chạy dự đoán ngay mà không cần huấn luyện lại hay cào dữ liệu.

**Windows PowerShell** · Python 3.12

```powershell
git clone https://github.com/Marsbansiti/vietnam-construction-cost-ml.git
cd vietnam-construction-cost-ml\ml
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe predict_cost.py --service "Turnkey Renovation" --property "Townhouse" --region "HCMC" --tier 2 --area 180 --quarter 2026_Q3 --json
```

<details>
<summary><strong>macOS hoặc Linux</strong></summary>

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
<summary><strong>Docker Harvester (mở rộng trên 1.000+ công ty)</strong></summary>

Trong `search_docker_harvester/`, hãy đổi `secret_key` trong [`searxng_settings.yml`](search_docker_harvester/searxng_settings.yml) thành chuỗi ngẫu nhiên rồi khởi chạy SearXNG cùng script thu thập Trang Vàng.

```bash
cd search_docker_harvester
docker compose up --build
```

Kết quả CSV UTF-8-BOM không trùng lặp được lưu tại `search_docker_harvester/output/`.

</details>

<details>
<summary><strong>Dashboard Web tương tác (không cần server)</strong></summary>

Mở trực tiếp [`dashboard/index.html`](dashboard/index.html) bằng trình duyệt bất kỳ. Trang chạy đúng trọng số `RidgeCV` ngay trên client với quy đổi VNĐ/USD, dải bất định, biểu đồ CV và đường dự báo DLS 2026.

</details>

### Đọc kết quả trả về

Dưới đây là đầu ra JSON thực tế từ `predict_cost.py --json` cho bài toán **cải tạo nhà phố 180 m² trọn gói** tại TP.HCM ở `2026_Q3` (quy đổi USD theo tỷ giá `25.900 VNĐ/USD` suy từ bảng giá của RED Interior Design):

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

**Thử đổi `--quarter` sang `2026_Q1`:** hệ số trượt giá giảm về `1.0`, trả về mức gốc chưa cộng trượt giá (`3,79 triệu VNĐ/m²`). Đổi `--service` sang `"Turnkey Construction"` để xem dự toán xây mới (`6,58 triệu VNĐ/m²`).

| Tệp dữ liệu | Số dòng | Nội dung |
| --- | ---: | --- |
| [`vietnam_pricing_benchmarks_2026.csv`](vietnam_pricing_benchmarks_2026.csv) | 113 | Đơn giá & gói dịch vụ từ 22 công ty và tổ chức tư vấn |
| [`dls_2026q1_building_costs_m2.csv`](dls_2026q1_building_costs_m2.csv) | 31 | Suất đầu tư xây dựng (`Triệu VNĐ/m²`), `Q2 2025 – Q1 2026` |
| [`dls_2026q1_labour_and_materials.csv`](dls_2026q1_labour_and_materials.csv) | 39 | 10 nhóm nhân công (`VNĐ/ngày` × 4 quý) + 29 vật tư/MEP Q1 2026 |
| [`vietnam_websites_discovered.csv`](vietnam_websites_discovered.csv) | 410 | Tên miền ngành xây dựng duy nhất (`204` trang có báo giá) |
| [`vietnam_companies_directory.csv`](vietnam_companies_directory.csv) | 274 | Danh bạ công ty Việt Nam từ Trang Vàng & bảng xếp hạng |
| [`ml/artifacts/dls_forecast_2026.csv`](ml/artifacts/dls_forecast_2026.csv) | 31 | Dự báo trượt giá `Q2 – Q4 2026` cho 31 loại công trình DLS |

[Tham số CLI, kiểm tra dữ liệu & kỹ thuật đặc trưng →](docs/PROJECT.vi.md)

## Kết quả kiểm thử

Mô hình được đánh giá hoàn toàn bằng **kiểm định chéo 5-Fold CV** trên dữ liệu chưa thấy (đối chứng thêm bằng Leave-One-Out CV cho mô hình chiến thắng). Mô hình chuỗi thời gian DLS huấn luyện trên `Q2–Q4 2025` và kiểm thử trên quý chưa thấy `Q1 2026`.

| Mô hình Suite A (`n = 107`, 5-Fold CV) | RMSE (log) | MAE (log) | R² (log) | MdAPE % | Trong ±30% |
| --- | ---: | ---: | ---: | ---: | ---: |
| **`RidgeCV (Tuned L2)` ★** | **0,4609** | **0,3301** | **0,919** | 24,8% | 57,0% |
| `Ridge (L2 Linear)` | 0,4642 | 0,3317 | 0,918 | 24,1% | 57,0% |
| `GradientBoosting` | 0,5022 | 0,3568 | 0,904 | **22,0%** | **60,7%** |
| `ElasticNet` | 0,5034 | 0,3650 | 0,903 | 25,5% | 55,1% |
| `RandomForest` | 0,5172 | 0,3760 | 0,898 | 23,5% | 58,9% |
| `ExtraTrees` | 0,5304 | 0,3796 | 0,892 | 25,3% | 55,1% |
| `Category Median Baseline` | 0,6190 | 0,4024 | 0,854 | 29,4% | 53,3% |
| `Dummy (Global Median)` | 1,7890 | 1,3202 | -0,224 | 87,1% | 22,4% |

![Biểu đồ kiểm định chéo 5-fold cho thấy RidgeCV đạt sai số RMSE log thấp nhất 0,4609, tốt hơn 25,5% so với baseline trung vị nhóm.](assets/chart_model_cv_benchmark.png)

### Biểu đồ chẩn đoán Machine Learning (matplotlib)

![Biểu đồ phân tán so sánh đơn giá thực tế và dự đoán từ kiểm định chéo 5-fold của RidgeCV kèm vùng sai số ±30%.](assets/ml_actual_vs_predicted.png)

![Biểu đồ chẩn đoán phần dư RidgeCV gồm phần dư theo giá dự đoán kèm khoảng Conformal 80% và phân phối sai số chuẩn.](assets/ml_residuals_diagnostics.png)

![Biểu đồ cột ngang 14 hệ số log và hệ số nhân tác động mạnh nhất đến đơn giá VNĐ/m² trong mô hình RidgeCV.](assets/ml_feature_coefficients.png)

![Đường học mô hình RidgeCV so sánh sai số RMSE huấn luyện và kiểm định chéo 5-fold theo số lượng mẫu.](assets/ml_learning_curve.png)

| Mô hình Suite B (Holdout `Q1 2026`, 31 loại công trình) | RMSE (Triệu VNĐ/m²) | MAE | MAPE % |
| --- | ---: | ---: | ---: |
| **Last-Quarter Momentum (`Q3→Q4`) ★** | **0,755** | **0,679** | **2,67%** |
| Trailing Avg Growth (`Q2–Q4`) | 1,040 | 0,950 | 3,81% |
| Pooled Ridge Log-Growth | 1,224 | 1,126 | 4,55% |
| Naive Persistence (`Q4 = Q1`) | 1,364 | 1,251 | 5,04% |

![Biểu đồ chỉ số chi phí xây dựng DLS thực tế Q2 2025 đến Q1 2026 và đường nét đứt dự báo Q2 đến Q4 2026 cho sáu loại công trình tiêu biểu.](assets/chart_dls_forecast_2026.png)

![Biểu đồ hai khung thể hiện mức tăng lương nhân công xây dựng tư nhân và biến động giá vật tư MEP nổi bật trong Q1 2026 theo DLS Consultant.](assets/chart_labour_and_materials_2026q1.png)

**Giới hạn chính là độ phân tán tự nhiên của báo giá.** Với cùng một đầu vào, báo giá công khai giữa các công ty Việt Nam chênh nhau **2–3 lần** (ví dụ thiết kế kiến trúc biệt thự hiện đại tại TP.HCM dao động `100.000 – 315.000 VNĐ/m²`), và **71/107 dòng** là khoảng giá có nửa biên độ trung vị `±18,5%`. Sai số sàn không thể giảm (Bayes error) trên các mẫu trùng đặc trưng là `MdAPE ≥ 11,1%` / `MAPE ≥ 22,6%`, nên **không thể đạt độ chính xác điểm 99%** nếu thiếu bảng khối lượng BOQ chi tiết và hợp đồng quyết toán thực tế (số tầng, loại móng, độ rộng hẻm, thương hiệu vật tư).

[Xem tệp chỉ số](ml/artifacts/model_evaluation.json) · [Phân tích nguyên nhân sai số](docs/PROJECT.vi.md)

## Tái lập toàn bộ pipeline

Dùng cùng môi trường Python 3.12 từ thư mục gốc. Trên macOS/Linux, thay `.\.venv\Scripts\python.exe` bằng `.venv/bin/python`.

```powershell
cd ml
.\.venv\Scripts\python.exe -m pip install -r requirements.txt matplotlib pillow
.\.venv\Scripts\python.exe train_cost_models.py
.\.venv\Scripts\python.exe ..\docs\generate_assets.py
.\.venv\Scripts\python.exe ..\docs\generate_ml_charts.py
```

Quá trình huấn luyện sẽ cập nhật `ml/artifacts/unit_rate_model.joblib`, `model_evaluation.json`, `unit_rate_training_clean.csv` và `dls_forecast_2026.csv`. Các script đồ họa sẽ tái tạo toàn bộ 9 biểu đồ PNG và `assets/project_explainer.gif`.

| Đọc theo mã nguồn | Tệp |
| --- | --- |
| Dữ liệu đã xác minh | [Bảng giá 2026](vietnam_pricing_benchmarks_2026.csv) · [Chi phí công trình DLS](dls_2026q1_building_costs_m2.csv) · [Nhân công & Vật tư DLS](dls_2026q1_labour_and_materials.csv) |
| Thu thập trên 1.000+ công ty | [harvest_vietnam_aec.py](search_docker_harvester/harvest_vietnam_aec.py) · [dorks_vietnam_aec.txt](search_docker_harvester/dorks_vietnam_aec.txt) · [docker-compose.yml](search_docker_harvester/docker-compose.yml) |
| Huấn luyện, kiểm thử & dự báo | [train_cost_models.py](ml/train_cost_models.py) · [model_evaluation.json](ml/artifacts/model_evaluation.json) · [dls_forecast_2026.csv](ml/artifacts/dls_forecast_2026.csv) |
| Dự đoán CLI & giao diện web | [predict_cost.py](ml/predict_cost.py) · [dashboard/index.html](dashboard/index.html) |
| Tái tạo biểu đồ & ảnh GIF | [generate_assets.py](docs/generate_assets.py) · [generate_ml_charts.py](docs/generate_ml_charts.py) · [assets/](assets/) |

> [!IMPORTANT]
> Kết quả chỉ phục vụ lập ngân sách sơ bộ và nghiên cứu. Hãy luôn đối chiếu kết cấu, loại móng, tiêu chuẩn MEP và điều kiện mặt bằng với kỹ sư dự toán hoặc nhà thầu có chứng chỉ trước khi ký hợp đồng.
