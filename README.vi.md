<p align="right">
  <a href="README.md">English</a> | <strong>Tiếng Việt</strong>
</p>

# Nghiên Cứu Chi Phí Xây Dựng Việt Nam & Dự Toán Chi Phí Bằng Machine Learning

> **Bộ dữ liệu đơn giá thiết kế kiến trúc, thi công nội thất, cải tạo sửa chữa nhà và xây dựng trọn gói tại Việt Nam (2025–2026) đã xác minh từ nguồn thực tế — đi kèm công cụ thu thập dữ liệu Docker (SearXNG + Trang Vàng), mô hình dự đoán chi phí scikit-learn có kiểm định chéo, và giao diện web tương tác.**

![GIF Giải thích dự án](assets/project_explainer.gif)

---

## Mô Tả Dự Án

Dự án tổng hợp dữ liệu báo giá xây dựng **thực tế, có nguồn kiểm chứng** tại Việt Nam và chuyển hóa thành bộ công cụ dự toán chi phí có thể tái lập:

1. **Bộ dữ liệu thị trường đã xác minh (2025–2026):** Đơn giá (`VNĐ/m²`, `USD/m²`) thu thập trực tiếp từ **22 công ty thiết kế – thi công, nhà thầu cải tạo Việt Nam và tổ chức tư vấn quốc tế** (bao gồm **Cushman & Wakefield**, **DLS Consultant Q1 2026**, **AKITEK**, **Gia Bảo Group**, **Mai Việt**, **NEOHouse**, **SBS HOUSE**, **Hometalk**, **ATZ Luxury**, **AKISA**, **Royal Palace Design**...), cùng **410 tên miền ngành xây dựng/kiến trúc/nội thất** và **274 công ty** từ **Trang Vàng Việt Nam**.
2. **Công cụ thu thập dữ liệu Docker (`search_docker_harvester/`):** Cụm **SearXNG + Python** sẵn sàng chạy bằng Docker Compose với **45+ search dork tiếng Việt & tiếng Anh** và phân trang lịch sự qua **Trang Vàng Việt Nam** để mở rộng danh sách vượt **1.000–5.000+ công ty**.
3. **Pipeline Machine Learning trung thực (`ml/`):** Gồm hai nhóm mô hình độc lập, không rò rỉ dữ liệu:
   - **Dự đoán đơn giá (`RidgeCV`, mục tiêu log):** Dự đoán khoảng giá `thấp / kỳ vọng / cao` (`VNĐ/m²`) kèm **khoảng tin cậy Conformal 80%** cho thiết kế, xây thô, xây trọn gói, cải tạo, fit-out văn phòng và hạng mục lẻ (`5-Fold CV R²_log = 0,919`, `MdAPE = 24,8%`, giảm **25,5%** sai số RMSE so với baseline trung vị theo nhóm).
   - **Dự báo chỉ số chi phí DLS:** Kiểm định ngược trên dữ liệu chưa thấy **Q1 2026** của 31 loại công trình (`MAPE = 2,67%` / **độ chính xác 97,33%**), dự báo kịch bản leo thang `Q2–Q4 2026` (tăng trung bình **+7,8%** từ Q1 → Q4).
4. **Dashboard Web tương tác (`dashboard/index.html`):** Trang HTML độc lập không cần server, chạy đúng trọng số `RidgeCV` đã huấn luyện ngay trên trình duyệt — quy đổi trực tiếp VNĐ/USD, biểu đồ biên độ sai số, bảng đánh giá mô hình và biểu đồ dự báo DLS.

---

## Trực Quan Hóa & Biểu Đồ Dữ Liệu

### 1. Mặt bằng đơn giá thị trường Việt Nam 2026 (Biên độ Min–Max & Trung vị)
![Đơn giá thị trường Việt Nam 2026](assets/chart_unit_rates_2026.png)

### 2. So sánh hiệu năng mô hình ML (5-Fold Cross-Validation)
![So sánh mô hình ML](assets/chart_model_cv_benchmark.png)

### 3. Chỉ số chi phí xây dựng DLS & Dự báo Q2–Q4 2026*
![Dự báo chi phí xây dựng DLS 2026](assets/chart_dls_forecast_2026.png)

### 4. Biến động chi phí nhân công & vật tư Q1 2026
![Biến động nhân công và vật tư Q1 2026](assets/chart_labour_and_materials_2026q1.png)

### 5. Hệ sinh thái doanh nghiệp xây dựng – kiến trúc – nội thất (410 tên miền + 274 công ty)
![Phân bố công ty xây dựng Việt Nam](assets/chart_companies_breakdown.png)

---

## Tóm Tắt Các Bộ Dữ Liệu

| Tệp dữ liệu | Số dòng | Nội dung |
|---|---:|---|
| [`vietnam_pricing_benchmarks_2026.csv`](vietnam_pricing_benchmarks_2026.csv) | **113** | Đơn giá & gói dịch vụ đã xác minh: thiết kế kiến trúc, nội thất, phần thô, xây nhà trọn gói, cải tạo, hạng mục lẻ & văn phòng |
| [`dls_2026q1_building_costs_m2.csv`](dls_2026q1_building_costs_m2.csv) | **31** | Chi phí xây dựng toàn diện (`Triệu VNĐ/m²`) giai đoạn `Q2 2025 – Q1 2026` (chưa VAT & dự phòng) |
| [`dls_2026q1_labour_and_materials.csv`](dls_2026q1_labour_and_materials.csv) | **39** | 10 nhóm nhân công tư nhân (`VNĐ/ngày` × 4 quý) + 29 vật tư/MEP Q1 2026 |
| [`vietnam_websites_discovered.csv`](vietnam_websites_discovered.csv) | **410** | Tên miền thực tế duy nhất (**204** trang có báo giá trực tiếp) từ 956 URL thu thập được |
| [`vietnam_companies_directory.csv`](vietnam_companies_directory.csv) | **274** | Tên công ty cụ thể trích xuất từ Trang Vàng Việt Nam & bảng xếp hạng |
| [`ml/artifacts/dls_forecast_2026.csv`](ml/artifacts/dls_forecast_2026.csv) | **31** | Bảng dự báo trượt giá `Q2 – Q4 2026` cho toàn bộ 31 loại công trình DLS |

---

## Cấu Trúc Thư Mục

```text
.
├── assets/                                 # GIF giải thích & 5 biểu đồ PNG xuất từ dữ liệu thật
├── dashboard/index.html                    # Giao diện web dự toán chi phí ML độc lập
├── docs/generate_assets.py                 # Script tái tạo toàn bộ biểu đồ PNG và GIF
├── ml/
│   ├── train_cost_models.py                # Pipeline huấn luyện, 5-fold CV, LOO-CV & backtest DLS
│   ├── predict_cost.py                     # Công cụ dòng lệnh (CLI) dự đoán chi phí theo quý
│   ├── requirements.txt                    # Thư viện Python ML
│   ├── README.md                           # Tài liệu ML & lộ trình tăng độ chính xác
│   └── artifacts/                          # Mô hình RidgeCV, JSON đánh giá, CSV sạch & dự báo
├── search_docker_harvester/
│   ├── docker-compose.yml                  # Cụm container SearXNG + harvester
│   ├── Dockerfile                          # Ảnh container cho harvester
│   ├── searxng_settings.yml                # Bật JSON API trên SearXNG nội bộ
│   ├── dorks_vietnam_aec.txt               # 45+ search dork ngành kiến trúc – nội thất – xây dựng
│   ├── harvest_vietnam_aec.py              # Script thu thập dữ liệu SearXNG & Trang Vàng
│   ├── requirements.txt                    # Thư viện harvester
│   └── README.md                           # Hướng dẫn chạy Docker harvester
├── vietnam_pricing_benchmarks_2026.csv
├── dls_2026q1_building_costs_m2.csv
├── dls_2026q1_labour_and_materials.csv
├── vietnam_websites_discovered.csv
├── vietnam_companies_directory.csv
├── README.md                               # Tài liệu tiếng Anh
└── README.vi.md                            # Tài liệu tiếng Việt
```

---

## Hướng Dẫn Chạy Nhanh

### 1. Chạy dự đoán chi phí ML bằng CLI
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

### 2. Mở Dashboard Web tương tác
Mở trực tiếp [`dashboard/index.html`](dashboard/index.html) bằng trình duyệt bất kỳ — không cần cài server.

### 3. Mở rộng danh sách vượt 1.000+ công ty (Docker Harvester)
```bash
cd search_docker_harvester
# Đổi secret_key trong searxng_settings.yml thành chuỗi ngẫu nhiên trước khi chạy
docker compose up --build
```

### 4. Tái tạo biểu đồ PNG & ảnh GIF
```bash
ml/.venv/bin/pip install matplotlib pillow
ml/.venv/bin/python docs/generate_assets.py
```

---

## Hiệu Năng Mô Hình & Giới Hạn Thực Tế

| Mô hình (Suite A, 5-Fold CV, `n = 107`) | RMSE (log) | R² (log) | MdAPE % | Trong ±30% |
|---|---:|---:|---:|---:|
| **`RidgeCV (Tuned L2)` ★** | **0,4609** | **0,919** | 24,8% | 57,0% |
| `GradientBoosting` | 0,5022 | 0,904 | **22,0%** | **60,7%** |
| `RandomForest` | 0,5172 | 0,898 | 23,5% | 58,9% |
| `Category Median Baseline` | 0,6190 | 0,854 | 29,4% | 53,3% |
| `Dummy (Global Median)` | 1,7890 | -0,224 | 87,1% | 22,4% |

- **Vì sao không đạt độ chính xác điểm 99%?** Báo giá công khai giữa các công ty Việt Nam cho cùng một loại công trình chênh nhau **2–3 lần** (ví dụ thiết kế kiến trúc biệt thự hiện đại tại TP.HCM dao động từ `100.000` đến `315.000 VNĐ/m²`), và ngay trong báo giá của **một** công ty cũng có biên độ trung vị `±18,5%`. Ngưỡng sai số tối thiểu không thể giảm (Bayes error) trên các mẫu trùng đặc trưng là `MdAPE ≥ 11,1%` / `MAPE ≥ 22,6%`.
- **Cách đưa sai số xuống mức ~3–8%:** Chuyển sang bóc tách **khối lượng BOQ chi tiết** (bê tông m³, thép kg, gạch m², dây điện m, công thợ) nhân đơn giá như [`dls_2026q1_labour_and_materials.csv`](dls_2026q1_labour_and_materials.csv), đồng thời mở rộng bằng hợp đồng quyết toán thực tế có số tầng, loại móng (`móng đơn/cọc/băng`), độ rộng hẻm vận chuyển và thương hiệu vật tư hoàn thiện.

---

## Nguồn Dữ Liệu Chính

- **DLS Consultant** — *Quarterly Cost Report 2026Q1* (PDF)
- **Cushman & Wakefield** — *Vietnam Office Fit Out Cost Guide* (Tháng 3/2026)
- **VnEconomy** — *Chi phí xây dựng & cải tạo văn phòng tại Việt Nam*
- **Các đơn vị thiết kế – thi công & danh bạ Việt Nam:** AKITEK, Gia Bảo Group, Kiến trúc Mai Việt, NEOHouse JSC, SBS HOUSE, Hometalk, ATZ Luxury, Thiết Kế Nhà 365, AKISA, Royal Palace Design, Đại Phong Group, Nội Thất Điểm Nhấn, Ngôi Nhà Hoàn Hảo Cons, Xây Dựng Nhân Thủy, An Mộc, Hùng Anh Groups, TDA CARE, Xây Dựng Nguyên, Thạch Cao Hoàng Gia Phát, Huynchi, AIC JSC, RED Interior Design, Trang Vàng Việt Nam.
