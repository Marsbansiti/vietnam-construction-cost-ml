<div align="center">

# Thuyết Minh Dự Án — Vietnam Construction Cost ML

[English](PROJECT.md) &nbsp; / &nbsp; **Tiếng Việt** &nbsp; · &nbsp; [Quay lại README](../README.vi.md)

</div>

## 1. Truy vết ví dụ: Nhà phố 180 m² tại TP.HCM

Khi chạy [`predict_cost.py`](../ml/predict_cost.py), cùng một công trình (`Townhouse`, `HCMC`, `tier = 2`, `180 m²`) đi qua pipeline `RidgeCV` (`α = 0,3162`, mục tiêu `log(VNĐ/m²)`) và hệ số trượt giá DLS (`2026_Q1`–`2026_Q4`):

1. **Đặc trưng phân loại (one-hot):** `category_group`, `property_class`, `region`.
2. **Đặc trưng số & cờ đã chuẩn hóa:** `tier_score` (`1–3`), `is_design_only`, `is_turnkey`, `is_commercial`, `is_trade`.
3. **Dự đoán đơn giá:** `exp(log_pred) × escalation_multiplier` trả về `VNĐ/m²` kỳ vọng.
4. **Khoảng bất định:**
   - Hai mô hình Ridge `min`/`max` ước tính **dải giá phân khúc**.
   - Phần dư kiểm định chéo 5-fold (`q10 = -0,5596`, `q90 = +0,4559`) tạo **khoảng dự đoán Conformal 80%**.

## 2. Tham số CLI & giá trị hợp lệ

| Tham số | Mặc định | Giá trị hợp lệ |
| --- | --- | --- |
| `--service` | bắt buộc | 21 nhóm gồm `Architecture Design`, `Interior Design`, `Rough Construction`, `Turnkey Construction`, `Turnkey Renovation`, `Commercial Fit-Out (Office)`, `Trade:*` |
| `--property` | bắt buộc | `Apartment`, `Cafe/F&B`, `General Residential`, `Hotel/Resort`, `Office`, `Permit`, `Townhouse`, `Trade Work`, `Villa` |
| `--region` | `HCMC` | `Da Nang`, `HCMC`, `HCMC/Hanoi`, `Hanoi`, `Nationwide` |
| `--tier` | `2` | `1` (Cơ bản/Hiện đại), `2` (Trung bình/Tân cổ điển), `3` (Cao cấp/Luxury/Cổ điển) |
| `--area` | bắt buộc | Diện tích sàn dương (`m²`) |
| `--quarter` | `2026_Q1` | `2026_Q1` (`×1,000`), `2026_Q2` (`×1,0259`), `2026_Q3` (`×1,0519`), `2026_Q4` (`×1,0784`) |
| `--json` | tắt | Xuất JSON cho tích hợp tự động |

## 3. Phân tích sai số & vì sao không đạt độ chính xác điểm 99%

Trên **107 dòng `m²` cùng hệ quy chiếu** trong [`vietnam_pricing_benchmarks_2026.csv`](../vietnam_pricing_benchmarks_2026.csv):
- **71 / 107 dòng** là khoảng giá ngay trong báo giá của **một** công ty (nửa biên độ trung vị `±18,5%`, tối đa `±51,5%`).
- Trên **22 nhóm trùng hệt đặc trưng** (`52` dòng), giá thực tế chênh **2–3 lần** — tạo **ngưỡng sai số Bayes không thể giảm** `MdAPE ≥ 11,1%` / `MAPE ≥ 22,6%`.
- Bổ sung từ khóa mô tả phạm vi giúp `MdAPE` giảm còn **`22,4%`** (công ty chưa thấy); bổ sung `company_source` giảm còn **`17,9%`** (`R²_log = 0,933`).
- Một `DecisionTreeRegressor` không điều chuẩn đạt điểm train giả `R²_log = 0,9995` nhưng sụt xuống **`0,848`** trên 5-fold CV.

Để kéo sai số dự toán xuống mức **3–8%** của kỹ sư QS thực tế, cần thu thập khối lượng BOQ chi tiết (bê tông `m³`, thép `kg`, gạch `m²`, dây cáp `m`, ngày công) nhân đơn giá vật tư từ [`dls_2026q1_labour_and_materials.csv`](../dls_2026q1_labour_and_materials.csv), cùng hợp đồng quyết toán có số tầng, loại móng, độ rộng hẻm và thương hiệu vật tư hoàn thiện.
