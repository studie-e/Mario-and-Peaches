# Tập giữ riêng 2 · Kết quả chấm độc lập

Chấm một lần lúc 2026-12-22T21:24+07:00, sau khi khóa dự đoán (`predictions.csv` SHA-256 `949a6424c1e2…`, khóa lúc 2026-12-22T21:22:10+07:00). Giao thức: [PROTOCOL.md](PROTOCOL.md). Khoảng 95% bootstrap theo lượt gốc, phân tầng theo checkpoint.

## Số mẫu theo checkpoint

| Checkpoint | Nhóm | Lượt chấm / dự kiến | Trạng thái chấm / dự kiến | Dương theo D | Dương theo D_cv | Bị loại |
|---|---|---:|---:|---:|---:|---:|
| B11 | cũ | 6/6 | 12/12 | 0 | 0 | 0 |
| C11 | cũ | 6/6 | 11/12 | 3 | 3 | 1 |
| C33 | cũ | 6/6 | 12/12 | 0 | 0 | 0 |
| A11 | thêm mới | 6/6 | 12/12 | 3 | 3 | 0 |
| A33 | thêm mới | 6/6 | 12/12 | 5 | 5 | 0 |
| A22 | chưa train | 6/6 | 12/12 | 0 | 0 | 0 |
| B33 | chưa train | 5/6 | 10/12 | 3 | 3 | 2 |
| C22 | chưa train | 6/6 | 11/12 | 3 | 2 | 1 |

## PR-AUC · Nhãn chính D ≥ 0,5

| Nhóm | Trạng thái / lượt | Dương | tỷ lệ dương | entropy thấp | entropy cao | mlp_cu | mlp_cu_moi |
|---|---:|---:|---:|---:|---:|---:|---:|
| tất cả | 92/47 | 17 | 0,185 [0,120–0,250] | 0,381 [0,249–0,590] | 0,130 [0,086–0,197] | 0,284 [0,152–0,490] | 0,250 [0,148–0,409] |
| cũ (thiếu dữ liệu) | 35/18 | 3 | 0,086 [0,028–0,143] | 0,145 [0,048–0,333] | 0,090 [0,037–0,224] | 0,429 [0,029–1,000] | 0,317 [0,091–0,500] |
| thêm mới | 24/12 | 8 | 0,333 [0,167–0,500] | 0,673 [0,436–0,921] | 0,249 [0,133–0,443] | 0,508 [0,209–0,726] | 0,447 [0,224–0,815] |
| chưa train | 33/17 | 6 | 0,182 [0,061–0,312] | 0,494 [0,173–0,766] | 0,134 [0,062–0,255] | 0,262 [0,077–0,579] | 0,279 [0,085–0,627] |

| Nhóm | Hiệu PR-AUC | Hiệu | Khoảng 95% | Bỏ mẫu bootstrap | Kết luận |
|---|---|---:|---|---:|---|
| tất cả | mlp_cu_moi - mlp_cu **(chính)** | -0,035 | -0,163 đến 0,055 | 0.0% | chưa phân biệt được |
| tất cả | mlp_cu - entropy thấp | -0,097 | -0,331 đến 0,108 | 0.0% | chưa phân biệt được |
| tất cả | mlp_cu_moi - entropy thấp | -0,131 | -0,336 đến 0,014 | 0.0% | chưa phân biệt được |
| cũ | mlp_cu_moi - mlp_cu | -0,112 | -0,500 đến 0,212 | 1.5% | thiếu dữ liệu |
| cũ | mlp_cu - entropy thấp | 0,284 | -0,049 đến 0,833 | 1.5% | thiếu dữ liệu |
| cũ | mlp_cu_moi - entropy thấp | 0,172 | -0,050 đến 0,333 | 1.5% | thiếu dữ liệu |
| thêm mới | mlp_cu_moi - mlp_cu | -0,062 | -0,256 đến 0,239 | 0.0% | chưa phân biệt được |
| thêm mới | mlp_cu - entropy thấp | -0,164 | -0,582 đến 0,153 | 0.0% | chưa phân biệt được |
| thêm mới | mlp_cu_moi - entropy thấp | -0,226 | -0,559 đến 0,127 | 0.0% | chưa phân biệt được |
| chưa train | mlp_cu_moi - mlp_cu | 0,017 | -0,111 đến 0,140 | 0.1% | chưa phân biệt được |
| chưa train | mlp_cu - entropy thấp | -0,232 | -0,444 đến -0,028 | 0.1% | giảm |
| chưa train | mlp_cu_moi - entropy thấp | -0,215 | -0,489 đến 0,048 | 0.1% | chưa phân biệt được |

## PR-AUC · Nhãn phụ D_cv ≥ 0,5

| Nhóm | Trạng thái / lượt | Dương | tỷ lệ dương | entropy thấp | entropy cao | mlp_cu | mlp_cu_moi |
|---|---:|---:|---:|---:|---:|---:|---:|
| tất cả | 92/47 | 16 | 0,174 [0,109–0,242] | 0,382 [0,246–0,601] | 0,121 [0,079–0,189] | 0,288 [0,150–0,504] | 0,237 [0,135–0,403] |
| cũ (thiếu dữ liệu) | 35/18 | 3 | 0,086 [0,028–0,143] | 0,145 [0,048–0,333] | 0,090 [0,037–0,224] | 0,429 [0,029–1,000] | 0,317 [0,091–0,500] |
| thêm mới | 24/12 | 8 | 0,333 [0,167–0,500] | 0,673 [0,436–0,921] | 0,249 [0,133–0,443] | 0,508 [0,209–0,726] | 0,447 [0,224–0,815] |
| chưa train | 33/17 | 5 | 0,152 [0,030–0,281] | 0,529 [0,191–0,805] | 0,108 [0,038–0,230] | 0,271 [0,061–0,608] | 0,249 [0,055–0,626] |

| Nhóm | Hiệu PR-AUC | Hiệu | Khoảng 95% | Bỏ mẫu bootstrap | Kết luận |
|---|---|---:|---|---:|---|
| tất cả | mlp_cu_moi - mlp_cu | -0,051 | -0,188 đến 0,045 | 0.0% | chưa phân biệt được |
| tất cả | mlp_cu - entropy thấp | -0,094 | -0,344 đến 0,126 | 0.0% | chưa phân biệt được |
| tất cả | mlp_cu_moi - entropy thấp | -0,145 | -0,361 đến 0,007 | 0.0% | chưa phân biệt được |
| cũ | mlp_cu_moi - mlp_cu | -0,112 | -0,500 đến 0,212 | 1.5% | thiếu dữ liệu |
| cũ | mlp_cu - entropy thấp | 0,284 | -0,049 đến 0,833 | 1.5% | thiếu dữ liệu |
| cũ | mlp_cu_moi - entropy thấp | 0,172 | -0,050 đến 0,333 | 1.5% | thiếu dữ liệu |
| thêm mới | mlp_cu_moi - mlp_cu | -0,062 | -0,256 đến 0,239 | 0.0% | chưa phân biệt được |
| thêm mới | mlp_cu - entropy thấp | -0,164 | -0,582 đến 0,153 | 0.0% | chưa phân biệt được |
| thêm mới | mlp_cu_moi - entropy thấp | -0,226 | -0,559 đến 0,127 | 0.0% | chưa phân biệt được |
| chưa train | mlp_cu_moi - mlp_cu | -0,022 | -0,171 đến 0,107 | 0.7% | chưa phân biệt được |
| chưa train | mlp_cu - entropy thấp | -0,258 | -0,520 đến -0,021 | 0.7% | giảm |
| chưa train | mlp_cu_moi - entropy thấp | -0,280 | -0,589 đến 0,000 | 0.7% | chưa phân biệt được |

## Kết luận chính

Thêm dữ liệu A11/A33: PR-AUC đổi -0,035 (95%: -0,163 đến 0,055) → **chưa phân biệt được**.

## Mô hình đã khóa

| Mô hình | Trạng thái train | Checkpoint train | SHA-256 |
|---|---:|---|---|
| mlp_cu | 116 | B11, C11, C33 | `5d264d1845b7…` |
| mlp_cu_moi | 226 | A11, A33, B11, C11, C33 | `74e69a6cddd7…` |

Nhóm có ít hơn 5 trạng thái mỗi lớp hoặc ít hơn 10 lượt gốc ghi 'thiếu dữ liệu' và không kết luận. Nhãn từng trạng thái giữ trong thư mục riêng, không đưa lên Git.
