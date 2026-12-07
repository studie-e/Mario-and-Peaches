# Thí nghiệm của Linh: so sánh γ trên màn 1-1

## Câu hỏi và giao thức

Giả thuyết trước khi chạy: γ = 0,99 có thể giúp Mario tính đến phần thưởng xa hơn và tiến tới cờ tốt hơn γ = 0,9. Bốn lượt train dùng cùng mã và cấu hình, chỉ thay γ và seed. Mỗi γ được chạy với seed 1 và 2. Tất cả dùng CPU, 16 môi trường, 256 bước/môi trường/lần cập nhật, 2 luồng Torch, 4 epoch, 8 minibatch và ngân sách đặt trước là 3.000.000 bước. Checkpoint cuối thực tế ở bước 3.002.368 do kích thước rollout là 4.096 mẫu. Nguồn cấu hình nằm trong từng thư mục `runs/1-1/{hien,linh,cuc,chi}/` dưới đây.

| Người | γ | Seed train | Checkpoint cuối | Chấm 20 lượt, seed 2026 | X trung bình |
|---|---:|---:|---:|---:|---:|
| Hiền | 0,9 | 1 | 3.002.368 | 19/20 | 3126,3 |
| Linh | 0,9 | 2 | 3.002.368 | 19/20 | 3126,5 |
| Cúc | 0,99 | 1 | 3.002.368 | 20/20 | 3161,0 |
| Chi | 0,99 | 2 | 3.002.368 | 20/20 | 3161,0 |

Chấm theo cùng giao thức: 20 lượt, seed đánh giá 2026, tối đa 3.000 bước/lượt. Bảng dựa trên [`results/so-sanh-1-1-20261126/summary.json`](../results/so-sanh-1-1-20261126/summary.json). Lưu ý seed đánh giá 2026 khác seed huấn luyện 1 và 2. Bản chạy thử 8 môi trường của Linh **không** nằm trong so sánh này vì kích thước rollout khác.

## Đường cong học và chẩn đoán PPO

Hình [`figures/so-sanh-gamma-1-1.png`](../figures/so-sanh-gamma-1-1.png) chồng bốn lượt train theo số bước: lợi tức, vị trí x, tỷ lệ chạm cờ trên 100 lượt train gần nhất, entropy, approx KL, clipfrac; hàng cuối là tỷ lệ chạm cờ và x trong đánh giá 5 lượt tại mỗi checkpoint. Đường của Cúc đã loại 52 mốc bước lặp do resume, giữ bản ghi cuối ở mỗi mốc.

Trong giai đoạn đầu, hai lượt γ=0,9 tăng x và tỷ lệ chạm cờ sớm hơn hai lượt γ=0,99; đến khoảng 2,5–3M bước cả bốn đường đều gần trần. Vì vậy không thể nói γ=0,99 học nhanh hơn. Ở 50 lần cập nhật cuối, lợi tức trung bình của bốn lượt lần lượt là 101,68; 101,74; 102,22; 102,15 và tỷ lệ chạm cờ trong log train là 0,959; 0,966; 0,979; 0,977. Đây là chỉ số từ cửa sổ 100 episode train, không thay thế kết quả chấm độc lập.

Entropy giảm từ khoảng 1,94 về khoảng 0,62–0,76: chính sách dần bớt ngẫu nhiên nhưng không mất khám phá ngay đầu. Approx KL và clipfrac đều giảm về gần 0 ở cuối vì learning rate được anneal về 0; không thấy đỉnh kéo dài của hai chỉ số này. Không nên suy ra chính sách "tốt" chỉ từ KL/clipfrac: cần đối chiếu với tỷ lệ chạm cờ. Lượt Chi còn entropy cuối cao hơn ba lượt kia nhưng vẫn đạt 20/20.

Lệnh tạo lại hình (chạy từ gốc repo):

```bash
python scripts/ve_do_thi.py runs/1-1/hien/gamma09-seed1-3m runs/1-1/linh/gamma09-seed2-3m-16env runs/1-1/cuc/gamma099-seed1-3m runs/1-1/chi/gamma099-seed2-3m --label "gamma=.9 seed=1 (Hien)" --label "gamma=.9 seed=2 (Linh)" --label "gamma=.99 seed=1 (Cuc)" --label "gamma=.99 seed=2 (Chi)" --output figures/so-sanh-gamma-1-1.png
```

## Kết luận để đưa vào báo cáo

Ở cùng ngân sách 3M và hai seed train, γ=0,99 nhỉnh hơn γ=0,9 trong phép chấm 20 lượt: 20/20 ở cả hai seed so với 19/20 ở cả hai seed. Tuy nhiên chênh chỉ **1 lượt/20 mỗi seed**, và dùng một seed đánh giá chung, nên chưa đủ để khẳng định γ=0,99 có xác suất thắng thực sự cao hơn trên mọi seed/chuỗi khởi đầu. Kết luận phù hợp: **ưu tiên checkpoint γ=0,99 cho màn 1-1 theo kết quả đã đo, nhưng không tuyên bố γ=0,99 luôn tốt hơn**. Cúc được chọn làm nguồn chuyển giao vì 100/100 trong đánh giá bổ sung, Chi đạt 98/100; chưa có đánh giá 100 lượt tương ứng cho Hiền/Linh để so sánh hai γ trên giao thức đó. Nguồn: [`results/so-sanh-1-1-100-luot/selection.json`](../results/so-sanh-1-1-100-luot/selection.json), [`best_models/1-1/model_info.json`](../best_models/1-1/model_info.json).

Để kiểm chứng khác biệt nhỏ này chắc hơn cần thêm seed train hoặc tăng số lượt đánh giá **đồng đều cho cả bốn checkpoint**. Không được lấy 100 lượt của chỉ nhóm γ=0,99 để chứng minh γ=0,99 thắng nhóm γ=0,9.
