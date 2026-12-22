# Đánh giá walk-forward dự báo của chatbot

Đặc tả này được ghi **trước khi chạy** (2026-12-22). Không đổi quy tắc sau khi xem kết quả.

## Câu hỏi

Dự báo log-return đóng cửa phiên kế tiếp trong chatbot (`forecast/pipeline.py`) có tốt hơn
dự báo ngây thơ không, và khoảng bất định 90% có đúng 90% không?

## Thiết lập

- Rổ: VN30 hiện tại, mã nào thiếu lịch sử thì bỏ và ghi lại. Có survivorship bias.
- Dữ liệu: giá đóng cửa Vietcap, khóa ngày cuối `--end 2026-12-18`.
- Test: 250 phiên cuối của mỗi mã. Phiên `t` chỉ dùng return tới `t-1`, trong cửa sổ
  365 ngày lịch như production.
- SARIMAX: giống production (giá, `p,q ≤ 2`, trend `n`/`c`, chọn theo AIC). Ước lượng lại mỗi
  20 phiên; giữa hai lần chỉ lọc lại trên cửa sổ mới với tham số cũ. Không dùng exog tin tức
  vì chưa có snapshot point-in-time đủ dài.

## Ứng viên

| Loại | Tên | Cách tính |
|---|---|---|
| Mean | `zero` | Return = 0 (giá giữ nguyên) |
| Mean | `hist_mean` | Trung bình return trong cửa sổ train |
| Mean | `sarimax` | Dự báo SARIMAX |
| Khoảng | `sarimax_ci` | Khoảng tin cậy 90% của SARIMAX, quanh mean SARIMAX |
| Khoảng | `std60` | ±1,645 × độ lệch chuẩn 60 phiên gần nhất, quanh 0 |
| Khoảng | `ewma` | ±1,645 × σ EWMA (λ = 0,94), quanh 0 |

## Metric

- Mean: RMSE và MAE của log-return; `rmse_skill = 1 − RMSE / RMSE(zero)`; directional accuracy
  trên các phiên giá có đổi.
- Khoảng: coverage (tỷ lệ return thực nằm trong khoảng), độ rộng trung bình, và
  interval score (Gneiting & Raftery 2007; càng thấp càng tốt, phạt cả khoảng quá rộng lẫn
  return rơi ra ngoài).

## Quy tắc chọn (khóa trước)

1. **Mean**: `sarimax` hoặc `hist_mean` chỉ được giữ nếu `rmse_skill` gộp > 0 **và** skill > 0
   ở ít nhất 60% số mã. Nếu cả hai đạt, lấy cái có skill gộp cao hơn. Nếu không cái nào đạt,
   chatbot dùng `zero`, tức không dự báo hướng.
2. **Khoảng**: chọn interval score gộp thấp nhất trong các phương pháp có coverage gộp từ
   85% đến 95%. Nếu không có cái nào trong dải đó, lấy interval score thấp nhất và ghi rõ.
3. Áp dụng kết quả vào `forecast/pipeline.py`; giữ nguyên tên hàm và các trường trả về.

## Lệnh

```bash
python -m modules.ML.research.forecast_eval.run_evaluate --end 2026-12-18 --output-dir models/forecast_eval
```

## Kết quả

(Điền sau khi chạy.)
