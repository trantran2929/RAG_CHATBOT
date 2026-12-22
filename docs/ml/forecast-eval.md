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
- SARIMAX: giống production (fit trên log-return, chỉ dùng giá, `p,q ≤ 2`, trend `n`/`c`, chọn theo AIC). Ước lượng lại mỗi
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

## Kết quả (chạy 2026-12-22)

29 mã VN30 × 250 phiên = 7.250 dự báo; bỏ TCX (mới niêm yết, 289 phiên). Chi tiết ở
`models/forecast_eval/` (`report.json`, `per_symbol.csv`, `predictions.csv`).

**Mean** (log-return, gộp):

| Phương pháp | RMSE | Skill so với `zero` | Số mã có skill > 0 | Đúng hướng (phiên có đổi giá) |
|---|---:|---:|---:|---:|
| `zero` | 0,02184 | 0 | — | — |
| `hist_mean` | 0,02190 | −0,26% | 3/29 | 49,0% |
| `sarimax` | 0,02202 | −0,82% | 6/29 | 50,4% |

**Khoảng 90%** (gộp):

| Phương pháp | Coverage | Độ rộng | Interval score |
|---|---:|---:|---:|
| `sarimax_ci` | 91,0% | 7,34% | 0,1003 |
| `std60` | 89,8% | 6,97% | 0,0958 |
| `ewma` | 89,9% | 6,79% | **0,0932** |

`ewma` có interval score tốt hơn `sarimax_ci` ở 24/29 mã.

**Quyết định theo quy tắc:** mean = `zero` (SARIMAX và trung bình lịch sử đều thua "giá giữ
nguyên"), khoảng = `ewma`. Đã áp dụng vào `forecast_gap` trong `forecast/pipeline.py`:
chatbot không còn nêu hướng cho phiên kế tiếp, chỉ đưa dải giá 90% hẹp hơn mà vẫn đúng 90%.
Dự báo trong phiên (AutoReg) chưa được đánh giá ở đây và giữ nguyên.

Lưu ý khi đọc kết quả:

- Phương pháp được chọn trên chính 250 phiên này, nên coverage 89,9% là số trên tập chọn. Rủi ro
  nhỏ vì chỉ có 3 ứng viên, không tinh chỉnh tham số (λ = 0,94 cố định), nhưng nên kiểm tra lại
  coverage trên các phiên sau 2026-12-18.
- Dải chưa bị cắt theo biên độ sàn (HOSE ±7%); khi biến động cao, nửa dải EWMA có thể tới ~8,5%.
- Chưa đối chiếu giá Vietcap với ngày chia cổ tức/phát hành; 76/7.250 return vượt ±6,9%. Ảnh
  hưởng như nhau tới mọi phương pháp nên không đổi thứ hạng.
