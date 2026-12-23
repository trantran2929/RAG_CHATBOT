# Dự báo production (`modules/ML/forecast/`)

Đây là phần ML duy nhất chatbot dùng, qua tool `forecast_stock`. Kết quả chỉ để tham khảo.
Nghiên cứu ([research.md](research.md)) không tìm được lợi thế giao dịch, nên `trade_signal` bên dưới
chỉ là cách đọc dự báo sau ngưỡng chi phí, không phải khuyến nghị.

## Cách hoạt động

| Hàm (`forecast/pipeline.py`) | Làm gì |
|---|---|
| `smart_predict(symbol)` | Tự chọn: trong phiên thì gọi `predict_next_step_in_session`, ngoài phiên thì `predict_next_session` |
| `predict_next_session(symbol)` | Phiên sáng kế tiếp: gọi `forecast_gap`. Lúc nghỉ trưa: hướng nến đầu phiên chiều = ngược phút có đổi giá cuối buổi sáng (65,6% khi giá có đổi); trong phiên sáng chỉ có dải |
| `predict_next_step_in_session(symbol)` | Phút kế tiếp: dải 90% theo độ lệch chuẩn return 1 phút của hôm nay, không nêu hướng (quy luật bật giá mất sau 1 phút trễ). Thiếu nến phút thì dùng AutoReg giá ngày và gắn `source_used=daily_fallback` |
| `forecast_gap(symbol)` | Giá đóng cửa phiên kế tiếp: mean = giá gần nhất (random walk), dải 90% = ±1,645·σ EWMA (λ = 0,94) của return 365 ngày. Kèm `direction_hint`: ngược chiều phiên ATC phiên gần nhất (đúng 52,6%, xem [new-info-direction-eval.md](new-info-direction-eval.md)). Không cần train hay lưu model |
| `train_gap_model` | SARIMAX cũ, giữ để nghiên cứu; chatbot không còn gọi (xem [forecast-eval.md](forecast-eval.md)) |
| `refresh_stale_models(symbols)` | Ingestion gọi sau mỗi vòng crawl; giờ chỉ chạy `forecast_gap` để kiểm tra dữ liệu |

Chi tiết quan trọng:

- **Dữ liệu giá** lấy qua `modules/api/stock_api.py` (Vietcap). Giá cổ phiếu dùng VNĐ, chỉ số dùng điểm.
- **Lịch giao dịch**: không tạo dòng cuối tuần; ngày nghỉ lấy từ package `holidays` (có fallback cho lễ cố định).
- **Vì sao không dùng SARIMAX**: đánh giá walk-forward 29 mã VN30 × 250 phiên ([forecast-eval.md](forecast-eval.md))
  cho thấy SARIMAX có RMSE kém hơn dự báo "giá giữ nguyên" 0,82% và chỉ thắng ở 6/29 mã; khoảng EWMA
  hẹp hơn mà coverage vẫn ≈ 90%.
- **SARIMAX cũ** (`train_gap_model`, `news_features.py`, `sarimax.py`): exog tin tức và lag giá đều `shift(1)`,
  grid `p,q ≤ 2`. Giữ lại để so sánh khi có dữ liệu tin point-in-time đủ dài.
- **`trade_signal`** (`signal_from_return`): BUY/SELL chỉ khi return dự báo vượt 35 bps phí + 15 bps đệm,
  còn lại là NO_TRADE. Vì nghiên cứu không tìm thấy lợi thế giao dịch, formatter chỉ hiển thị
  "Hướng dự báo: tăng/giảm/chưa rõ", không in BUY/SELL.
- **Freshness**: `forecast_gap` đọc giá mới mỗi lần gọi nên luôn tính tới phiên gần nhất (`model_trained_through`).
- **Formatter** (`modules/api/forecast_api.py`): kiểm tra đủ `px_mean/px_lo/px_hi`, dịch độ tin cậy sang tiếng Việt,
  ghi rõ ngày model học tới và khi nào là daily fallback.

## Biến môi trường

| Biến | Mặc định | Ý nghĩa |
|---|---|---|
| `MODELS_DIR`, `MODEL_MAX_STALENESS_DAYS`, `MODEL_HOLDOUT_SIZE`, `SARIMAX_MAX_P/Q` | `models`, `0`, `20`, `2` | Chỉ dùng cho `train_gap_model` (SARIMAX cũ) |
| `TRADING_ROUND_TRIP_COST_BPS` | `35` | Phí khứ hồi dùng cho ngưỡng hướng |
| `TRADING_SIGNAL_BUFFER_BPS` | `15` | Biên an toàn cộng thêm |
| `QDRANT_HOST`, `QDRANT_PORT`, `QDRANT_TIMEOUT`, `QDRANT_COLLECTION` | `localhost`, `6333`, `10`, `cafef_articles` | Nguồn tin cho exog của SARIMAX cũ |
| `ML_RETRAIN_AFTER_INGEST` | `1` | Ingestion có gọi `refresh_stale_models` sau mỗi vòng không |
| `ML_RETRAIN_SYMBOLS` | `FPT,HPG,VCB,SHS,THU` | Danh sách mã được làm mới |

## Lệnh kiểm tra

```powershell
# dự báo phiên kế tiếp
docker compose exec ingestion python -c "from modules.ML.forecast.pipeline import predict_next_session; print(predict_next_session('FPT'))"

# đánh giá lại walk-forward trên VN30 (khoảng 6 phút với 4 lõi)
python -m modules.ML.research.forecast_eval.run_evaluate --end <YYYY-MM-DD> --output-dir models/forecast_eval_<ngày>

# backtest walk-forward price-only (không dùng news exog vì chưa có snapshot tin point-in-time)
docker compose exec ingestion python -c "from modules.ML.research.phase1.backtest import backtest_gap_model,print_backtest_report; print_backtest_report(backtest_gap_model('FPT',60))"
```

## Giới hạn

- Chatbot không dự báo hướng cho phiên kế tiếp vì chưa có phương pháp nào thắng "giá giữ nguyên".
  Dải 90% chỉ đúng trung bình; ngày có tin lớn hay chạm biên độ có thể vượt dải.
- Hướng nến đầu phiên chiều chỉ phản ánh dao động giữa giá mua/bán ([direction-intraday-eval.md](direction-intraday-eval.md)),
  không phải xu hướng, và nhỏ hơn phí giao dịch. Dải phiên chiều có coverage thực tế ~81%, hẹp hơn danh nghĩa.
- Đoán hướng phiên kế tiếp: 6 quy tắc từ giá ngày đều không vượt 50% có ý nghĩa; từ thông tin mới chỉ có
  `atc_reversal` đạt (52,6%, hơn baseline ~0,9 điểm, không bù được phí).
- News exog còn thưa và chưa có snapshot point-in-time (từ PR #8 mới bắt đầu ghi `collected_at_ts`).
- Không diễn giải khoảng tin cậy thống kê thành xác suất chắc chắn tăng/giảm.
