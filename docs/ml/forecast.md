# Dự báo production (`modules/ML/forecast/`)

Đây là phần ML duy nhất chatbot dùng, qua tool `forecast_stock`. Kết quả chỉ để tham khảo.
Nghiên cứu ([research.md](research.md)) không tìm được lợi thế giao dịch, nên `trade_signal` bên dưới
chỉ là cách đọc dự báo sau ngưỡng chi phí, không phải khuyến nghị.

## Cách hoạt động

| Hàm (`forecast/pipeline.py`) | Làm gì |
|---|---|
| `smart_predict(symbol)` | Tự chọn: trong phiên thì gọi `predict_next_step_in_session`, ngoài phiên thì `predict_next_session` |
| `predict_next_session(symbol)` | SARIMAX dự báo log-return đóng cửa phiên kế tiếp, kèm khoảng bất định và hướng sau ngưỡng chi phí |
| `predict_next_step_in_session(symbol)` | AutoReg trên log-return intraday, dự báo 3 bước tới. Thiếu dữ liệu intraday thì dùng daily và gắn `source_used=daily_fallback`, độ tin cậy thấp |
| `train_gap_model` / `forecast_gap` | Train và dự báo SARIMAX, lưu vào `models/<MÃ>_gap.pkl|json` |
| `refresh_stale_models(symbols)` | Ingestion gọi sau mỗi vòng crawl để train lại model cũ |

Chi tiết quan trọng:

- **Dữ liệu giá** lấy qua `modules/api/stock_api.py` (Vietcap). Giá cổ phiếu dùng VNĐ, chỉ số dùng điểm.
- **Lịch giao dịch**: không tạo dòng cuối tuần; ngày nghỉ lấy từ package `holidays` (có fallback cho lễ cố định).
- **Exog**: feature tin tức/sentiment từ Qdrant (`news_features.py`) và lag giá 1/2/5 phiên, đều `shift(1)`.
  Qdrant lỗi thì train SARIMAX chỉ dùng giá, không làm hỏng API.
- **Grid SARIMAX** mặc định `p,q ≤ 2`. Model fit trên `RangeIndex`, ngày thật giữ trong metadata.
- **`trade_signal`** (`signal_from_return`): BUY/SELL chỉ khi return dự báo vượt 35 bps phí + 15 bps đệm,
  còn lại là NO_TRADE. Vì nghiên cứu không tìm thấy lợi thế giao dịch, formatter chỉ hiển thị
  "Hướng dự báo: tăng/giảm/chưa rõ", không in BUY/SELL.
- **Freshness**: metadata có `schema_version`, `last_train_date`, `holdout` (rmse, mae, directional accuracy).
  Model thiếu metadata, sai schema hoặc cũ hơn phiên gần nhất sẽ tự train lại.
- **Ghi file an toàn**: ghi ra file tạm rồi `os.replace`. Docker mount `./models:/app/models`.
- **Formatter** (`modules/api/forecast_api.py`): kiểm tra đủ `px_mean/px_lo/px_hi`, dịch độ tin cậy sang tiếng Việt,
  ghi rõ ngày model học tới và khi nào là daily fallback.

## Biến môi trường

| Biến | Mặc định | Ý nghĩa |
|---|---|---|
| `MODELS_DIR` | `models` | Thư mục lưu model |
| `MODEL_MAX_STALENESS_DAYS` | `0` | Số phiên model được phép cũ trước khi train lại |
| `MODEL_HOLDOUT_SIZE` | `20` | Số phiên holdout tính metric trong metadata |
| `SARIMAX_MAX_P`, `SARIMAX_MAX_Q` | `2` | Bậc tối đa khi chọn SARIMAX |
| `TRADING_ROUND_TRIP_COST_BPS` | `35` | Phí khứ hồi dùng cho ngưỡng hướng |
| `TRADING_SIGNAL_BUFFER_BPS` | `15` | Biên an toàn cộng thêm |
| `QDRANT_HOST`, `QDRANT_PORT`, `QDRANT_TIMEOUT`, `QDRANT_COLLECTION` | `localhost`, `6333`, `10`, `cafef_articles` | Nguồn tin cho exog |
| `ML_RETRAIN_AFTER_INGEST` | `1` | Ingestion có train lại model sau mỗi vòng không |
| `ML_RETRAIN_SYMBOLS` | `FPT,HPG,VCB,SHS,THU` | Danh sách mã được train lại |

## Lệnh kiểm tra

```powershell
# dự báo phiên kế tiếp
docker compose exec ingestion python -c "from modules.ML.forecast.pipeline import predict_next_session; print(predict_next_session('FPT'))"

# xem metadata model
docker compose exec ingestion python -c "import json; print(json.load(open('models/FPT_gap.json',encoding='utf-8')))"

# backtest walk-forward price-only (không dùng news exog vì chưa có snapshot tin point-in-time)
docker compose exec ingestion python -c "from modules.ML.research.phase1.backtest import backtest_gap_model,print_backtest_report; print_backtest_report(backtest_gap_model('FPT',60))"
```

## Giới hạn

- Holdout 20 phiên rất nhỏ. Smoke test FPT (20/07/2026) cho directional accuracy 55%, chưa có ý nghĩa thống kê.
- News exog còn thưa và chưa có snapshot point-in-time (từ PR #8 mới bắt đầu ghi `collected_at_ts`).
- SARIMAX/AutoReg chạy CPU. Cold-start một mã mất khoảng 1–2 phút; ingestion train nền nên không chặn request.
- Không diễn giải khoảng tin cậy thống kê thành xác suất chắc chắn tăng/giảm.
