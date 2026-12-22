# Phần ML — bản đồ nhanh

`modules/ML/` chia làm hai phần độc lập:

| Thư mục | Vai trò | Chatbot có dùng? |
|---|---|---|
| `forecast/` | Dự báo phiên kế tiếp (random walk + dải EWMA) và trong phiên cho tool `forecast_stock` | **Có** |
| `research/` | Nghiên cứu tín hiệu giao dịch Pha 1–4. **Đã dừng** ngày 2026-12-04 | Không |

Tài liệu:

- [forecast.md](forecast.md): cách dự báo production hoạt động, biến môi trường, lệnh kiểm tra.
- [forecast-eval.md](forecast-eval.md): đánh giá walk-forward VN30 dẫn tới việc bỏ SARIMAX khỏi chatbot.
- [direction-intraday-eval.md](direction-intraday-eval.md): đoán hướng phiên kế tiếp và dự báo trong phiên.
- [new-info-direction-eval.md](new-info-direction-eval.md): đoán hướng bằng khối ngoại và giá cuối phiên.
- [research.md](research.md): tóm tắt nghiên cứu tín hiệu, kết quả, kết luận và quy tắc nếu làm lại.
- [research-log.md](research-log.md): nhật ký gốc đầy đủ của nghiên cứu (dài, chỉ để tra cứu).

## Cấu trúc code

```text
modules/ML/
├── forecast/                 # production
│   ├── pipeline.py           # smart_predict, predict_next_session, forecast_gap, refresh_stale_models
│   ├── sarimax.py            # chọn bậc và fit SARIMAX
│   ├── news_features.py      # feature tin tức/sentiment từ Qdrant (exog)
│   ├── registry.py           # lưu/đọc model + metadata trong models/
│   └── metrics.py            # rmse, mae, ewma_sigma
└── research/                 # nghiên cứu
    ├── forecast_eval/        # so sánh walk-forward dự báo của chatbot (2026-12-22)
    ├── phase1/               # backtest SARIMAX walk-forward, risk filter
    ├── dataset/              # Pha 2: dataset point-in-time, target UP/DOWN/NO_TRADE
    ├── classifiers/          # Pha 3: Logistic/XGBoost, calibration, ablation, cổng train CV
    └── policy/               # Pha 4: xác suất → BUY/SELL/NO_TRADE, ensemble, chẩn đoán
```

Luồng chatbot: `modules/agent/tools.py` (`forecast_stock`) → `modules/api/forecast_api.py` →
`modules.ML.forecast.pipeline` (`smart_predict`, `predict_next_session`). Ingestion gọi
`refresh_stale_models` sau mỗi vòng crawl. Code `research/` không được import từ production.

## Artifact trong `models/`

Không sửa các file này trừ khi được yêu cầu rõ ràng (quy tắc trong `CLAUDE.md`).

| Đường dẫn | Ý nghĩa |
|---|---|
| `models/<MÃ>_gap.pkl`, `<MÃ>_gap.json` | Model SARIMAX cũ; chatbot không còn đọc |
| `models/forecast_eval/`, `models/direction_eval/`, `models/new_info_eval/` | Kết quả đánh giá walk-forward VN30 |
| `models/HPG_gap.meta.json`, `VCB_gap.meta.json`, `VCB_gap.model.pkl` | Định dạng cũ, không còn được đọc |
| `models/PNJ_backtest_trades.csv` | Xuất giao dịch backtest Pha 1 |
| `models/phase1_*` | Kết quả backtest Pha 1 (validation bị từ chối) |
| `models/phase2`, `phase2_recheck` | Dataset v1 trước/khi audit thủ công |
| `models/phase2_audited` | Dataset v1 chuẩn (5 mã), đầu vào mặc định của Pha 3–4 |
| `models/phase3/` | Báo cáo Logistic/XGBoost và `phase3_locked_config.json` |
| `models/phase4*/` | Policy khóa (`REJECTED`), ensemble và chẩn đoán |

Dataset v2 (VN30, 8 năm) được build trên máy local vào `models/phase2_v2*`, không commit.

## Đổi tên module

Đợt dọn ngày 2026-12-04 chuyển file như sau (lệnh trong `research-log.md` vẫn dùng tên cũ):

| Tên cũ `modules.ML.` | Tên mới `modules.ML.` |
|---|---|
| `pipeline`, `registry`, `metrics` | `forecast.pipeline`, `forecast.registry`, `forecast.metrics` |
| `features` | `forecast.news_features` |
| `predictors.sarimax_exog` | `forecast.sarimax` |
| `backtest`, `backtest_config`, `risk_features`, `risk_filter`, `risk_tuning` | `research.phase1.<cùng tên>` |
| `run_phase1_evaluation` | `research.phase1.run_evaluation` |
| `phase2_config`, `phase2_features`, `phase2_dataset` | `research.dataset.config`, `.features`, `.builder` |
| `run_phase2_dataset` | `research.dataset.run_build` |
| `phase3_<x>`, `run_phase3_<x>` | `research.classifiers.<x>`, `research.classifiers.run_<x>` |
| `run_train_cv_gate` | `research.classifiers.run_train_cv_gate` |
| `phase4_policy`, `phase4_ensemble`, `phase4_diagnostics`, `phase4_oof_diagnostics` | `research.policy.policy`, `.ensemble`, `.diagnostics`, `.oof_diagnostics` |
| `run_phase4_<x>` | `research.policy.run_<x>` |

Đã xóa: `feature_importance.py` (không ai gọi) và hàm vẽ `plot_prediction` trong backtest.

## Test

```bash
python -m pytest tests -q
python -m pytest tests/test_ml_pipeline.py tests/test_forecast_api.py -q   # chỉ phần production
```
