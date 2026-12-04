# Nghiên cứu tín hiệu giao dịch (`modules/ML/research/`)

> **Trạng thái: DỪNG (2026-12-04).** Không model nào thắng baseline tần suất nhãn theo mã trên
> train CV. Validation v2 và final test chưa từng được mở. Nhật ký đầy đủ: [research-log.md](research-log.md).

## Bài toán

Dự báo nhãn ba trạng thái cho phiên `t`, dùng dữ liệu biết chậm nhất cuối phiên `t-1`:

```text
UP       nếu return > 0,50%     (35 bps phí khứ hồi + 15 bps đệm)
DOWN     nếu return < -0,50%
NO_TRADE nếu nằm giữa
```

Mục tiêu là tín hiệu còn lãi sau phí trên dữ liệu ngoài mẫu, không phải accuracy trong quá khứ.

## Các pha

| Pha | Code | Làm gì | Kết quả |
|---|---|---|---|
| 1 | `research/phase1/` | Backtest SARIMAX walk-forward 125 phiên × 5 mã, risk filter, so với momentum | 16 BUY / 625 phiên; không filter nào đạt coverage ≥2% và score >0 → `VALIDATION_REJECTED` |
| 2 | `research/dataset/` | Dataset point-in-time: feature OHLCV, thị trường, regime, đều `shift(1)`; split train/validation/final theo thời gian; audit giá | Dataset v1: 5 mã, ~3 năm (`models/phase2_audited`) |
| 3 | `research/classifiers/` | Logistic và XGBoost, 4 expanding folds, calibration, importance, ablation | XGBoost compact validation balanced accuracy 37,85% (majority 26,24%) |
| 4 | `research/policy/` | Xác suất → BUY/SELL/NO_TRADE, ensemble với SARIMAX, chẩn đoán | Directional accuracy 40,57%, BUY win rate sau phí 47,25% → `REJECTED` |

Sau Pha 4, so với **baseline tần suất nhãn theo mã** (dự báo bằng tỷ lệ UP/DOWN/NO_TRADE lịch sử của chính mã đó),
compact XGBoost có skill log loss -4,8%, tức thua baseline. Nút thắt được xác định là dữ liệu quá ít.

## Dataset v2 và cổng train CV

Đặc tả khóa trước khi xem kết quả:

- 28/30 mã VN30 (bỏ TCX, VPL vì thiếu lịch sử), 2920 ngày lịch (~8 năm), validation 250 và final test 250 phiên.
  Rổ VN30 hiện tại có survivorship bias, nên kết quả là cận trên.
- Split `market_dates` (mốc chung theo lịch VNINDEX). Embargo theo `label_end_date` giữa các split và trong mọi CV/OOF.
- **Cổng train CV** (không đọc validation): skill log loss trung bình > 0, ít nhất 75% fold có skill > 0,
  và balanced accuracy cao hơn baseline. Chỉ khi qua cổng mới được mở validation.

| Target | Model | Skill từng fold | Trung bình | Kết quả |
|---|---|---|---:|---|
| 1 phiên | XGBoost (all) | -3,39% / -0,41% / +1,35% / +1,91% | -0,13% | REJECTED |
| 1 phiên | Logistic (all) | -44,76% / +0,08% / +0,17% / +1,52% | -10,75% | REJECTED |
| 5 phiên | XGBoost (all) | -16,68% / -7,37% / -0,68% / -0,62% | -6,34% | REJECTED |
| 5 phiên | Logistic (all) | -134,11% / -12,91% / -14,38% / -12,41% | -43,45% | REJECTED |

SHA256 dataset: 1 phiên `787c7681…72a98e`, 5 phiên `eedb42be…75308`.

## Kết luận

Feature giá/khối lượng/thị trường không chứa thông tin dự báo vượt tỷ lệ nhãn của từng mã, cả với 1 và 5 phiên.
Theo quy tắc đã khóa: không thử thêm target, feature hay hyperparameter trên cùng dữ liệu.

## Nếu làm lại

1. Cần **nguồn thông tin mới**: tin tức có mốc thời gian thu thập (`collected_at_ts`, đã ghi từ PR #8),
   dòng tiền khối ngoại, dữ liệu cơ bản.
2. Viết đặc tả (target, feature, model, cổng chấp nhận) **trước khi chạy**, lưu vào `research-log.md`.
3. Đánh giá trên dữ liệu phát sinh **sau 2026-12-04**. Không dùng validation/final v2 để thiết kế.
4. Luôn so với baseline tần suất nhãn theo mã và baseline momentum (phiên trước tăng → dự báo tăng).
5. Sau khi sửa `modules/ML/`, chạy agent `ml-leakage-reviewer`.

## Lệnh chạy

```bash
# Pha 1
python -m modules.ML.research.phase1.run_evaluation validation --output-dir models/phase1

# Pha 2: build dataset (ví dụ v2)
python -m modules.ML.research.dataset.run_build --universe VN30 --lookback-days 2920 \
    --validation-days 250 --final-test-days 250 --split-mode market_dates \
    --skip-short-history --output-dir models/phase2_v2      # thêm --target-horizon 5 cho bản 5 phiên

# Cổng train CV
python -m modules.ML.research.classifiers.run_train_cv_gate xgboost \
    --dataset models/phase2_v2/phase2_dataset.csv --output-dir models/phase2_v2_gate

# Pha 3 (mặc định đọc models/phase2_audited)
python -m modules.ML.research.classifiers.run_evaluation xgboost
python -m modules.ML.research.classifiers.run_analysis all --model xgboost
python -m modules.ML.research.classifiers.run_selection

# Pha 4
python -m modules.ML.research.policy.run_lock
python -m modules.ML.research.policy.run_ensemble
python -m modules.ML.research.policy.run_diagnostics
python -m modules.ML.research.policy.run_oof_diagnostics
```
