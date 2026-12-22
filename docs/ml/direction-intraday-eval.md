# Đánh giá đoán hướng phiên kế tiếp và dự báo trong phiên

Đặc tả ghi **trước khi chạy** (2026-12-22). Không đổi quy tắc sau khi xem kết quả.

> Lưu ý: nghiên cứu Pha 1–4 đã dừng hướng đoán tín hiệu trên cùng loại dữ liệu
> ([research.md](research.md)). Trân yêu cầu thử lại phần đoán hướng; để hạn chế
> overfitting, chỉ thử một số quy tắc đơn giản định trước, có hiệu chỉnh kiểm định nhiều lần,
> không tinh chỉnh tham số.

## A. Đoán hướng phiên kế tiếp

- Dữ liệu và cửa sổ test giống [forecast-eval.md](forecast-eval.md): VN30 (bỏ mã thiếu lịch sử),
  giá Vietcap tới 2026-12-18, 250 phiên test cuối mỗi mã. Phiên `t` chỉ dùng dữ liệu tới `t-1`.
- Ứng viên (dấu của dự báo; 0 nghĩa là không đoán):

| Tên | Quy tắc |
|---|---|
| `sarimax` | Dấu dự báo SARIMAX (lấy từ `models/forecast_eval/predictions.csv`) |
| `hist_mean` | Dấu trung bình return trong cửa sổ train 365 ngày |
| `momentum_1d` | Dấu return phiên `t-1` |
| `reversal_1d` | Ngược dấu return phiên `t-1` |
| `momentum_5d` | Dấu tổng return 5 phiên `t-5..t-1` |
| `market_1d` | Dấu return VNINDEX phiên `t-1` |

- Metric: accuracy trên các phiên giá có đổi và quy tắc có đoán; so với baseline
  `majority` (luôn đoán hướng chiếm đa số trong cửa sổ train của mã đó).
- **Quy tắc chấp nhận** (tất cả phải đạt):
  1. Kiểm định nhị thức một phía accuracy > 50% với p < 0,05 / 6 (Bonferroni cho 6 ứng viên).
  2. Accuracy gộp cao hơn `majority`.
  3. Accuracy > 50% ở ít nhất 60% số mã.
- Nếu nhiều quy tắc đạt, chọn accuracy gộp cao nhất. Nếu không quy tắc nào đạt, chatbot giữ
  nguyên: không đoán hướng phiên kế tiếp.

## B. Dự báo trong phiên (AutoReg)

Production (`predict_next_step_in_session`): AutoReg (lags = min(5, n/8), trend `ct`) fit trên
log-return nến 1 phút **của hôm nay** tới hiện tại (cần ≥ 13 nến), dự báo return phút kế tiếp,
dải ±1,645·σ residual.

- Dữ liệu: nến 1 phút Vietcap, 60 phiên giao dịch gần nhất tới 2026-12-18, cùng rổ VN30.
- Điểm dự báo: mỗi 5 phút từ nến thứ 13 của ngày tới hết phiên (giảm khối lượng tính toán;
  định trước, không chọn theo kết quả). Chỉ dùng nến tới thời điểm dự báo.
- Ứng viên:
  - `autoreg`: như production.
  - `zero`: return phút kế tiếp = 0.
  - `reversal`: ngược dấu return 1 phút gần nhất khác 0 trong ngày (đoán hướng, mean dùng 0).
- Metric: RMSE so với `zero`; accuracy hướng trên các phút giá có đổi; coverage dải 90% của
  `autoreg` và của dải ±1,645·σ return 1 phút trong ngày tới hiện tại (`intraday_std`).
- **Quy tắc**: một cách đoán hướng (`autoreg` hoặc `reversal`) chỉ được dùng khi đạt điều kiện 1
  và 3 ở mục A, với baseline 50% và ngưỡng p < 0,05 / 2. Nếu không, chatbot không nêu hướng
  bước kế tiếp. Dải: giữ phương pháp có interval score thấp hơn trong số có coverage 85–95%.

Phiên chiều (`predict_next_session` lúc nghỉ trưa) dùng cùng AutoReg trên nến buổi sáng để dự
báo nến đầu phiên chiều; đo riêng với cùng metric (một dự báo mỗi ngày).

## Kết quả

(Điền sau khi chạy.)
