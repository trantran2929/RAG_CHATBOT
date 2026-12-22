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

## Kết quả (chạy 2026-12-22)

Chi tiết: `models/direction_eval/` (`report.json`, `daily_scores.csv`, dự báo theo ngày và phiên chiều; `intraday_predictions.csv` 8,6 MB không commit, chạy lại lệnh để tạo).

**Sửa lỗi trước khi đo.** Lần chạy đầu cho thấy `_fit_autoreg_returns` lỗi
("No supported index is available") ở khoảng 95% lần gọi với nến phút, vì index thời gian không
đều (nghỉ trưa, phút không khớp lệnh). Production khi đó không dự báo được trong phiên. Đã sửa
bằng cách fit trên vị trí (như SARIMAX), rồi chạy lại toàn bộ phần B. Quy tắc không đổi.

### A. Hướng phiên kế tiếp — không quy tắc nào đạt

| Quy tắc | Accuracy | p (một phía) | Mã > 50% |
|---|---:|---:|---:|
| `sarimax` | 50,4% | 0,28 | 52% |
| `hist_mean` | 49,0% | 0,94 | 34% |
| `momentum_1d` | 49,6% | 0,75 | 45% |
| `reversal_1d` | 50,4% | 0,26 | 52% |
| `momentum_5d` | 50,0% | 0,53 | 38% |
| `market_1d` | 49,6% | 0,74 | 52% |
| `majority` (baseline) | 52,1% | — | 72% |

Ngưỡng p là 0,0083. Không quy tắc nào vượt 50% có ý nghĩa, cũng không thắng baseline đoán theo
hướng đa số. Chatbot giữ nguyên: không đoán hướng phiên kế tiếp.

### B. Trong phiên (nến 1 phút, 29 mã × 60 phiên, 70.538 điểm dự báo)

56% số phút giá không đổi; accuracy tính trên các phút có đổi giá.

| | Accuracy hướng | Mã > 50% |
|---|---:|---:|
| `autoreg` | 60,6% | 29/29 |
| `reversal` | **68,9%** | 29/29 |

| Dải 90% | Coverage | Interval score |
|---|---:|---:|
| `autoreg` | 86,2% | 0,00772 |
| `intraday_std` | 91,5% | **0,00743** |

AutoReg có RMSE kém hơn dự báo 0 (−2,8%). Theo quy tắc: hướng = `reversal`, dải = `intraday_std`.

**Phiên chiều** (1.740 ngày-mã): `reversal` 65,6% (27/29 mã), `autoreg` 59,5%. Không dải nào có
coverage trong 85–95% (`intraday_std` 81,4%, `autoreg` 75,8%); theo quy tắc lấy `intraday_std`
(interval score thấp hơn) và ghi rõ dải này hẹp hơn thực tế.

**Cách hiểu:** độ chính xác cao của `reversal` đến từ việc giá khớp nhảy qua lại giữa giá mua và
giá bán (bid-ask bounce), không phải xu hướng. Mỗi bước chỉ là một bước giá (σ ≈ 0,17%), nhỏ hơn
nhiều so với phí khứ hồi 0,35%, nên không giao dịch được.

### Kiểm tra bổ sung sau khi xem kết quả: dữ liệu trễ

Đánh giá chính giả định có ngay nến vừa đóng. Chatbot thì luôn trễ: dữ liệu phút được cache 60
giây, cộng độ trễ API và thời gian người dùng đọc. Đo lại `reversal` trên mọi phút có đổi giá
(`reversal_hits_by_lag`), 29 mã × 60 phiên:

| Thông tin trễ | Accuracy | Số phút |
|---|---:|---:|
| 0 nến (như đánh giá chính) | 69,0% | 154.873 |
| 1 nến | 50,0% | 154.870 |
| 2 nến | 50,0% | 154.865 |

Quy luật biến mất hoàn toàn sau 1 phút. Vì production không thể dùng điều kiện "0 nến trễ",
**chatbot không nêu hướng phút kế tiếp**, dù `reversal` qua quy tắc khóa trước. Đây là quyết định
sau khi xem kết quả, ghi rõ ở đây. Trong phiên, chatbot chỉ đưa dải 90% (`intraday_std`), tính trên
nến của hôm nay.

Phiên chiều không bị ảnh hưởng: dự báo đưa ra lúc nghỉ trưa, không có giao dịch xen giữa nến cuối
buổi sáng và nến đầu phiên chiều. Chatbot dùng `reversal` cho nến đầu phiên chiều **chỉ khi đang
nghỉ trưa** (đánh giá chỉ đo trường hợp đủ nến buổi sáng), kèm câu giải thích bid-ask bounce và
ghi dải chỉ chứa giá ~81% số lần. Trong phiên sáng, phần phiên chiều chỉ có dải, không có hướng.

Thêm ghi chú: 0,6% điểm dự báo cách nến trước hơn 1 phút (qua nghỉ trưa, hoặc nến ATC 14:45);
riêng nến ATC `reversal` chỉ đạt 57,8%.
