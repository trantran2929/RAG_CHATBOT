# Đoán hướng phiên kế tiếp bằng thông tin mới: khối ngoại và giá cuối phiên

Đặc tả ghi **trước khi chạy** (2026-12-22). Không đổi quy tắc sau khi xem kết quả.

Các lần thử trước chỉ dùng giá/khối lượng ngày và đều không đoán được hướng
([direction-intraday-eval.md](direction-intraday-eval.md), [research.md](research.md)).
Lần này dùng hai nguồn **chưa từng thử**:

- **Khối ngoại** theo ngày từ CafeF (`GDKhoiNgoai.ashx`): giá trị mua/bán ròng. CafeF chỉ trả
  khoảng 1 năm gần nhất.
- **Hành vi giá trong ngày** từ nến 1 phút Vietcap (khoảng 1 năm): VWAP, 30 phút cuối phiên
  liên tục, phiên ATC.

## Thiết lập

- Rổ: 29 mã VN30 như [forecast-eval.md](forecast-eval.md). Dữ liệu tới 2026-12-18.
- Nhãn: dấu return đóng cửa phiên `t` so với phiên `t-1`. Phiên đứng giá bị loại khi tính accuracy.
- Mọi thông tin của quy tắc lấy từ phiên `t-1` (công bố sau khi phiên `t-1` đóng cửa).
- Test: mọi phiên có đủ dữ liệu của cả hai nguồn (không có bước train; quy tắc không có tham số).

## Quy tắc (hướng định trước, kèm lý do)

| Tên | Dự báo cho phiên `t` | Lý do chọn hướng |
|---|---|---|
| `foreign_1d` | dấu giá trị mua ròng khối ngoại phiên `t-1` | dòng tiền ngoại thường kéo dài |
| `foreign_5d` | dấu tổng mua ròng 5 phiên `t-5..t-1` | như trên, ít nhiễu hơn |
| `close_vs_vwap` | dấu (giá đóng cửa − VWAP) phiên `t-1` | lực mua cuối ngày tiếp diễn |
| `last30` | dấu return 14:00→14:29 phiên `t-1` | quán tính cuối phiên |
| `atc_reversal` | **ngược** dấu return phiên ATC (14:29→đóng cửa) phiên `t-1` | áp lực giá tạm thời ở ATC thường hồi lại |

## Quy tắc chấp nhận (giống lần trước)

1. Kiểm định nhị thức một phía accuracy > 50% với p < 0,05 / 5.
2. Accuracy gộp cao hơn baseline `majority` (hướng đa số trong 250 phiên trước của mã đó;
   nếu chưa đủ thì dùng số phiên có được).
3. Accuracy > 50% ở ít nhất 60% số mã.

Nếu nhiều quy tắc đạt, chọn accuracy cao nhất. Nếu không quy tắc nào đạt, chatbot giữ nguyên.
Quy tắc đạt chỉ được hiển thị kèm accuracy đo được và cảnh báo; không phải khuyến nghị.

## Lệnh

```bash
python -m modules.ML.research.forecast_eval.run_new_info --end 2026-12-18 --output-dir models/new_info_eval
```

## Kết quả

(Điền sau khi chạy.)
