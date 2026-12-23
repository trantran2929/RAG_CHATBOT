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

## Kết quả (chạy 2026-12-22)

29 mã × ~244 phiên (2025-12-24 → 2026-12-18). Chi tiết: `models/new_info_eval/`.

| Quy tắc | Accuracy | p (một phía) | Mã > 50% | Đạt? |
|---|---:|---:|---:|---|
| `foreign_1d` | 50,7% | 0,13 | 62% | Không (p) |
| `foreign_5d` | 51,0% | 0,047 | 48% | Không (p, số mã) |
| `close_vs_vwap` | 47,9% | 1,00 | 31% | Không |
| `last30` | 50,4% | 0,26 | 48% | Không |
| **`atc_reversal`** | **52,6%** | 0,0001 | 72% | **Đạt** |
| `majority` (baseline) | 52,1% | | 66% | |

Ngưỡng p là 0,01. `atc_reversal` đạt cả 3 điều kiện.

**Mức độ thực tế** (đo thêm sau khi xem kết quả, không đổi quyết định):

- Trên đúng các phiên `atc_reversal` có đoán (82% số phiên; 18% phiên ATC không đổi giá), baseline
  hướng đa số đạt 51,7%, tức `atc_reversal` chỉ hơn khoảng 0,9 điểm.
- Làm theo quy tắc mỗi phiên lời trung bình 5,7 bps (t ≈ 2,45), nhỏ hơn nhiều phí khứ hồi 35 bps.
  Con số này còn giả định vào lệnh đúng giá ATC, trong khi tín hiệu chỉ biết sau khi ATC khớp; vào
  lệnh sớm nhất là giá mở cửa phiên sau. Một phần hiệu ứng có thể chỉ là giá ATC bật giữa giá mua/bán.
  Không giao dịch được.
- `close_vs_vwap` có accuracy 47,9%, nghĩa là chiều ngược lại đạt 52,1%. Chiều này không được định
  trước nên không dùng; nếu muốn thử phải ghi đặc tả mới và đo trên dữ liệu sau 2026-12-18.

**Áp dụng:** `forecast_gap` trả thêm `direction_hint` (ngược chiều phiên ATC của phiên gần nhất)
và `direction_hint_accuracy = 0,526`. Mean vẫn bằng 0, dải và `trade_signal` không đổi. Chatbot hiển
thị "Gợi ý hướng" kèm độ chính xác và cảnh báo trên.

Gợi ý chỉ bật cho 29 mã đã đo (HNX có phiên PLO, UPCoM không có ATC) và chỉ khi phiên dữ liệu gần
nhất đúng là phiên ngay trước phiên được dự báo.

Hạn chế: chỉ ~1 năm dữ liệu (giới hạn của CafeF và Vietcap); 52,6% là quy tắc tốt nhất trong 5,
đo trên chính năm đó, nên thực tế dễ thấp hơn. **Đo lại sau 2027-03-31** trên các phiên từ
2026-12-19 (lệnh ở trên với `--end` mới, chỉ tính phiên mới); nếu accuracy không còn cao hơn baseline
hướng đa số thì tắt gợi ý.
