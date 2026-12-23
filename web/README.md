# Bản đồ VN30 3D (Next.js)

Frontend hiển thị rổ VN30 dạng khối 3D:

- **Chiều cao**: giá trị giao dịch phiên gần nhất (giá × khối lượng), thang căn bậc hai.
- **Màu**: % thay đổi so với phiên trước (xanh tăng, đỏ giảm, vàng đứng giá, đậm dần tới ±4%).
- **Dòng chạy**: rê chuột hoặc bấm vào ô để hiện thẻ đường giá trong phiên (mỗi 5 phút) phía trên ô,
  bảng chi tiết bên phải cũng vẽ đường này; vạch đứt là giá
  tham chiếu, chấm cuối là giá mới nhất. Đường tải lại mỗi phút và nối thêm giá khớp từ luồng
  trực tiếp; trước giờ mở cửa là đường của phiên gần nhất. Tên mã và % nằm phẳng trên nóc ô.
- **Bấm vào mã**: panel bên phải có giá, biểu đồ 30 phiên và chatbot tóm tắt tin CafeF của mã đó.

- **Trực tiếp**: bản đồ nhận cập nhật qua Server-Sent Events (`GET /live/stream`), khối
  tự cao/thấp và đổi màu theo giá khớp trong phiên (khoảng 15 giây một lần trong giờ giao dịch,
  5 phút ngoài giờ). Chấm xanh ở góc trái là trạng thái kết nối.
- **Cảnh báo tin**: khi ingestion nạp bài CafeF mới nhắc tới một mã, backend chấm mức tác động
  (tích cực/tiêu cực, mạnh/vừa/yếu, kèm một câu lý do) bằng LLM, nếu LLM tắt thì dùng điểm
  sentiment đã lưu. Tin hiện ở khung "Tin mới theo mã", ô của mã đó phát sáng nhấp nháy 10 phút.
  Bấm "☆ Theo dõi" trong panel để chỉ nhận thông báo của các mã mình chọn (lưu trong trình duyệt),
  và "Bật thông báo trên máy" để nhận thông báo hệ thống. Đây là đánh giá nội dung tin,
  không phải khuyến nghị mua/bán.

- **Vì sao biến động?**: khi một mã VN30 vượt ±3% (`MOVE_ALERT_PCT`) trong phiên, backend gom
  diễn biến rổ VN30, các mã cùng ngành và tin CafeF 48 giờ gần nhất, rồi nhờ LLM viết 2–3 câu
  về các yếu tố có thể liên quan (LLM tắt thì dùng đoạn văn dựng từ số liệu). Giải thích hiện
  trong khung tin và trong panel; panel cũng có nút hỏi cho bất kỳ mã nào. Chưa có dữ liệu khối ngoại.

- **Danh mục của tôi**: nhập mã, số lượng, giá vốn (vd `46,8` nghìn hoặc `46.800` đồng). Danh mục
  lưu trong trình duyệt; backend chỉ tính lãi/lỗ trong phiên và so với vốn, tỷ trọng, cảnh báo tập
  trung (một mã > 30%, một ngành > 50%, ít hơn 3 mã) theo giá trực tiếp, và LLM viết tóm tắt phiên
  khi bấm nút. Không phải khuyến nghị mua/bán hay cơ cấu danh mục.

- **Hỏi bằng giọng nói**: bấm 🎤 ở thanh dưới cùng và hỏi tiếng Việt, vd "ngân hàng hôm nay sao?".
  Câu hỏi nhắc tới mã hoặc ngành thì camera bay tới nhóm đó và các ô sáng lên; câu trả lời của chatbot
  hiện ra và được đọc bằng giọng tiếng Việt (tắt bằng nút 🔊). Nhận giọng nói dùng Web Speech API,
  chạy trên Chrome/Edge (âm thanh được trình duyệt gửi tới dịch vụ nhận dạng của Google/Microsoft);
  Firefox chỉ có ô gõ. Giọng đọc cần máy có giọng tiếng Việt (Windows: Settings → Time & language → Speech).

Dữ liệu lấy từ backend FastAPI (`modules/server/app.py`): `GET /market/vn30`, `GET /market/vn30/intraday`,
`GET /live/stream` (SSE: sự kiện `vn30`, `alert`, `move`, `status`), `GET /news/alerts`,
`GET /stocks/{mã}/explain-move`, `POST /portfolio/analyze`,
`GET /stocks/{mã}/history`, `POST /chat`.

## Chạy local (Windows/macOS/Linux)

```bash
# 1) Backend, ở thư mục gốc repo (cần mạng tới Vietcap, Qdrant, LLM như chatbot)
uvicorn modules.server.app:app --port 8080

# 2) Frontend
cd web
copy .env.example .env.local      # macOS/Linux: cp .env.example .env.local
npm install
npm run dev                       # http://localhost:3000
npm test                          # test hàm xếp lưới/màu/chiều cao
```

Backend mặc định cho phép CORS từ `http://localhost:3000`. Khi deploy lên Vercel, đặt
`CORS_ORIGINS` ở backend gồm domain Vercel, và `NEXT_PUBLIC_API_BASE` trên Vercel trỏ tới backend.

Lưu ý: `NEXT_PUBLIC_API_KEY` được nhúng vào JavaScript phía trình duyệt nên ai mở trang
cũng đọc được. Nó chỉ chặn được gọi ngẫu nhiên, không phải bảo mật thật.

## Cấu trúc

- `app/page.tsx`: tải `/market/vn30`, mở luồng `/live/stream`, giữ mã đang chọn và danh sách theo dõi.
- `components/Vn30Map.tsx`: cảnh react-three-fiber (khối, nhãn, xoay/zoom bằng chuột).
- `components/TickerPanel.tsx`: panel chi tiết + tóm tắt tin qua `/chat`.
- `lib/mapLayout.ts`: hàm thuần xếp lưới, chiều cao, màu (có test).
- `lib/api.ts`: gọi backend.
- `lib/intraday.ts`: hàm thuần cho dòng chạy (nối giá trực tiếp, tọa độ đường, màu), có test.
- `lib/live.ts`: hàm thuần cho cảnh báo (gộp, lọc theo mã theo dõi, ô nhấp nháy), có test.
- `components/AlertFeed.tsx`: khung tin mới theo mã.
- `components/PortfolioPanel.tsx`, `lib/portfolio.ts`: danh mục ảo (hàm thuần có test).
- `components/VoiceBar.tsx`, `lib/voice.ts`: hỏi đáp giọng nói, nhận ra mã/ngành, điểm bay camera (có test).
- `public/fonts/label-bold.ttf`: DejaVu Sans Bold (giấy phép DejaVu, dùng tự do), cắt còn ký tự ASCII cho nhãn 3D.
