# Bản đồ VN30 3D (Next.js)

Frontend hiển thị rổ VN30 dạng khối 3D:

- **Chiều cao**: giá trị giao dịch phiên gần nhất (giá × khối lượng), thang căn bậc hai.
- **Màu**: % thay đổi so với phiên trước (xanh tăng, đỏ giảm, vàng đứng giá, đậm dần tới ±4%).
- **Bấm vào mã**: panel bên phải có giá, biểu đồ 30 phiên và chatbot tóm tắt tin CafeF của mã đó.

Dữ liệu lấy từ backend FastAPI (`modules/server/app.py`):
`GET /market/vn30`, `GET /stocks/{mã}/history`, `POST /chat`. Bản đồ tự tải lại mỗi 60 giây.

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

- `app/page.tsx`: tải `/market/vn30`, giữ mã đang chọn.
- `components/Vn30Map.tsx`: cảnh react-three-fiber (khối, nhãn, xoay/zoom bằng chuột).
- `components/TickerPanel.tsx`: panel chi tiết + tóm tắt tin qua `/chat`.
- `lib/mapLayout.ts`: hàm thuần xếp lưới, chiều cao, màu (có test).
- `lib/api.ts`: gọi backend.
- `public/fonts/label-bold.ttf`: DejaVu Sans Bold (giấy phép DejaVu, dùng tự do), cắt còn ký tự ASCII cho nhãn 3D.
