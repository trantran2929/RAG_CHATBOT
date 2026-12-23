# Trợ lý tài chính cho chứng khoán Việt Nam

<p align="center">
  <b>Trợ lý hỏi đáp tự gọi công cụ + bản đồ VN30 3D trực tiếp, trả lời bằng tiếng Việt</b><br/>
  Xem thị trường · Hiểu vì sao giá chạy · Không bỏ lỡ tin
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-blue?style=flat-square"/>
  <img src="https://img.shields.io/badge/M%C3%B4%20h%C3%ACnh%20ng%C3%B4n%20ng%E1%BB%AF-Qwen2.5--7B--AWQ%20(vLLM)-orange?style=flat-square"/>
  <img src="https://img.shields.io/badge/CSDL%20vector-Qdrant-red?style=flat-square"/>
  <img src="https://img.shields.io/badge/Giao%20di%E1%BB%87n-Next.js%20%2B%20three.js-black?style=flat-square"/>
</p>

---

## Sản phẩm giúp gì

Nhà đầu tư thường phải mở nhiều trang cùng lúc: bảng giá, trang tin, rồi tự suy luận vì sao
một mã tăng hay giảm. Dự án gom ba việc đó về một màn hình và trả lời bằng tiếng Việt.

- **Nhìn nhanh thị trường**: bản đồ 3D rổ VN30 cho thấy ngay mã nào đang được giao dịch nhiều
  (chiều cao khối), mã nào tăng hay giảm (màu), cập nhật trực tiếp trong phiên.
- **Hiểu vì sao giá chạy**: khi một mã biến động mạnh, hệ thống tự nối diễn biến của mã với
  tin tức CafeF và các mã cùng ngành để giải thích, không cần tự đọc hàng chục bài.
- **Không bỏ lỡ tin**: khi có tin mới về mã bạn theo dõi, hệ thống báo ngay kèm mức tác động
  (tích cực/tiêu cực, mạnh/vừa/yếu) và một câu lý do.
- **Quản lý danh mục**: theo dõi lãi lỗ theo giá trực tiếp và cảnh báo khi danh mục dồn quá
  nhiều vào một mã hoặc một ngành.
- **Hỏi tự nhiên**: gõ hoặc nói câu hỏi tiếng Việt, ví dụ "giá FPT hôm nay?",
  "ngân hàng hôm nay sao?", "tin gì về HPG trong 2 ngày qua?". Câu trả lời được đọc thành tiếng.

### Ai nên dùng

- **Nhà đầu tư cá nhân (F0 đến bán chuyên)**: đối tượng chính. Không có thời gian hay công cụ
  như Bloomberg, cần hiểu thị trường nhanh nhưng không muốn bị "phím hàng".
- **Sinh viên, người mới học đầu tư**: dùng để học cách đọc thị trường và liên hệ tin với giá.
- **Môi giới chứng khoán**: dùng để tóm tắt nhanh diễn biến cho khách hàng.

> **Lưu ý quan trọng:** đây là công cụ giúp **hiểu thông tin**, không phải công cụ ra tín hiệu
> mua/bán. Phần nghiên cứu ML đã kiểm chứng là **chưa có lợi thế dự báo** (xem
> [docs/ml/research.md](docs/ml/research.md)), nên hệ thống không đưa ra khuyến nghị. Dự báo
> phiên kế tiếp chỉ để tham khảo.

---

## Giao diện

![Bản đồ VN30 trong phiên, kèm khung tin mới theo mã](docs/images/ban-do-vn30.png)

*Bản đồ VN30 lúc 9:02 sáng 23/12/2026, ảnh chụp từ bản chạy thật.*

- **Bản đồ 3D**: mỗi ô là một mã trong rổ VN30. Ô càng cao thì giá trị giao dịch trong phiên càng
  lớn. Màu ô theo % thay đổi: xanh tăng, đỏ giảm, vàng đứng giá. Tên mã và % nằm trên nóc ô.
  Kéo chuột để xoay, cuộn chuột để phóng to, bấm vào một ô để mở bảng chi tiết của mã đó.
- **Khung "Tin mới theo mã"** (góc trái dưới): hai loại mục.
  - Mục *Biến động mạnh*: giải thích tự động khi một mã tăng/giảm mạnh, so với cả rổ, các mã cùng
    ngành và tin liên quan.
  - Mục tin CafeF vừa nạp: các mã liên quan và mức tác động của tin (tích cực/tiêu cực, mạnh/vừa/yếu).
    Ô của mã có tin mới sẽ nhấp nháy trên bản đồ.
- **Ô hỏi đáp** (giữa dưới): gõ hoặc bấm micro để hỏi chatbot bằng tiếng Việt. Camera bay tới các mã
  được nhắc trong câu hỏi.
- **Danh mục của tôi**: nhập các mã đang nắm giữ để xem lãi/lỗ theo giá trực tiếp và cảnh báo tập trung.

![Thẻ đường giá trong phiên khi rê chuột vào ô](docs/images/dong-chay-gia.png)

*Thẻ đường giá trong phiên khi rê chuột vào một ô. Ảnh dùng dữ liệu minh họa, không phải giá thật.*

- **Dòng chạy**: bản đồ không vẽ đường trên ô cho gọn; rê chuột hoặc bấm vào một ô thì hiện thẻ đường
  giá trong phiên (mỗi 5 phút) phía trên ô, luôn quay về phía người xem. Đường xanh khi giá đang trên
  giá tham chiếu, đỏ khi dưới, vạch đứt là giá tham chiếu. Trong giờ giao dịch đường chạy tiếp theo
  giá khớp mới; trước giờ mở cửa là đường của phiên gần nhất.

<img src="docs/images/bang-chi-tiet.png" alt="Bảng chi tiết của một mã" width="340">

*Bảng chi tiết khi bấm vào ACB. Ảnh dùng dữ liệu minh họa.*

- **Bảng chi tiết** (bên phải): giá, % thay đổi, giá trị giao dịch; biểu đồ *Trong phiên* và
  *30 phiên gần nhất*; nút *Hỏi vì sao … tăng/giảm*; tóm tắt tin CafeF do chatbot viết kèm nguồn;
  nút *Theo dõi* để nhận cảnh báo tin mới của mã.

---

## Kiến trúc

```mermaid
flowchart LR
    subgraph Browser["Trình duyệt (Chrome/Edge)"]
        W["web/ Next.js + react-three-fiber<br/>bản đồ VN30 3D, giọng nói"]
    end

    subgraph Local["Máy chạy dự án (Windows)"]
        S["modules/server<br/>FastAPI :8080"]
        A["modules/agent<br/>trợ lý LangGraph"]
        R[(Redis)]
        Q[(Qdrant)]
        I["nạp tin (Docker)<br/>thu thập CafeF 15 phút/lần"]
    end

    subgraph GPU["Máy GPU thuê"]
        V["vLLM :8000<br/>Qwen2.5-7B-Instruct-AWQ"]
    end

    W -- "REST + luồng SSE /live/stream" --> S
    S --> A
    A -- "đường hầm SSH localhost:8000" --> V
    A -- "search_news (bge-m3 + BM25 → RRF → xếp hạng lại)" --> Q
    A -- "giá, lịch sử, chỉ số" --> VC[API Vietcap]
    S --> R
    I --> Q
```

| Thành phần | Thư mục | Ghi chú |
|---|---|---|
| Trợ lý tự gọi công cụ | `modules/agent/` | Mô hình ngôn ngữ tự chọn trong 10 công cụ (tìm tin, giá, lịch sử, thị trường, dự báo, thời tiết, thời gian). Chi tiết: [AGENT.md](AGENT.md) |
| Tìm tin (RAG) | `modules/nodes/` | Vector ngữ nghĩa `BAAI/bge-m3` kết hợp từ khóa BM25 trong Qdrant, gộp bằng RRF, xếp hạng lại bằng `BAAI/bge-reranker-v2-m3` |
| Dữ liệu giá | `modules/api/vci_client.py`, `stock_api.py` | Gọi trực tiếp API Vietcap (thay cho thư viện vnstock) |
| Máy chủ backend | `modules/server/` | FastAPI: hỏi đáp, giá, VN30, luồng trực tiếp (SSE), cảnh báo tin, giải thích biến động, danh mục |
| Giao diện web | `web/` | Bản đồ VN30 3D, panel mã, khung tin, danh mục ảo, hỏi bằng giọng nói. Chi tiết: [web/README.md](web/README.md) |
| Nạp tin | `modules/ingestion/` | Thu thập tin CafeF, tiền xử lý, chống trùng, nạp vào Qdrant; chạy trong Docker. Chi tiết: [docs/ingestion.md](docs/ingestion.md) |
| Dự báo ML | `modules/ML/forecast/` | Dự báo phiên kế tiếp (dải giá 90% theo biến động EWMA) và trong phiên (dải 1 phút, hướng nến đầu phiên chiều), là phần ML duy nhất chatbot dùng |
| Nghiên cứu ML | `modules/ML/research/` | Nghiên cứu tín hiệu giao dịch Pha 1–4, **đã dừng**. Kết quả khóa trong `models/`. Chi tiết: [docs/ml/](docs/ml/README.md) |
| Triển khai | `deploy/` | Docker Compose, Caddy và cấu hình mẫu để đưa sản phẩm lên mạng. Chi tiết: [deploy/README.md](deploy/README.md) |
| Giao diện cũ | `ui/app.py` | Giao diện Streamlit đơn giản (`python main.py`) |

---

## Cài đặt và chạy (Windows)

Cần chuẩn bị:

- Python 3.10+, Node.js 20+ và Git.
- [Docker Desktop](https://www.docker.com/products/docker-desktop/) (bật WSL 2).
- Một máy GPU thuê (vd. RTX 3060 12GB trở lên) truy cập được qua SSH, để chạy vLLM.
- Chrome hoặc Edge nếu muốn hỏi bằng giọng nói.

Các lệnh dưới đây chạy trong PowerShell ở thư mục gốc repo, trừ khi ghi khác.

### 1. Chạy vLLM trên máy GPU

SSH vào máy GPU rồi chạy:

```bash
pip install vllm
export VLLM_USE_FLASHINFER_SAMPLER=0
vllm serve Qwen/Qwen2.5-7B-Instruct-AWQ \
  --enable-auto-tool-choice --tool-call-parser hermes \
  --max-model-len 8192 --gpu-memory-utilization 0.90
```

- `--enable-auto-tool-choice --tool-call-parser hermes` là **bắt buộc**: thiếu thì vLLM không
  trả `tool_calls` và trợ lý không gọi được công cụ.
- `VLLM_USE_FLASHINFER_SAMPLER=0` tắt bộ lấy mẫu FlashInfer, tránh lỗi khi khởi động trên một số
  máy GPU thuê.

Giải thích cấu hình và giới hạn độ dài ngữ cảnh: [AGENT.md](AGENT.md#chạy-vllm-cấu-hình-đang-dùng).

### 2. Mở đường hầm SSH từ máy Windows

Mở một cửa sổ PowerShell riêng và để nguyên:

```powershell
ssh -N -L 8000:localhost:8000 <user>@<máy-gpu>     # thêm -p <cổng> nếu nhà cung cấp cho cổng SSH riêng
```

Kiểm tra: `curl.exe http://localhost:8000/v1/models` phải trả về tên mô hình.

### 3. Cài Python và tạo `.env`

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128   # hoặc bản CPU nếu máy không có GPU NVIDIA
pip install -r requirements.txt
copy .env.example .env
```

Mở `.env` và điền giá trị. Các biến chính:

| Biến | Giá trị |
|---|---|
| `LLM_BASE_URL` | `http://localhost:8000/v1` (qua đường hầm SSH) |
| `LLM_MODEL_NAME` | Phải trùng tên mô hình đang chạy trên vLLM, mặc định `Qwen/Qwen2.5-7B-Instruct-AWQ` |
| `LLM_API_KEY` | `dummy` nếu vLLM không đặt `--api-key` |
| `HF_TOKEN` | Mã truy cập Hugging Face để tải bge-m3 và mô hình xếp hạng lại |
| `OPENWEATHER_API_KEY` | Tùy chọn, cho câu hỏi thời tiết |

Danh sách đầy đủ có chú thích nằm trong [.env.example](.env.example). Không đưa file `.env` lên Git.

### 4. Bật Redis, Qdrant và dịch vụ nạp tin

```powershell
docker compose up -d
docker compose logs -f ingestion      # xem chu kỳ thu thập đầu tiên
```

Service `ingestion` dùng GPU (`gpus: all`), cần driver NVIDIA và Docker Desktop chạy trên WSL 2.
Nếu máy không có GPU, chỉ bật hạ tầng bằng `docker compose up -d redis qdrant`; khi đó chưa có
tin mới được nạp tự động.

Kiểm tra số tin trong Qdrant:

```powershell
(Invoke-RestMethod http://localhost:6333/collections/cafef_articles).result.points_count
```

Lịch thu thập tin, cách chạy tay một chu kỳ và xử lý sự cố: [docs/ingestion.md](docs/ingestion.md).

### 5. Tạo lại collection khi đổi mô hình nhúng

Chỉ cần khi Qdrant đang chứa dữ liệu nhúng bằng mô hình cũ (vd. nâng cấp từ MiniLM lên bge-m3)
hoặc sau khi đổi `EMBEDDING_MODEL`:

```powershell
python -m modules.ingestion.reindex --yes
```

Lệnh tự sao lưu dữ liệu ra file JSON, xóa collection cũ và nhúng lại. Nếu lỗi giữa chừng, chạy lại
bằng `python -m modules.ingestion.reindex --from-backup reindex_backup.json --yes`.

### 6. Chạy máy chủ backend

```powershell
uvicorn modules.server.app:app --port 8080 --env-file .env
```

Tài liệu API tương tác ở http://localhost:8080/docs.

### 7. Chạy giao diện web

Mở cửa sổ PowerShell khác:

```powershell
cd web
copy .env.example .env.local
npm install
npm run dev
```

Mở http://localhost:3000 bằng **Chrome hoặc Edge**.

- **Micro**: lần đầu bấm 🎤, trình duyệt sẽ hỏi quyền dùng micro. Nhận giọng nói dùng Web Speech
  API nên Firefox chỉ có ô gõ.
- **Giọng đọc tiếng Việt**: Windows cần cài gói giọng tiếng Việt tại
  Cài đặt (Settings) → Thời gian và ngôn ngữ (Time & language) → Giọng nói (Speech) → Thêm giọng (Add voices) → Tiếng Việt, rồi khởi động lại trình duyệt.

### Giao diện Streamlit (tùy chọn)

```powershell
python main.py
```

---

## API của máy chủ backend

| Đường dẫn | Mô tả |
|---|---|
| `GET /health` | Kiểm tra máy chủ còn chạy |
| `POST /chat` | `{message, session_id?, history?}` → `{session_id, answer, mode, sources, tool_calls}`; lịch sử lưu trong Redis theo `session_id` |
| `DELETE /chat/{session_id}` | Xóa lịch sử phiên |
| `GET /stocks/{symbol}/quote` | Giá hiện tại |
| `GET /stocks/{symbol}/history?days=30` | Lịch sử giá |
| `GET /stocks/{symbol}/forecast` | Dự báo phiên kế tiếp (tham khảo) |
| `GET /stocks/{symbol}/explain-move` | Giải thích vì sao mã biến động |
| `GET /market/indices?codes=VNINDEX,VN30,HNX,UPCOM` | Các chỉ số thị trường |
| `GET /market/vn30` | Dữ liệu rổ VN30 cho bản đồ 3D |
| `GET /market/vn30/intraday` | Đường giá trong phiên của từng mã VN30 (mỗi 5 phút) |
| `GET /live/stream` | Luồng SSE: sự kiện `vn30`, `alert`, `move`, `status` |
| `GET /news/alerts` | Cảnh báo tin gần đây theo mã |
| `POST /portfolio/analyze` | Lãi lỗ, tỷ trọng và cảnh báo tập trung của danh mục |

Bảo mật: đặt `API_KEY` để bắt buộc gửi tiêu đề HTTP `X-API-Key`; thêm tên miền của giao diện web vào `CORS_ORIGINS`.
Khi đưa giao diện web lên Vercel, máy chủ backend cùng Qdrant, Redis và mô hình nhúng (embedding) vẫn chạy trên
máy riêng và cần địa chỉ HTTPS công khai (xem mục [Đưa sản phẩm lên mạng](#đưa-sản-phẩm-lên-mạng)).

---

## Đưa sản phẩm lên mạng

Để người khác mở được bản đồ VN30 và chatbot qua một đường link công khai:

- Giao diện `web/` chạy trên Vercel (gói miễn phí).
- Mô hình ngôn ngữ dùng OpenAI API (`gpt-4o-mini`, trả theo lượt) thay cho vLLM; chỉ cần đổi
  `LLM_BASE_URL`, `LLM_MODEL_NAME`, `LLM_API_KEY`.
- Máy chủ backend, Redis, Qdrant và dịch vụ nạp tin chạy bằng `deploy/docker-compose.yml`, theo
  một trong hai cách: máy Windows của bạn mở ra Internet bằng Tailscale Funnel, hoặc máy Oracle Cloud
  Always Free có Caddy cấp HTTPS.

Hướng dẫn từng bước: [deploy/README.md](deploy/README.md).

---

## Kiểm thử

```powershell
python -m pytest tests -q        # test Python; phần trợ lý dùng mô hình giả, không cần vLLM/Qdrant/Redis
cd web; npm test                 # test các hàm thuần của giao diện web
```

---

## Tài liệu khác

- [AGENT.md](AGENT.md): kiến trúc trợ lý, danh sách công cụ, cấu hình vLLM.
- [web/README.md](web/README.md): tính năng và cấu trúc giao diện web.
- [docs/ingestion.md](docs/ingestion.md): thu thập tin CafeF và nạp vào Qdrant.
- [deploy/README.md](deploy/README.md): đưa sản phẩm lên mạng (Vercel, OpenAI API, Tailscale Funnel hoặc Oracle Cloud).
- [docs/ml/README.md](docs/ml/README.md): phần ML (dự báo đang dùng và nghiên cứu đã dừng).
- [CLAUDE.md](CLAUDE.md): quy tắc làm việc trong repo.
