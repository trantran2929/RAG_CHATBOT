# Đưa sản phẩm lên mạng (deploy)

Mục tiêu: có một link công khai (HTTPS) để người khác mở được bản đồ VN30 và chatbot.
Hạ tầng miễn phí; chỉ LLM OpenAI tính tiền theo lượt dùng (vài USD là dùng được lâu).

```mermaid
flowchart LR
    U["Người dùng"] --> V["Vercel (miễn phí)<br/>web/ Next.js"]
    V -- "REST + SSE, HTTPS" --> B
    subgraph B["Máy chạy backend"]
        S["server :8080"] --> R[(Redis)]
        S --> Q[(Qdrant)]
        I["ingestion"] --> Q
    end
    S -- "LLM" --> G["OpenAI API<br/>gpt-4o-mini"]
    S -- "giá" --> VC["API Vietcap"]
```

| Phần | Chạy ở đâu | Chi phí |
|---|---|---|
| Frontend `web/` | Vercel, gói Hobby | 0đ (chỉ dùng cá nhân, phi thương mại) |
| LLM | OpenAI API, `gpt-4o-mini` | Trả trước, không có gói free. Khoảng $0.003 một câu hỏi, nạp $5 dùng được khoảng 1.500 câu. Thay bằng Gemini free nếu muốn 0đ (xem Bước 1) |
| Backend + Redis + Qdrant + ingestion | **Cách A**: máy Windows của bạn, mở ra Internet bằng Tailscale Funnel | 0đ, chỉ chạy khi máy bật |
| | **Cách B**: Oracle Cloud Always Free (ARM 2 nhân, 12GB RAM) + Caddy | 0đ, chạy 24/7; cần thẻ Visa/Master để xác minh |

Hai cách dùng chung frontend và LLM. Chuyển giữa A và B chỉ cần đổi `NEXT_PUBLIC_API_BASE`
trên Vercel rồi Redeploy.

> Mọi bước đăng ký tài khoản, nhập thẻ, tạo key đều do bạn tự làm. Không dán key vào chat,
> không commit `.env` hay `deploy/.env`.

---

## Bước 1. Lấy key OpenAI

1. Vào https://platform.openai.com, đăng nhập, mở **Settings → Billing** và nạp credit
   (thẻ Visa/Master). Gói ChatGPT Plus **không** bao gồm API, phải nạp riêng.
   Nên đặt **Usage limits** (giới hạn chi tiêu theo tháng) cho yên tâm.
2. Vào https://platform.openai.com/api-keys, bấm **Create new secret key** và chép key
   (chỉ hiện một lần).
3. Thử key ngay trong PowerShell (thay `<KEY>`):

   ```powershell
   $h = @{ Authorization = "Bearer <KEY>"; "Content-Type" = "application/json" }
   $b = '{"model":"gpt-4o-mini","messages":[{"role":"user","content":"Xin chào"}]}'
   Invoke-RestMethod https://api.openai.com/v1/chat/completions -Method Post -Headers $h -Body $b
   ```

   Thấy câu trả lời tiếng Việt là được.

Các biến cần đặt (trong `.env` cho cách A, `deploy/.env` cho cách B):

```
LLM_BASE_URL=https://api.openai.com/v1
LLM_MODEL_NAME=gpt-4o-mini
LLM_API_KEY=<key OpenAI>
ALERT_USE_LLM=0
```

- Dùng `gpt-4o-mini` ($0.15 / $0.60 mỗi 1M token vào/ra). Đừng chọn dòng `gpt-5*`: các model
  này không nhận `temperature` khác mặc định mà agent đang gửi, sẽ báo lỗi.
- `ALERT_USE_LLM=0` để chấm tin bằng điểm sentiment có sẵn, tiết kiệm credit; đặt `1` nếu muốn
  LLM viết lý do cho từng tin.
- Muốn 0đ: dùng Gemini API gói free (key tại https://aistudio.google.com/apikey, khoảng
  10 lượt/phút, Google có thể dùng nội dung gói free để cải thiện sản phẩm):
  `LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/`,
  `LLM_MODEL_NAME=gemini-3.8-flash`.
- Muốn quay lại vLLM trên máy GPU: đổi lại ba biến `LLM_*` như README gốc.

Tạo thêm một chuỗi ngẫu nhiên làm `API_KEY` cho backend:

```powershell
-join ((48..57)+(97..122) | Get-Random -Count 32 | % {[char]$_})
```

---

## Bước 2A. Chạy backend trên máy Windows + Tailscale Funnel

Giữ nguyên cách chạy đang dùng trong [README](../README.md#cài-đặt-và-chạy-windows)
(Docker cho Redis/Qdrant/ingestion, `uvicorn` cho backend), chỉ đổi `.env` và mở cổng ra
Internet. Không cần máy GPU thuê nữa.

1. Sửa `.env` ở thư mục gốc repo: đặt các biến LLM ở Bước 1, thêm

   ```
   API_KEY=<chuỗi ngẫu nhiên>
   CORS_ORIGINS=https://<tên-dự-án>.vercel.app,http://localhost:3000
   ```

   Tên Vercel chưa biết thì để tạm, quay lại sửa sau Bước 3.
2. Bật hạ tầng và backend như thường:

   ```powershell
   docker compose up -d
   uvicorn modules.server.app:app --port 8080 --env-file .env
   ```

3. Cài Tailscale cho Windows tại https://tailscale.com/download, đăng nhập (gói Personal miễn phí).
4. Bật HTTPS và Funnel cho tailnet: vào https://login.tailscale.com/admin/dns, bấm
   **Enable HTTPS**. Lần đầu chạy lệnh dưới, Tailscale sẽ in link để cấp quyền Funnel, mở link
   và bấm đồng ý.
5. Mở PowerShell **khác** và chạy:

   ```powershell
   tailscale funnel --bg 8080
   tailscale funnel status
   ```

   `status` in ra địa chỉ dạng `https://<tên-máy>.<tên-tailnet>.ts.net`. Đây là
   `NEXT_PUBLIC_API_BASE`. Địa chỉ này cố định, không đổi khi khởi động lại máy.
6. Kiểm tra từ điện thoại (tắt Wi-Fi nhà): mở `https://<tên-máy>.<tên-tailnet>.ts.net/health`,
   thấy `{"status":"ok"}` là được.

Tắt public: `tailscale funnel --bg 8080 off` (hoặc `tailscale funnel reset`).

Lưu ý: web trên Vercel luôn mở được, nhưng chỉ có dữ liệu khi máy bạn đang bật, Docker và
`uvicorn` đang chạy.

---

## Bước 2B. Chạy backend trên Oracle Cloud Always Free

Oracle Always Free cho 2 nhân ARM và 12GB RAM miễn phí lâu dài (giảm từ 4 nhân/24GB từ
6/2026). Máy đặt ở nước ngoài nên **phải kiểm tra Vietcap trước** (mục 4); Vietcap từng chặn IP
của Google Colab/Kaggle.

### 1. Tạo tài khoản và máy

1. Đăng ký tại https://www.oracle.com/cloud/free/ (cần thẻ Visa/Master để xác minh, không trừ
   tiền nếu chỉ dùng tài nguyên Always Free). Chọn Home Region **Singapore** cho gần Việt Nam.
2. **Compute → Instances → Create instance**:
   - Image: **Ubuntu 24.04**.
   - Shape: **Ampere → VM.Standard.A1.Flex**, 2 OCPU, 12GB memory.
   - Networking: để mặc định, chọn **Assign a public IPv4 address**.
   - SSH keys: **Generate a key pair** và tải private key về.
   - Boot volume: 50GB là đủ.

   Nếu báo *Out of capacity*, thử lại sau vài giờ hoặc đổi Availability Domain.
3. Mở cổng 80 và 443: vào **Networking → Virtual cloud networks → (VCN của máy) → Security
   Lists → Default Security List → Add Ingress Rules**, thêm hai rule Source CIDR `0.0.0.0/0`,
   TCP, Destination Port `80` và `443`.

### 2. SSH vào máy

Từ PowerShell trên Windows:

```powershell
ssh -i C:\đường\dẫn\ssh-key.key ubuntu@<IP-công-khai>
```

Các lệnh từ đây chạy trên máy Oracle.

### 3. Cài Docker, mở firewall, thêm swap

```bash
curl -fsSL https://get.docker.com | sudo sh
sudo usermod -aG docker ubuntu && newgrp docker

# Ảnh Ubuntu của Oracle chặn mọi cổng bằng iptables, phải mở 80/443 thêm lần nữa.
sudo iptables -I INPUT 6 -m state --state NEW -p tcp --dport 80 -j ACCEPT
sudo iptables -I INPUT 6 -m state --state NEW -p tcp --dport 443 -j ACCEPT
sudo netfilter-persistent save

# 4GB swap cho lúc nạp model.
sudo fallocate -l 4G /swapfile && sudo chmod 600 /swapfile
sudo mkswap /swapfile && sudo swapon /swapfile
echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
```

### 4. Kiểm tra Vietcap có chặn IP này không

```bash
curl -s -o /dev/null -w "%{http_code}\n" \
  -H "Referer: https://trading.vietcap.com.vn/" -H "Origin: https://trading.vietcap.com.vn" \
  -H "User-Agent: Mozilla/5.0" \
  "https://trading.vietcap.com.vn/api/price/symbols/getByGroup?group=VN30"
```

- `200`: dùng được, làm tiếp.
- `403` hoặc treo: Vietcap chặn IP này. Dừng ở đây và dùng cách A; bản đồ VN30 và giá sẽ
  không chạy được trên Oracle.

### 5. Lấy code và cấu hình

```bash
git clone https://github.com/trantran2929/rag_chatbot.git
cd rag_chatbot
cp deploy/.env.example deploy/.env
nano deploy/.env
```

Điền `LLM_API_KEY`, `HF_TOKEN`, `API_KEY`, `CORS_ORIGINS` và
`API_DOMAIN`. Không có domain riêng thì dùng sslip.io miễn phí: IP `1.2.3.4` thì
`API_DOMAIN=api.1-2-3-4.sslip.io`. Lưu bằng `Ctrl+O`, `Enter`, `Ctrl+X`.

### 6. Chạy

```bash
docker compose -f deploy/docker-compose.yml --profile caddy up -d --build
docker compose -f deploy/docker-compose.yml logs -f server
```

Lần đầu mất khoảng 15–30 phút: build image, tải bge-m3/reranker (khoảng 5GB) và crawl tin
3 ngày gần nhất trên CPU. Khi log server có `Application startup complete`, mở
`https://<API_DOMAIN>/health` phải thấy `{"status":"ok"}` (Caddy tự xin chứng chỉ HTTPS).

Cập nhật code sau này:

```bash
git pull && docker compose -f deploy/docker-compose.yml --profile caddy up -d --build
```

Hết RAM (log báo `Killed` hoặc máy rất chậm): đặt `RERANKER_ENABLED=0` trong `deploy/.env`
rồi chạy lại lệnh `up -d`. Tìm tin vẫn chạy bằng RRF, chỉ bỏ bước xếp lại.

### Chạy bản Docker này trên Windows (tùy chọn)

`deploy/docker-compose.yml` cũng chạy được trên Docker Desktop, tự bật lại khi mở máy và không
cần GPU. Cần cho WSL ít nhất 12GB RAM (file `%UserProfile%\.wslconfig`, dòng `memory=12GB` dưới
`[wsl2]`). Đặt `QDRANT_VOLUME=redis-stack_qdrant_data` trong `deploy/.env` để dùng lại tin đã nạp,
chạy `docker compose down` ở thư mục gốc trước để tránh trùng cổng, rồi:

```powershell
docker compose -f deploy/docker-compose.yml up -d --build
tailscale funnel --bg 8080
```

---

## Bước 3. Đưa frontend lên Vercel

1. Đăng nhập https://vercel.com bằng GitHub (gói Hobby miễn phí).
2. **Add New → Project**, chọn repo `rag_chatbot`, bấm **Import**.
3. Ở màn hình cấu hình:
   - **Root Directory**: bấm Edit, chọn `web`. Framework tự nhận là Next.js.
   - **Environment Variables**:
     - `NEXT_PUBLIC_API_BASE` = địa chỉ backend ở Bước 2, không có `/` ở cuối
       (vd. `https://<tên-máy>.<tên-tailnet>.ts.net` hoặc `https://api.1-2-3-4.sslip.io`).
     - `NEXT_PUBLIC_API_KEY` = đúng giá trị `API_KEY` của backend.
4. Bấm **Deploy**. Xong sẽ có domain dạng `https://<tên-dự-án>.vercel.app`.
5. Quay lại backend, đặt `CORS_ORIGINS=https://<tên-dự-án>.vercel.app` (cách A: trong `.env`,
   khởi động lại `uvicorn`; cách B: trong `deploy/.env`, chạy lại lệnh `up -d`).
   Muốn các link preview của Vercel cũng gọi được API thì đặt thêm
   `CORS_ORIGIN_REGEX=^https://<tên-dự-án>(-[a-z0-9-]+)?\.vercel\.app$`.

Biến `NEXT_PUBLIC_*` được nhúng lúc build, nên mỗi lần đổi phải vào **Deployments → ⋯ →
Redeploy**. `NEXT_PUBLIC_API_KEY` lộ ra trình duyệt, chỉ chặn được gọi ngẫu nhiên.

---

## Bước 4. Kiểm tra

Mở `https://<tên-dự-án>.vercel.app` bằng Chrome hoặc Edge:

- Chấm trạng thái ở góc trái xanh, khối VN30 hiện ra: kết nối `/live/stream` và Vietcap ổn.
- Bấm một mã, hỏi "tin gì về FPT?": chatbot trả lời và có nguồn CafeF.

| Triệu chứng | Nguyên nhân thường gặp |
|---|---|
| Console trình duyệt báo lỗi CORS | `CORS_ORIGINS` chưa có đúng domain Vercel, hoặc chưa khởi động lại backend |
| `401 Sai hoặc thiếu X-API-Key` | `NEXT_PUBLIC_API_KEY` khác `API_KEY`, hoặc chưa Redeploy Vercel |
| Chatbot báo lỗi 429 hoặc `insufficient_quota` | Hết credit OpenAI (nạp thêm) hoặc gọi quá nhanh; với Gemini free là hết hạn mức phút/ngày |
| Chatbot báo lỗi 401 từ LLM | `LLM_API_KEY` sai hoặc đã bị thu hồi |
| Bản đồ trống, chatbot vẫn trả lời | Vietcap chặn IP máy chủ (xem Bước 2B mục 4) |
| Không mở được `/health` | Cách A: Funnel chưa bật hoặc máy tắt. Cách B: chưa mở cổng 80/443 ở Security List hoặc iptables |
