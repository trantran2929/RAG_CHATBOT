# CLAUDE.md

Hướng dẫn cho Claude Code khi làm việc trong repo này. Trả lời người dùng bằng tiếng Việt.

## Dự án

Trợ lý tài chính cho thị trường chứng khoán Việt Nam: chatbot RAG (LangGraph) +
pipeline ML dự báo/tín hiệu giao dịch.

- `modules/agent/`: chatbot agent tool-calling (LangGraph ReAct) — luồng duy nhất,
  xem `AGENT.md`. Tool `search_news` dùng các bước RAG trong `modules/nodes/`
  (embedder → vector_db → retriever RRF → reranker) với `GlobalState` (`modules/core/state.py`).
- `modules/nodes/processor.py`: chuẩn hóa câu hỏi (dùng cho truy vấn tìm tin).
- `modules/api/`: công cụ gọi dữ liệu ngoài (giá cổ phiếu qua API Vietcap trong `vci_client.py`, tin tức,
  dự báo, thời gian, thời tiết).
- `modules/ingestion/`: crawl CafeF, tiền xử lý, nạp vào Qdrant (chạy trong Docker).
- `modules/ML/forecast/`: dự báo phiên kế tiếp (random walk + dải EWMA, dải trong phiên, hướng nến đầu phiên chiều), phần duy nhất chatbot dùng.
  `modules/ML/research/`: nghiên cứu tín hiệu Pha 1–4 (đã dừng). Tài liệu ở `docs/ml/`.
  Kết quả và config đã khóa nằm ở `models/`.
- `ui/app.py`: giao diện Streamlit (`python main.py`).
- `modules/server/app.py`: backend FastAPI cho frontend (`uvicorn modules.server.app:app`).
- `web/`: frontend Next.js + react-three-fiber (bản đồ VN30 3D), xem `web/README.md`.
- Hạ tầng: `docker compose up -d` (Redis, Qdrant, ingestion).

## Lệnh thường dùng

```bash
pip install -r requirements.txt
python -m pytest tests -q                 # toàn bộ test (unittest, chạy được bằng pytest)
python -m pytest tests/test_ml_pipeline.py -q
python main.py                            # chạy UI Streamlit
docker compose up -d                      # Redis + Qdrant + ingestion
```

## Quy tắc riêng của repo

- Không đọc, in ra hay commit `.env` và API key. Cấu hình qua biến môi trường
  (`os.getenv`) như code hiện có.
- Không sửa các file trong `models/` (`*.pkl`, `*.joblib`, `*_locked_*.json`) trừ khi
  được yêu cầu rõ ràng; đó là kết quả thí nghiệm đã khóa.
- Code ML phải không có look-ahead bias. Sau khi sửa `modules/ML/`, dùng agent
  `ml-leakage-reviewer` để rà soát.
- Ngày giờ theo múi `Asia/Ho_Chi_Minh`; dùng helper trong `modules/utils/time_utils.py`.
- Văn bản/ghi chú trong code có thể bằng tiếng Việt; giữ nguyên phong cách hiện có.
- Mỗi thay đổi hành vi cần có test trong `tests/`.

## Cách làm việc

(Dựa theo andrej-karpathy-skills, plugin này cũng đã được bật trong `.claude/settings.json`.)

1. **Nghĩ trước khi code**: nêu giả định; nếu yêu cầu có nhiều cách hiểu thì hỏi.
2. **Đơn giản trước**: viết ít code nhất giải quyết được vấn đề, không thêm tính năng
   hay lớp trừu tượng không được yêu cầu.
3. **Sửa đúng chỗ**: không refactor hay định dạng lại code không liên quan.
4. **Có tiêu chí kiểm chứng**: với việc nhiều bước, ghi kế hoạch ngắn kèm cách kiểm tra
   (thường là test) và chạy test trước khi báo xong.

## Công cụ Claude Code đã cài cho dự án

Khai báo trong `.claude/settings.json`. Lần đầu mở repo, Claude Code sẽ hỏi cài
các plugin này; đồng ý là xong.

| Plugin | Dùng để |
|---|---|
| superpowers | Brainstorm, lập kế hoạch, TDD, debug có hệ thống |
| andrej-karpathy-skills | Nguyên tắc code gọn, sửa đúng chỗ |
| planning-with-files | Lưu kế hoạch ra file (`task_plan.md`…) để không mất khi khởi động lại |
| python-development, llm-application-dev | Agent/skill cho Python và ứng dụng LLM/RAG/agent |
| qdrant-skills, redis-development | Best practice cho Qdrant và Redis mà dự án đang dùng |
| playwright | MCP điều khiển trình duyệt, để test giao diện Streamlit |
| github | MCP GitHub chính thức; cần biến môi trường `GITHUB_PERSONAL_ACCESS_TOKEN` |

Agent riêng của dự án: `.claude/agents/ml-leakage-reviewer.md`.
