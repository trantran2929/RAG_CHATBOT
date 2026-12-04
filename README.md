# 🚀 AI Financial Assistant & Stock Forecasting System

<p align="center">
  <b>AI-Powered Financial Assistant Combining RAG + Machine Learning + LLM</b><br/>
  Analyze • Answer • Forecast the Vietnamese Stock Market
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-blue?style=flat-square"/>
  <img src="https://img.shields.io/badge/LLM-Qwen2.5-orange?style=flat-square"/>
  <img src="https://img.shields.io/badge/VectorDB-Qdrant-red?style=flat-square"/>
  <img src="https://img.shields.io/badge/RAG-Hybrid-green?style=flat-square"/>
  <img src="https://img.shields.io/badge/Status-Active-success?style=flat-square"/>
</p>

---

## 📌 Overview

This project is an **AI Financial Assistant** designed to:

- 🧠 Understand financial questions in Vietnamese
- 🔎 Retrieve relevant information from real-world data using Retrieval-Augmented Generation (RAG)
- 📰 Analyze financial news and market sentiment
- 📈 Forecast stock prices using Machine Learning models
- 🤖 Generate intelligent, context-aware responses with a Large Language Model (LLM)

👉 Goal: Build an **advanced AI assistant specialized in the Vietnamese stock market**.

---

## ✨ Demo Use Cases

```text
• What is the current price of FPT stock?
• What are today's major VN-Index news highlights?
• Should I buy HPG stock?
• Forecast VCB's next trading session.
```
## 🧠 Kiến trúc hệ thống
```mermaid
flowchart TD
    A[User Query] --> B[Agent - Qwen2.5 7B qua vLLM]
    B -->|tool_calls| T
    T --> B
    B -->|câu trả lời| R[Response]

    subgraph T[Tools]
        T1[search_news: Embedder → Qdrant dense+sparse → RRF → Reranker]
        T2[get_today_news: CafeF]
        T3[giá / lịch sử / thị trường: vnstock]
        T4[forecast_stock: mô hình ML]
        T5[thời tiết, thời gian]
    end
```

LLM tự quyết định gọi công cụ nào, gọi mấy lần, rồi tổng hợp câu trả lời. Pipeline
cố định cũ (processor → router theo luật → prompt builder) đã được bỏ. Chi tiết: [AGENT.md](AGENT.md).

## 🔥 Key Features

### 🧠 1. Semantic Understanding & Intent Detection

- Automatically identifies:
  - Stock symbols (VCB, FPT, HPG, etc.)
  - User intent (price inquiry, news, forecast, etc.)
- Supports natural Vietnamese language queries
- Normalizes and preprocesses user input before entering the AI pipeline

---

### 🔍 2. Hybrid Search (Advanced RAG)

Combines multiple retrieval techniques:

- Dense Embeddings (Semantic Search) — `BAAI/bge-m3`, đa ngôn ngữ, hiểu tiếng Việt
- BM25 (Keyword Search) — sparse vector hash token, Qdrant tự tính IDF
- Reciprocal Rank Fusion (RRF)
- Cross-Encoder Reranking — `BAAI/bge-reranker-v2-m3`

Đổi model embedding (biến `EMBEDDING_MODEL`) thì phải tạo lại collection:
`python -m modules.ingestion.reindex --yes` (tự sao lưu và embed lại dữ liệu đang có).
Lịch crawl CafeF và cách nạp dữ liệu: xem [docs/ingestion.md](docs/ingestion.md).

Bản đồ VN30 3D (Next.js, bấm mã để tóm tắt tin): xem [web/README.md](web/README.md).

👉 This hybrid approach significantly improves retrieval accuracy compared to using a single retrieval method.

---

### 📰 3. Financial Data Pipeline

- Crawls financial news from CafeF
- Cleans and normalizes raw text
- Splits documents into optimized chunks for retrieval
- Extracts structured information, including:
  - Stock symbols
  - Market indices (VN-Index, VN30, etc.)
  - Sentiment (Positive / Negative / Neutral)

---

### 🤖 4. LLM Integration

- Model: **Qwen2.5-7B-Instruct-AWQ (vLLM, tool-calling)**, đổi bằng biến `LLM_MODEL_NAME`
- Generates responses grounded in retrieved context
- Produces answers that are:
  - Natural
  - Concise
  - Easy to understand
---

### 📈 5. Stock Price Forecasting (Machine Learning)

Model: **SARIMAX (Time Series Forecasting)**

Uses multiple data sources:
  - Historical stock prices
  - News sentiment
  - Market indices

👉 Predicts:
- Next trading session's closing price
- Upward or downward trend
- Prediction confidence

Kết quả chỉ để tham khảo. Cấu trúc code, biến môi trường và kết quả nghiên cứu tín hiệu
giao dịch (đã dừng): xem [docs/ml/](docs/ml/README.md).

---

### ⚡ 6. Intelligent Caching

- Redis for real-time caching
- Local file storage as a fallback
- Stores conversation history
- Reduces latency and LLM inference costs

---

### 🔄 7. Automated Data Pipeline

- Periodically crawls new financial data
- Removes duplicate records
- Continuously updates the Vector Database
- Ensures knowledge remains fresh and up to date

---

## 🏗️ Tech Stack

### 🤖 AI / NLP

- Sentence Transformers (bge-m3)  
- BM25 sparse vector (Qdrant IDF)  
- Cross-Encoder bge-reranker-v2-m3 (reranking)  
- Qwen2.5-7B-Instruct-AWQ (vLLM)  

---

### 📊 Machine Learning

- SARIMAX (statsmodels)  
- Pandas  
- NumPy  

---

### 🗄️ Data

- Qdrant (Vector Database)  
- Redis (Caching)  

---

### 🌐 Data Sources

- CafeF (Financial News)  
- VNStock API  

---

### ⚙️ Backend

- Python  
- LangGraph (vòng lặp agent tool-calling)

## Kiến trúc Agent

Chatbot chạy bằng **agent**: LLM tự gọi các công cụ (tìm tin, giá cổ phiếu,
dự báo ML, thời tiết, thời gian). Chi tiết, cấu hình và cách bật tool-calling trên vLLM: xem [AGENT.md](AGENT.md).

## Backend HTTP API

Backend FastAPI cho frontend (vd. Next.js trên Vercel):

```bash
uvicorn modules.server.app:app --host 0.0.0.0 --port 8080
# tài liệu tương tác: http://localhost:8080/docs
```

| Endpoint | Mô tả |
|---|---|
| `GET /health` | Kiểm tra server |
| `POST /chat` | `{message, session_id?, history?}` → `{session_id, answer, mode, sources, tool_calls}`; lịch sử lưu trong Redis theo `session_id` |
| `DELETE /chat/{session_id}` | Xoá lịch sử phiên |
| `GET /stocks/{symbol}/quote` | Giá hiện tại (JSON) |
| `GET /stocks/{symbol}/history?days=30` | Lịch sử giá |
| `GET /stocks/{symbol}/forecast` | Dự báo phiên kế tiếp từ mô hình ML |
| `GET /market/indices?codes=VNINDEX,VN30,HNX,UPCOM` | Các chỉ số thị trường |

Cấu hình: `CORS_ORIGINS` (thêm domain Vercel), `API_KEY` (bắt buộc header `X-API-Key`).
Vercel chỉ host frontend; backend này cùng Qdrant, Redis, model embedding và vLLM chạy trên
máy riêng (VPS/GPU) và cần URL HTTPS công khai để frontend gọi tới.
