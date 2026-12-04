# Kiến trúc Agent

Chatbot đã chuyển từ **pipeline cố định** (processor → router theo luật → RAG/API → LLM)
sang **agent tool-calling**: LLM tự quyết định cần gọi công cụ nào, gọi mấy lần,
rồi tổng hợp câu trả lời.

```
START → agent (LLM + tools) ──có tool_calls──→ tools → agent → ... → END
                     └──không có tool_calls──→ END
Vượt AGENT_MAX_STEPS → finalize (LLM trả lời không dùng tool) → END
```

## Thành phần

| File | Vai trò |
|---|---|
| `modules/agent/agent.py` | `ChatAgent`: vòng lặp ReAct bằng LangGraph, giới hạn số bước, tự nhận tool call dạng JSON trong text (cho model nhỏ) |
| `modules/agent/tools.py` | 10 tool bọc lại code sẵn có (RAG Qdrant, vnstock, mô hình dự báo ML, thời tiết, thời gian) |
| `modules/agent/prompts.py` | System prompt tiếng Việt, kèm ngày giờ hiện tại |
| `modules/agent/runner.py` | Điểm vào cho UI; chọn agent/pipeline, tự fallback về pipeline cũ khi agent lỗi |
| `modules/agent/config.py` | Đọc cấu hình từ biến môi trường |

### Danh sách tool

| Tool | Dùng code có sẵn |
|---|---|
| `search_news(query, hours_back, top_k)` | embedder → vector_db → retriever (RRF) → reranker |
| `get_today_news(keyword)` | `news_api.format_today_news_brief` |
| `get_stock_quote(symbol)` | `stock_api.format_stock_info` |
| `get_stock_history(symbol, days)` | `stock_api.get_history_prices` |
| `get_price_on_date(symbol, date)` | `stock_api.get_price_at_date` |
| `get_market_summary()` | `stock_api.format_market_summary` |
| `get_top_movers(direction, limit)` | `stock_api.format_top_stocks` |
| `forecast_stock(symbol, horizon)` | `forecast_api` (SARIMAX / gap model) |
| `get_weather_info(city, date)` | `weather_api` |
| `get_current_time(question)` | `time_api.answer_time_query` |

Mọi tool đều bắt lỗi và trả thông báo lỗi cho LLM thay vì làm sập vòng lặp.
UI hiển thị các tool đã gọi trong mục "🛠️ Agent đã dùng N công cụ".

## Cấu hình

| Biến | Mặc định | Ý nghĩa |
|---|---|---|
| `CHATBOT_MODE` | `agent` | `pipeline` để quay lại luồng cũ |
| `AGENT_LLM_BASE_URL` | `LLM_BASE_URL` | Endpoint OpenAI-compatible |
| `AGENT_LLM_MODEL` | `LLM_MODEL_NAME` | Tên model |
| `AGENT_LLM_API_KEY` | `LLM_API_KEY` | API key |
| `AGENT_LLM_PROVIDER` | `openai` | Provider cho `init_chat_model` |
| `AGENT_MAX_STEPS` | `5` | Số vòng gọi tool tối đa |
| `AGENT_MAX_HISTORY_TURNS` | `6` | Số lượt hội thoại cũ đưa vào ngữ cảnh |
| `AGENT_TEMPERATURE` | `0.2` | |
| `AGENT_FALLBACK_TO_PIPELINE` | `1` | Agent lỗi thì dùng pipeline cũ |

## Bật tool-calling trên vLLM

Agent cần server trả về `tool_calls`. Với vLLM phải bật thêm cờ:

```bash
# Llama 3.1 / 3.2 Instruct
vllm serve meta-llama/Llama-3.1-8B-Instruct --enable-auto-tool-choice --tool-call-parser llama3_json

# Qwen2.5 Instruct (gọi tool ổn định hơn, tiếng Việt tốt hơn) - khuyến nghị
vllm serve Qwen/Qwen2.5-7B-Instruct --enable-auto-tool-choice --tool-call-parser hermes
```

`Meta-Llama-3-8B-Instruct` (bản 3.0 đang dùng) không được huấn luyện cho tool-calling nên
hay gọi sai. Agent có cơ chế đọc tool call dạng JSON trong text, nhưng nên đổi sang
Llama 3.1+ hoặc Qwen2.5 để ổn định. Tham khảo: https://docs.vllm.ai/en/stable/features/tool_calling.html

## Test

```bash
python -m pytest tests/test_agent.py -q
```

Test dùng LLM giả nên không cần vLLM, Qdrant hay Redis.
