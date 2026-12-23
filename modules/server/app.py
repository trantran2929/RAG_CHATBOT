"""Backend HTTP cho chatbot và dữ liệu thị trường.

Chạy:
    uvicorn modules.server.app:app --host 0.0.0.0 --port 8080

Frontend (vd. Next.js trên Vercel) gọi các endpoint dưới đây. Model embedding,
Qdrant, Redis, vLLM và mô hình ML vẫn chạy trên máy riêng; Vercel chỉ chứa frontend.

Biến môi trường:
- CORS_ORIGINS: danh sách origin cho phép, cách nhau dấu phẩy
  (vd. "https://my-app.vercel.app,http://localhost:3000"). Mặc định chỉ localhost:3000.
- CORS_ORIGIN_REGEX: tùy chọn, regex origin cho phép thêm (vd. các bản preview Vercel
  "^https://my-app(-[a-z0-9-]+)?\\.vercel\\.app$").
- API_KEY: nếu đặt, mọi endpoint trừ /health yêu cầu header "X-API-Key".
- CHAT_HISTORY_TTL_SEC: thời gian giữ lịch sử hội thoại trong Redis (mặc định 7 ngày).

Các handler là hàm sync nên FastAPI chạy chúng trong threadpool (agent, vnstock,
mô hình ML đều là code chặn).
"""
from __future__ import annotations

import json
import logging
import math
import os
import re
import secrets
import uuid
from datetime import date, datetime
from typing import Any, Dict, List, Literal, Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

SYMBOL_RE = re.compile(r"^[A-Za-z0-9]{2,10}$")
HISTORY_TTL_SEC = int(os.getenv("CHAT_HISTORY_TTL_SEC", str(7 * 24 * 3600)))
MAX_HISTORY_MESSAGES = 20


# ---------------------------------------------------------------------------
# Tiện ích
# ---------------------------------------------------------------------------

def to_jsonable(obj: Any) -> Any:
    """Chuyển kết quả từ pandas/numpy (np.float64, Timestamp, NaN...) về JSON thuần."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, (datetime, date)):
        return obj.isoformat()
    if hasattr(obj, "item"):  # numpy scalar
        try:
            return to_jsonable(obj.item())
        except Exception:  # noqa: BLE001
            pass
    if hasattr(obj, "isoformat"):  # pandas Timestamp
        return obj.isoformat()
    return str(obj)


def normalize_symbol(symbol: str) -> str:
    if not SYMBOL_RE.match(symbol or ""):
        raise HTTPException(status_code=400, detail=f"Mã chứng khoán không hợp lệ: {symbol!r}")
    return symbol.upper()


def _redis():
    from modules.utils.redis_client import create_redis_client

    return create_redis_client()


def load_history(session_id: str) -> Optional[List[Dict[str, Any]]]:
    """Lịch sử từ Redis (cùng key `chat:<session>` với UI Streamlit); None nếu Redis lỗi."""
    try:
        raw = _redis().get(f"chat:{session_id}")
    except Exception:  # noqa: BLE001
        return None
    if not raw:
        return []
    try:
        data = json.loads(raw)
    except ValueError:
        return []
    return data if isinstance(data, list) else []


def save_history(session_id: str, history: List[Dict[str, Any]]) -> None:
    try:
        _redis().set(
            f"chat:{session_id}",
            json.dumps(history[-MAX_HISTORY_MESSAGES * 2:], ensure_ascii=False),
            ex=HISTORY_TTL_SEC,
        )
    except Exception:  # noqa: BLE001 - Redis tắt thì chỉ mất lịch sử
        logger.warning("Không lưu được lịch sử session %s vào Redis", session_id)


def require_api_key(
    x_api_key: Optional[str] = Header(default=None),
    api_key: Optional[str] = Query(default=None, include_in_schema=False),
) -> None:
    # EventSource của trình duyệt không gửi được header, nên SSE truyền key qua query.
    expected = os.getenv("API_KEY")
    provided = x_api_key or api_key
    if expected and not (provided and secrets.compare_digest(provided, expected)):
        raise HTTPException(status_code=401, detail="Sai hoặc thiếu X-API-Key")


def _cors_origins() -> List[str]:
    raw = os.getenv("CORS_ORIGINS", "http://localhost:3000")
    return [o.strip() for o in raw.split(",") if o.strip()]


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------

class HistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    session_id: Optional[str] = Field(default=None, max_length=100)
    # Nếu frontend tự giữ lịch sử thì gửi kèm; không gửi thì server đọc từ Redis.
    history: Optional[List[HistoryMessage]] = None


class Holding(BaseModel):
    symbol: str = Field(min_length=2, max_length=10)
    quantity: float = Field(gt=0)
    avg_cost: float = Field(gt=0)


class PortfolioRequest(BaseModel):
    holdings: List[Holding] = Field(max_length=50)
    summary: bool = False


class ChatResponse(BaseModel):
    session_id: str
    answer: str
    mode: str
    sources: List[Dict[str, Any]] = []
    tool_calls: List[Dict[str, Any]] = []


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(title="Trợ lý tài chính VN", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins(),
    allow_origin_regex=os.getenv("CORS_ORIGIN_REGEX") or None,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Content-Type", "X-API-Key"],
)
protected = [Depends(require_api_key)]


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse, dependencies=protected)
def chat(req: ChatRequest) -> ChatResponse:
    from modules.agent.runner import answer

    session_id = req.session_id or str(uuid.uuid4())
    if req.history is not None:
        history = [m.model_dump() for m in req.history]
    else:
        history = load_history(session_id) or []

    result = answer(req.message, session_id=session_id, history=history)

    if result.mode != "error":
        history = history + [
            {"role": "user", "content": req.message},
            {"role": "assistant", "content": result.answer},
        ]
        save_history(session_id, history)

    return ChatResponse(
        session_id=session_id,
        answer=result.answer,
        mode=result.mode,
        sources=to_jsonable(result.sources),
        tool_calls=to_jsonable(result.tool_calls),
    )


@app.delete("/chat/{session_id}", dependencies=protected)
def clear_chat(session_id: str) -> Dict[str, bool]:
    try:
        _redis().delete(f"chat:{session_id}")
    except Exception:  # noqa: BLE001
        raise HTTPException(status_code=503, detail="Redis không khả dụng")
    return {"deleted": True}


def _data_or_502(data: Dict[str, Any]) -> Dict[str, Any]:
    if isinstance(data, dict) and data.get("error"):
        raise HTTPException(status_code=502, detail=str(data["error"]))
    return to_jsonable(data)


@app.get("/stocks/{symbol}/quote", dependencies=protected)
def stock_quote(symbol: str) -> Dict[str, Any]:
    from modules.api.stock_api import get_stock_quote

    return _data_or_502(get_stock_quote(normalize_symbol(symbol)))


@app.get("/stocks/{symbol}/history", dependencies=protected)
def stock_history(symbol: str, days: int = Query(30, ge=1, le=365)) -> Dict[str, Any]:
    from modules.api.stock_api import get_history_prices

    return _data_or_502(get_history_prices(normalize_symbol(symbol), days=days))


@app.get("/market/indices", dependencies=protected)
def market_indices(
    codes: str = Query("VNINDEX,VN30,HNX,UPCOM"),
) -> Dict[str, Any]:
    from modules.api.stock_api import get_index_detail

    items = [get_index_detail(normalize_symbol(c.strip())) for c in codes.split(",") if c.strip()]
    return {"indices": to_jsonable(items)}


@app.get("/stocks/{symbol}/forecast", dependencies=protected)
def stock_forecast(symbol: str) -> Dict[str, Any]:
    """Dự báo phiên kế tiếp từ mô hình ML (ước lượng thống kê, không phải khuyến nghị)."""
    from modules.api.forecast_api import get_next_session_forecast_answer

    sym = normalize_symbol(symbol)
    try:
        text = get_next_session_forecast_answer(sym)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=502, detail=f"Không dự báo được {sym}: {exc}")
    return {"symbol": sym, "text": text}


_VN30_CACHE: Dict[str, Any] = {"at": 0.0, "data": None}
VN30_CACHE_SEC = int(os.getenv("VN30_CACHE_SEC", "60"))


@app.get("/market/vn30", dependencies=protected)
def market_vn30() -> Dict[str, Any]:
    """Toàn bộ rổ VN30 trong một lần gọi, cho bản đồ 3D.

    Mỗi mã: giá đóng cửa, giá tham chiếu, % thay đổi, khối lượng và giá trị giao dịch
    (giá × khối lượng, VNĐ). Cache trong bộ nhớ VN30_CACHE_SEC giây vì Vietcap chậm.
    """
    import time

    from modules.server import live

    now = time.monotonic()
    cached = _VN30_CACHE["data"]
    if cached is not None and now - _VN30_CACHE["at"] < VN30_CACHE_SEC:
        return cached

    try:
        data = to_jsonable(live.vn30_snapshot())
    except Exception as exc:  # noqa: BLE001 - kết quả rỗng/lỗi không cache để lần sau thử lại
        raise HTTPException(status_code=502, detail=f"Không lấy được dữ liệu VN30: {exc}")
    _VN30_CACHE.update(at=now, data=data)
    return data


_INTRADAY_CACHE: Dict[str, Any] = {"at": 0.0, "data": None}
INTRADAY_CACHE_SEC = int(os.getenv("INTRADAY_CACHE_SEC", "60"))


@app.get("/market/vn30/intraday", dependencies=protected)
def market_vn30_intraday() -> Dict[str, Any]:
    """Đường giá trong phiên (mỗi 5 phút) của từng mã VN30, cho "dòng chạy" trên bản đồ 3D.
    Trước giờ mở cửa trả phiên gần nhất. Cache INTRADAY_CACHE_SEC giây."""
    import time

    from modules.server import live

    now = time.monotonic()
    cached = _INTRADAY_CACHE["data"]
    if cached is not None and now - _INTRADAY_CACHE["at"] < INTRADAY_CACHE_SEC:
        return cached
    try:
        data = to_jsonable(live.vn30_intraday())
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=502, detail=f"Không lấy được giá trong phiên VN30: {exc}")
    _INTRADAY_CACHE.update(at=now, data=data)
    return data


@app.get("/stocks/{symbol}/explain-move", dependencies=protected)
def explain_move(symbol: str) -> Dict[str, Any]:
    """2–3 câu về các yếu tố có thể liên quan tới biến động của mã trong phiên
    (thị trường chung, cùng ngành, tin CafeF). Không phải khuyến nghị."""
    from modules.server import explain

    sym = normalize_symbol(symbol)
    items = market_vn30()["items"]
    if not any(i.get("symbol") == sym for i in items):
        raise HTTPException(status_code=404, detail=f"{sym} không thuộc rổ VN30")
    return to_jsonable(explain.explain_move(sym, items))


@app.post("/portfolio/analyze", dependencies=protected)
def portfolio_analyze(req: PortfolioRequest) -> Dict[str, Any]:
    """Lãi/lỗ, tỷ trọng và cảnh báo tập trung cho danh mục người dùng gửi lên (không lưu).
    `summary=true` thêm đoạn tóm tắt phiên do LLM viết."""
    from modules.server import portfolio

    holdings = [{**h.model_dump(), "symbol": normalize_symbol(h.symbol)} for h in req.holdings]
    symbols = sorted({h["symbol"] for h in holdings})
    try:
        quotes = portfolio.quotes_for(symbols) if symbols else {}
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=502, detail=f"Không lấy được giá: {exc}")
    result = portfolio.analyze(holdings, quotes)
    if req.summary:
        result["summary"] = portfolio.summarize(result)
    return to_jsonable(result)


@app.get("/news/alerts", dependencies=protected)
def news_alerts(since: int = Query(0, ge=0)) -> Dict[str, Any]:
    """Cảnh báo tin mới về các mã (mức tác động của nội dung tin, không phải khuyến nghị)."""
    from modules.server import live

    live.FEED.poll()
    return {"alerts": to_jsonable(live.FEED.since(since))}


LIVE_TICK_SEC = float(os.getenv("LIVE_TICK_SEC", "5"))
LIVE_PRICE_SEC = float(os.getenv("LIVE_PRICE_SEC", "15"))
LIVE_PRICE_IDLE_SEC = float(os.getenv("LIVE_PRICE_IDLE_SEC", "300"))
LIVE_HEARTBEAT_SEC = float(os.getenv("LIVE_HEARTBEAT_SEC", "20"))


def _sse(event: str, data: Any) -> str:
    return f"event: {event}\ndata: {json.dumps(to_jsonable(data), ensure_ascii=False)}\n\n"


async def live_events(is_disconnected, last_alert: int = 0, max_ticks: Optional[int] = None,
                      last_move: int = 0):
    """Sinh sự kiện SSE: `vn30` (bảng giá), `alert` (tin mới), `move` (giải thích mã biến
    động mạnh), `status`, và heartbeat.

    Giá cập nhật mỗi LIVE_PRICE_SEC giây trong giờ giao dịch, LIVE_PRICE_IDLE_SEC ngoài giờ.
    """
    import asyncio
    import time

    from modules.server import explain, live

    loop = asyncio.get_running_loop()
    next_price = 0.0
    last_sent = None
    last_beat = time.monotonic()
    ticks = 0
    while not await is_disconnected():
        now = time.monotonic()
        if now >= next_price:
            trading = live.is_trading_hours()
            next_price = now + (LIVE_PRICE_SEC if trading else LIVE_PRICE_IDLE_SEC)
            try:
                snap = to_jsonable(await asyncio.to_thread(live.vn30_snapshot))
                snap["trading"] = trading
                comparable = snap["items"]
                if comparable != last_sent:
                    last_sent = comparable
                    yield _sse("vn30", snap)
                    last_beat = now
                    # Gọi LLM giải thích chạy nền để không chặn luồng giá/tin.
                    loop.run_in_executor(None, explain.WATCHER.check, snap["items"])
            except Exception as exc:  # noqa: BLE001
                yield _sse("status", {"ok": False, "detail": f"Không lấy được giá VN30: {exc}"})
                next_price = now + LIVE_PRICE_SEC

        await asyncio.to_thread(live.FEED.poll)
        for alert in live.FEED.since(last_alert):
            last_alert = alert["id"]
            yield _sse("alert", alert)
            last_beat = now

        for move in explain.WATCHER.since(last_move):
            last_move = move["id"]
            yield _sse("move", move)
            last_beat = now

        if now - last_beat >= LIVE_HEARTBEAT_SEC:
            yield ": ping\n\n"
            last_beat = now

        ticks += 1
        if max_ticks is not None and ticks >= max_ticks:
            return
        await asyncio.sleep(LIVE_TICK_SEC)


@app.get("/live/stream", dependencies=protected)
async def live_stream(request: Request, since: int = Query(0, ge=0)):
    """Server-Sent Events cho bản đồ 3D chạy trực tiếp. Trình duyệt dùng EventSource
    (không gửi được header nên API key đi qua query `api_key`)."""
    return StreamingResponse(
        live_events(request.is_disconnected, last_alert=since),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
