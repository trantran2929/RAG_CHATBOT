"""Các công cụ (tools) mà agent có thể gọi.

Mỗi tool bọc lại một chức năng đã có trong dự án (modules/api, modules/nodes,
modules/ML) để LLM tự quyết định gọi tool nào, gọi mấy lần, theo thứ tự nào.

Các module nặng (Qdrant, embedder, vnstock, model ML) chỉ được import bên trong
hàm để việc import file này nhẹ và test được mà không cần dịch vụ ngoài.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any, Callable, Dict, List, Literal, Optional

from langchain_core.tools import BaseTool, tool

MAX_TOOL_OUTPUT_CHARS = 4000
_SYMBOL_RE = re.compile(r"^[A-Z0-9]{2,10}$")


@dataclass
class ToolContext:
    """Dữ liệu gom lại trong một lượt hỏi (nguồn tin, log gọi tool)."""

    sources: List[Dict[str, Any]] = field(default_factory=list)
    calls: List[Dict[str, Any]] = field(default_factory=list)

    def add_sources(self, docs: List[Dict[str, Any]]) -> None:
        seen = {(s.get("url"), s.get("title")) for s in self.sources}
        for d in docs:
            key = (d.get("url", ""), d.get("title", ""))
            if key in seen:
                continue
            seen.add(key)
            score = d.get("rerank_score", d.get("score"))
            self.sources.append(
                {
                    "title": d.get("title", ""),
                    "url": d.get("url", ""),
                    "time": d.get("time", ""),
                    "score": float(score) if score is not None else None,
                }
            )


def _clip(text: str, limit: int = MAX_TOOL_OUTPUT_CHARS) -> str:
    text = (text or "").strip()
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + "\n...(đã rút gọn)"


def _normalize_symbol(symbol: str) -> str:
    sym = (symbol or "").strip().upper()
    if not _SYMBOL_RE.match(sym):
        raise ValueError(f"Mã chứng khoán không hợp lệ: {symbol!r}")
    return sym


def _parse_date(value: str) -> date:
    value = (value or "").strip()
    for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y"):
        try:
            return datetime.strptime(value, fmt).date()
        except ValueError:
            continue
    raise ValueError(f"Ngày không hợp lệ: {value!r}. Dùng định dạng YYYY-MM-DD.")


def _safe(name: str, ctx: ToolContext, fn: Callable[[], str], args: Dict[str, Any]) -> str:
    """Chạy tool, bắt lỗi để agent nhận thông báo lỗi thay vì làm sập vòng lặp."""
    started = time.perf_counter()
    try:
        out = _clip(fn())
        ok = True
    except Exception as exc:  # noqa: BLE001 - lỗi được trả lại cho LLM
        out = f"LỖI khi chạy {name}: {exc}"
        ok = False
    ctx.calls.append(
        {
            "tool": name,
            "args": args,
            "ok": ok,
            "elapsed_sec": round(time.perf_counter() - started, 3),
            "output_preview": out[:300],
        }
    )
    return out


# ---------------------------------------------------------------------------
# Hiện thực (tách riêng để test có thể patch)
# ---------------------------------------------------------------------------

def _prepare_search_query(query: str) -> str:
    try:
        from modules.nodes.processor import processor_instance

        q = processor_instance.normalize(query)
        q = processor_instance.map_synonyms(q)
        q = processor_instance.remove_stopwords(q)
        return q or query
    except Exception:
        return query


def search_news_impl(query: str, hours_back: int, top_k: int, ctx: ToolContext) -> str:
    from modules.core.state import GlobalState
    from modules.nodes.embedder import embed_query
    from modules.nodes.reranker import rerank_documents
    from modules.nodes.retriever import retrieve_documents
    from modules.nodes.vector_db import search_vector_db

    hours_back = max(1, min(int(hours_back), 24 * 30))
    top_k = max(1, min(int(top_k), 8))
    now = int(time.time())

    state = GlobalState(
        user_query=query,
        processed_query=_prepare_search_query(query),
        route_to="rag",
        time_filter=(now - hours_back * 3600, now),
    )
    for step in (embed_query, search_vector_db, retrieve_documents, rerank_documents):
        state = step(state)

    docs = (state.retrieved_docs or [])[:top_k]
    if not docs:
        return (
            f"Không tìm thấy bài viết nào phù hợp với '{query}' trong {hours_back} giờ qua. "
            "Có thể thử tăng hours_back hoặc đổi từ khóa."
        )

    ctx.add_sources(docs)
    lines = [f"Tìm thấy {len(docs)} bài viết liên quan:"]
    for i, d in enumerate(docs, start=1):
        body = (d.get("content") or "").replace("\n", " ").strip()[:700]
        lines.append(f"[{i}] {d.get('title', '')} ({d.get('time', '')})\n{body}")
    return "\n\n".join(lines)


def today_news_impl(keyword: Optional[str]) -> str:
    from modules.api.news_api import format_today_news_brief

    return format_today_news_brief(limit=10, max_pages=1, keyword=keyword or None)


def stock_quote_impl(symbol: str) -> str:
    sym = _normalize_symbol(symbol)
    from modules.api.stock_api import format_stock_info

    return format_stock_info(sym)


def stock_history_impl(symbol: str, days: int) -> str:
    sym = _normalize_symbol(symbol)
    from modules.api.stock_api import format_history_text, get_history_prices

    days = max(1, min(int(days), 365))
    return format_history_text(sym, days, get_history_prices(sym, days=days))


def price_on_date_impl(symbol: str, on_date: str) -> str:
    sym = _normalize_symbol(symbol)
    d = _parse_date(on_date)
    from modules.api.stock_api import format_price_at_date, get_price_at_date

    return format_price_at_date(sym, d, get_price_at_date(sym, d))


def market_summary_impl() -> str:
    from modules.api.stock_api import format_market_summary

    return format_market_summary()


def top_movers_impl(direction: str, limit: int) -> str:
    from modules.api.stock_api import format_top_stocks

    direction = "down" if direction == "down" else "up"
    return format_top_stocks(direction=direction, limit=max(1, min(int(limit), 10)))


def forecast_impl(symbol: str, horizon: str) -> str:
    sym = _normalize_symbol(symbol)
    from modules.api.forecast_api import (
        get_intraday_step_forecast_answer,
        get_next_session_forecast_answer,
    )

    if horizon == "intraday_step":
        return get_intraday_step_forecast_answer(sym)
    return get_next_session_forecast_answer(sym)


def weather_impl(city: str, on_date: Optional[str]) -> str:
    from modules.api.time_api import get_now
    from modules.api.weather_api import get_weather, get_weather_forecast

    city = (city or "").strip() or "Hà Nội"
    today = get_now().date()
    target = _parse_date(on_date) if on_date else today

    if target == today:
        w = get_weather(city, "VN")
    else:
        w = get_weather_forecast(city, target, "VN")
    if "error" in w:
        return f"Không lấy được thời tiết: {w['error']}"

    if w.get("kind") == "forecast":
        text = (
            f"Dự báo thời tiết tại {w['location']} ngày {w['date']}: {w['desc']}, "
            f"nhiệt độ {w['temp_min']:.1f}–{w['temp_max']:.1f}°C, "
            f"xác suất mưa cao nhất {w['rain_probability']}%."
        )
    else:
        text = (
            f"Thời tiết hiện tại ở {w['location']}: {w['temp']}°C, {w['desc']}, "
            f"độ ẩm {w.get('humidity', 'N/A')}%."
        )
    if w.get("geocoder_source") == "OpenStreetMap":
        text += " (Địa danh: © OpenStreetMap contributors.)"
    return text


def time_impl(question: str) -> str:
    from modules.api.time_api import answer_time_query, get_now

    return answer_time_query(question or "bây giờ là mấy giờ", now=get_now())


# ---------------------------------------------------------------------------
# Định nghĩa tool cho LLM
# ---------------------------------------------------------------------------

def build_tools(ctx: Optional[ToolContext] = None) -> List[BaseTool]:
    """Tạo danh sách tool gắn với một ToolContext (mỗi lượt hỏi một context)."""
    ctx = ctx or ToolContext()

    @tool
    def search_news(query: str, hours_back: int = 72, top_k: int = 5) -> str:
        """Tìm tin tức tài chính/chứng khoán Việt Nam trong kho bài viết CafeF đã thu thập
        (tìm kiếm ngữ nghĩa + BM25, có rerank). Dùng khi cần thông tin, sự kiện, nguyên nhân,
        bối cảnh về một doanh nghiệp, ngành hoặc thị trường. hours_back: số giờ nhìn lại
        (mặc định 72, tối đa 720). top_k: số bài trả về (tối đa 8)."""
        args = {"query": query, "hours_back": hours_back, "top_k": top_k}
        return _safe("search_news", ctx, lambda: search_news_impl(query, hours_back, top_k, ctx), args)

    @tool
    def get_today_news(keyword: Optional[str] = None) -> str:
        """Lấy danh sách tin chứng khoán mới nhất TRONG NGÀY HÔM NAY trực tiếp từ CafeF.
        keyword: mã cổ phiếu hoặc từ khóa để lọc (ví dụ 'VCB', 'ngân hàng'); bỏ trống để lấy tất cả."""
        return _safe("get_today_news", ctx, lambda: today_news_impl(keyword), {"keyword": keyword})

    @tool
    def get_stock_quote(symbol: str) -> str:
        """Lấy giá hiện tại / phiên gần nhất của một mã cổ phiếu Việt Nam (ví dụ 'FPT', 'VCB')."""
        return _safe("get_stock_quote", ctx, lambda: stock_quote_impl(symbol), {"symbol": symbol})

    @tool
    def get_stock_history(symbol: str, days: int = 30) -> str:
        """Lấy lịch sử giá đóng cửa của một mã cổ phiếu trong `days` ngày gần nhất (1–365)."""
        args = {"symbol": symbol, "days": days}
        return _safe("get_stock_history", ctx, lambda: stock_history_impl(symbol, days), args)

    @tool
    def get_price_on_date(symbol: str, date: str) -> str:
        """Lấy giá của một mã cổ phiếu vào một ngày cụ thể. date theo định dạng YYYY-MM-DD.
        Nếu người dùng nói 'hôm qua', '3 ngày trước'... hãy gọi get_current_time trước để tính ngày."""
        args = {"symbol": symbol, "date": date}
        return _safe("get_price_on_date", ctx, lambda: price_on_date_impl(symbol, date), args)

    @tool
    def get_market_summary() -> str:
        """Tổng quan thị trường chứng khoán Việt Nam: các chỉ số VNINDEX, HNX, UPCOM, VN30."""
        return _safe("get_market_summary", ctx, market_summary_impl, {})

    @tool
    def get_top_movers(direction: Literal["up", "down"] = "up", limit: int = 5) -> str:
        """Danh sách cổ phiếu tăng mạnh nhất (direction='up') hoặc giảm mạnh nhất ('down')."""
        args = {"direction": direction, "limit": limit}
        return _safe("get_top_movers", ctx, lambda: top_movers_impl(direction, limit), args)

    @tool
    def forecast_stock(
        symbol: str, horizon: Literal["next_session", "intraday_step"] = "next_session"
    ) -> str:
        """Dải giá dự kiến (khoảng 90%) của một mã cổ phiếu từ mô hình thống kê của dự án;
        phiên kế tiếp không có dự báo hướng tăng/giảm.
        horizon='next_session': phiên giao dịch kế tiếp (mặc định);
        horizon='intraday_step': bước kế tiếp trong phiên hiện tại.
        Kết quả là ước lượng thống kê, không phải khuyến nghị đầu tư."""
        args = {"symbol": symbol, "horizon": horizon}
        return _safe("forecast_stock", ctx, lambda: forecast_impl(symbol, horizon), args)

    @tool
    def get_weather_info(city: str, date: Optional[str] = None) -> str:
        """Thời tiết tại một địa điểm ở Việt Nam. date (YYYY-MM-DD) để trống = hôm nay;
        hỗ trợ dự báo tối đa khoảng 5 ngày tới."""
        args = {"city": city, "date": date}
        return _safe("get_weather_info", ctx, lambda: weather_impl(city, date), args)

    @tool
    def get_current_time(question: str = "bây giờ là mấy giờ") -> str:
        """Trả lời câu hỏi về ngày giờ hiện tại theo giờ Việt Nam (thứ, ngày, giờ, còn bao lâu đến...).
        Cũng dùng để biết hôm nay là ngày nào trước khi tính 'hôm qua', '3 ngày trước'."""
        return _safe("get_current_time", ctx, lambda: time_impl(question), {"question": question})

    return [
        search_news,
        get_today_news,
        get_stock_quote,
        get_stock_history,
        get_price_on_date,
        get_market_summary,
        get_top_movers,
        forecast_stock,
        get_weather_info,
        get_current_time,
    ]
