"""Giải thích vì sao một mã VN30 tăng/giảm trong phiên.

Gom bối cảnh có sẵn rồi nhờ LLM viết 2–3 câu:
- % thay đổi của mã so với tham chiếu,
- diễn biến chung của rổ VN30 (bình quân % các mã) và của các mã cùng ngành,
- tin CafeF gần đây nhắc tới mã (Qdrant, kèm nhãn sentiment).

Chưa có dữ liệu khối ngoại nên không nhắc tới. Câu trả lời chỉ nêu các yếu tố
"có thể liên quan", không khẳng định nhân quả và không khuyến nghị mua/bán.
Nếu LLM tắt, trả về đoạn văn dựng từ chính các số liệu trên.
"""
from __future__ import annotations

import os
import threading
import time
from collections import deque
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional

from modules.server import live

MOVE_ALERT_PCT = float(os.getenv("MOVE_ALERT_PCT", "3"))
NEWS_LOOKBACK_HOURS = int(os.getenv("EXPLAIN_NEWS_HOURS", "48"))

# Nhóm ngành cho rổ VN30 (thành phần có thể đổi theo kỳ; mã không có ở đây là "Khác").
SECTORS: Dict[str, List[str]] = {
    "Ngân hàng": ["ACB", "BID", "CTG", "HDB", "LPB", "MBB", "SHB", "SSB", "STB", "TCB",
                  "TPB", "VCB", "VIB", "VPB", "EIB", "OCB", "MSB"],
    "Bất động sản, du lịch": ["BCM", "VHM", "VIC", "VRE", "VPL", "KDH", "NVL", "PDR"],
    "Chứng khoán": ["SSI", "VND", "HCM", "VCI", "TCX"],
    "Thép, vật liệu": ["HPG", "HSG", "NKG", "DGC"],
    "Cao su, khu công nghiệp": ["GVR"],
    "Dầu khí, năng lượng": ["GAS", "PLX", "POW", "PVD", "PVS", "BSR"],
    "Tiêu dùng, bán lẻ": ["MSN", "MCH", "MWG", "VNM", "SAB", "PNJ", "FRT"],
    "Công nghệ": ["FPT", "CMG"],
    "Hàng không, vận tải": ["VJC", "HVN", "GMD"],
    "Bảo hiểm": ["BVH"],
}


def sector_of(symbol: str) -> str:
    for name, members in SECTORS.items():
        if symbol in members:
            return name
    return "Khác"


def _pct(item: Dict[str, Any]) -> Optional[float]:
    value = item.get("percent_change")
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if value == value else None


def market_context(symbol: str, items: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Số liệu từ bảng giá VN30: % của mã, bình quân rổ, bình quân và các mã cùng ngành."""
    by_symbol = {i.get("symbol"): i for i in items}
    target = by_symbol.get(symbol, {})
    pcts = [p for p in (_pct(i) for i in items) if p is not None]
    sector = sector_of(symbol)
    peers = []
    if sector != "Khác":
        for s in SECTORS[sector]:
            if s != symbol and s in by_symbol and _pct(by_symbol[s]) is not None:
                peers.append({"symbol": s, "percent_change": round(_pct(by_symbol[s]), 2)})
    peer_avg = sum(p["percent_change"] for p in peers) / len(peers) if peers else None
    return {
        "symbol": symbol,
        "percent_change": None if _pct(target) is None else round(_pct(target), 2),
        "close": target.get("close"),
        "trading_value": target.get("trading_value"),
        "vn30_avg_pct": round(sum(pcts) / len(pcts), 2) if pcts else None,
        "advancers": sum(1 for p in pcts if p > 0),
        "decliners": sum(1 for p in pcts if p < 0),
        "sector": sector,
        "sector_avg_pct": None if peer_avg is None else round(peer_avg, 2),
        "peers": peers,
    }


def recent_news(symbol: str, hours: int = NEWS_LOOKBACK_HOURS, limit: int = 6) -> List[Dict[str, Any]]:
    """Bài CafeF gần đây nhắc tới mã (mỗi URL một dòng, mới nhất trước); rỗng nếu Qdrant lỗi."""
    try:
        from qdrant_client import QdrantClient, models

        from modules.utils.qdrant_schema import collection_name

        client = QdrantClient(
            host=os.getenv("QDRANT_HOST", "localhost"),
            port=int(os.getenv("QDRANT_PORT", "6333")),
            timeout=10,
            check_compatibility=False,
        )
        since = int(time.time()) - hours * 3600
        points, _ = client.scroll(
            collection_name=collection_name(),
            scroll_filter=models.Filter(must=[
                models.FieldCondition(key="symbols", match=models.MatchAny(any=[symbol])),
                models.FieldCondition(key="time_ts", range=models.Range(gte=since)),
            ]),
            limit=64,
            with_payload=["title", "url", "time_ts", "label", "sentiment"],
            with_vectors=False,
        )
    except Exception as exc:  # noqa: BLE001
        live.logger.warning("Không đọc được tin của %s từ Qdrant: %s", symbol, exc)
        return []
    seen, out = set(), []
    for p in sorted((p.payload or {} for p in points), key=lambda x: -int(x.get("time_ts") or 0)):
        url = p.get("url") or p.get("title")
        if not url or url in seen:
            continue
        seen.add(url)
        out.append({
            "title": p.get("title", ""),
            "url": p.get("url", ""),
            "time_ts": int(p.get("time_ts") or 0),
            "label": p.get("label", "neu"),
        })
    return out[:limit]


def _fmt(p: Optional[float]) -> str:
    return "không rõ" if p is None else f"{p:+.2f}%"


EXPLAIN_PROMPT = """Bạn là chuyên viên phân tích thị trường chứng khoán Việt Nam.
Viết 2 đến 3 câu tiếng Việt giải thích vì sao cổ phiếu {symbol} {direction} {pct} trong phiên, chỉ dựa trên dữ liệu dưới đây.
Nêu các yếu tố "có thể liên quan" (diễn biến chung, cùng ngành, tin tức), không khẳng định nhân quả, không bịa thêm số liệu,
không khuyến nghị mua/bán. Nếu dữ liệu không đủ để giải thích thì nói rõ là chưa thấy nguyên nhân cụ thể.

Dữ liệu:
- Rổ VN30 bình quân: {vn30} ({adv} mã tăng, {dec} mã giảm)
- Ngành {sector}: bình quân {sector_avg}; các mã: {peers}
- Tin gần đây về {symbol}:
{news}"""


def fallback_text(ctx: Dict[str, Any], news: List[Dict[str, Any]]) -> str:
    sym, pct = ctx["symbol"], ctx["percent_change"]
    parts = [f"{sym} thay đổi {_fmt(pct)} so với tham chiếu, trong khi rổ VN30 bình quân {_fmt(ctx['vn30_avg_pct'])}."]
    if ctx["sector_avg_pct"] is not None:
        same_way = pct is not None and (pct >= 0) == (ctx["sector_avg_pct"] >= 0)
        parts.append(
            f"Nhóm {ctx['sector'].lower()} bình quân {_fmt(ctx['sector_avg_pct'])}, "
            + ("cùng chiều với mã." if same_way else "ngược chiều với mã.")
        )
    if news:
        parts.append(f"Tin gần nhất có nhắc tới mã: \"{news[0]['title']}\".")
    else:
        parts.append("Chưa thấy tin CafeF nào về mã trong 48 giờ qua.")
    return " ".join(parts)


def explain_move(
    symbol: str,
    items: List[Dict[str, Any]],
    news_fn: Optional[Callable[[str], List[Dict[str, Any]]]] = None,
    llm: Optional[Callable[[str, int], Optional[str]]] = None,
) -> Dict[str, Any]:
    news_fn = news_fn or recent_news
    llm = llm or live.llm_chat
    ctx = market_context(symbol, items)
    news = news_fn(symbol)
    pct = ctx["percent_change"]
    direction = "tăng" if pct is not None and pct > 0 else "giảm" if pct is not None and pct < 0 else "đi ngang"
    prompt = EXPLAIN_PROMPT.format(
        symbol=symbol, direction=direction, pct=_fmt(pct),
        vn30=_fmt(ctx["vn30_avg_pct"]), adv=ctx["advancers"], dec=ctx["decliners"],
        sector=ctx["sector"], sector_avg=_fmt(ctx["sector_avg_pct"]),
        peers=", ".join(f"{p['symbol']} {_fmt(p['percent_change'])}" for p in ctx["peers"]) or "không có",
        news="\n".join(f"  * [{n['label']}] {n['title']}" for n in news) or "  (không có)",
    )
    text = llm(prompt, 300)
    text = (text or "").strip()
    return {
        "symbol": symbol,
        "text": text or fallback_text(ctx, news),
        "by": "llm" if text else "template",
        "context": ctx,
        "news": news,
        "generated_at": datetime.now(live.VN_TZ).isoformat(timespec="seconds"),
    }


class MoveWatcher:
    """Phát hiện mã vượt ngưỡng ±MOVE_ALERT_PCT trong phiên và tạo giải thích một lần
    cho mỗi (mã, ngày, chiều); vượt thêm một bậc ngưỡng nữa thì giải thích lại."""

    def __init__(self, explain: Optional[Callable[..., Dict[str, Any]]] = None,
                 threshold: float = MOVE_ALERT_PCT, max_per_check: int = 2):
        self.explain = explain or (lambda symbol, items: explain_move(symbol, items))
        self.threshold = threshold
        self.max_per_check = max_per_check
        self.done: set = set()
        self.moves: deque = deque(maxlen=100)
        self.seq = 0
        self._lock = threading.Lock()

    def check(self, items: List[Dict[str, Any]], day: Optional[str] = None) -> None:
        if not self._lock.acquire(blocking=False):
            return
        try:
            day = day or datetime.now(live.VN_TZ).date().isoformat()
            ranked = sorted(
                ((i.get("symbol"), _pct(i)) for i in items if _pct(i) is not None),
                key=lambda x: -abs(x[1]),
            )
            made = 0
            for symbol, pct in ranked:
                if abs(pct) < self.threshold or made >= self.max_per_check:
                    break
                key = (symbol, day, int(pct // self.threshold) if pct > 0 else -int(-pct // self.threshold))
                if key in self.done:
                    continue
                self.done.add(key)
                made += 1
                self.seq += 1
                self.moves.append({"id": self.seq, **self.explain(symbol, items)})
        finally:
            self._lock.release()

    def since(self, last_id: int = 0, limit: int = 20) -> List[Dict[str, Any]]:
        return [m for m in self.moves if m["id"] > last_id][-limit:]


WATCHER = MoveWatcher()
