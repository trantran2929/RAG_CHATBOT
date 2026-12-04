"""Danh mục ảo: lãi/lỗ theo giá trong phiên, tỷ trọng, cảnh báo tập trung và tóm tắt phiên.

Danh mục do người dùng nhập và lưu ở trình duyệt; backend không lưu gì, chỉ tính toán
trên danh sách gửi lên. Giá theo VNĐ (cùng đơn vị với `vci_client.live_board`).
Cảnh báo chỉ mô tả mức tập trung rủi ro, không khuyến nghị mua/bán.
"""
from __future__ import annotations

import os
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional

from modules.server import explain, live

MAX_STOCK_WEIGHT = float(os.getenv("PORTFOLIO_MAX_STOCK_WEIGHT", "0.3"))
MAX_SECTOR_WEIGHT = float(os.getenv("PORTFOLIO_MAX_SECTOR_WEIGHT", "0.5"))
MIN_HOLDINGS = 3


def _num(value: Any) -> Optional[float]:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if value == value else None


def normalize_cost(cost: float) -> float:
    """Người dùng hay nhập giá theo nghìn đồng (46.8); quy về VNĐ."""
    return cost * 1000 if 0 < cost < 1000 else cost


def analyze(holdings: List[Dict[str, Any]], quotes: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """holdings: [{symbol, quantity, avg_cost}]; quotes: symbol -> {close, reference}."""
    rows = []
    for h in holdings:
        sym = h["symbol"]
        qty = float(h["quantity"])
        cost = normalize_cost(float(h["avg_cost"]))
        q = quotes.get(sym, {})
        price = _num(q.get("close"))
        ref = _num(q.get("reference"))
        value = price * qty if price is not None else None
        rows.append({
            "symbol": sym,
            "sector": explain.sector_of(sym),
            "quantity": qty,
            "avg_cost": cost,
            "price": price,
            "reference": ref,
            "market_value": value,
            "cost_value": cost * qty,
            "pnl": None if value is None else value - cost * qty,
            "pnl_pct": None if price is None or not cost else (price / cost - 1) * 100,
            "day_pnl": None if price is None or ref is None else (price - ref) * qty,
            "day_pct": None if price is None or not ref else (price / ref - 1) * 100,
        })

    priced = [r for r in rows if r["market_value"] is not None]
    total_value = sum(r["market_value"] for r in priced)
    total_cost = sum(r["cost_value"] for r in priced)
    day_pnl = sum(r["day_pnl"] for r in priced if r["day_pnl"] is not None)
    for r in rows:
        r["weight"] = r["market_value"] / total_value if total_value and r["market_value"] is not None else None

    sectors: Dict[str, float] = {}
    for r in priced:
        sectors[r["sector"]] = sectors.get(r["sector"], 0.0) + r["market_value"]
    sector_weights = {k: v / total_value for k, v in sectors.items()} if total_value else {}

    warnings = []
    for r in rows:
        if r["weight"] is not None and r["weight"] > MAX_STOCK_WEIGHT and len(priced) > 1:
            warnings.append(f"{r['symbol']} chiếm {r['weight']:.0%} giá trị danh mục (trên {MAX_STOCK_WEIGHT:.0%}).")
    for name, w in sorted(sector_weights.items(), key=lambda x: -x[1]):
        if w > MAX_SECTOR_WEIGHT and name != "Khác":
            warnings.append(f"Nhóm {name.lower()} chiếm {w:.0%} danh mục (trên {MAX_SECTOR_WEIGHT:.0%}).")
    if 0 < len(rows) < MIN_HOLDINGS:
        warnings.append(f"Danh mục chỉ có {len(rows)} mã, biến động của từng mã ảnh hưởng mạnh tới tổng.")
    missing = [r["symbol"] for r in rows if r["price"] is None]
    if missing:
        warnings.append(f"Chưa lấy được giá: {', '.join(missing)}.")

    prev_value = total_value - day_pnl
    return {
        "holdings": rows,
        "total_value": total_value,
        "total_cost": total_cost,
        "total_pnl": total_value - total_cost,
        "total_pnl_pct": (total_value / total_cost - 1) * 100 if total_cost else None,
        "day_pnl": day_pnl,
        "day_pct": day_pnl / prev_value * 100 if prev_value else None,
        "sector_weights": sector_weights,
        "warnings": warnings,
        "updated_at": datetime.now(live.VN_TZ).isoformat(timespec="seconds"),
    }


QUOTE_CACHE_SEC = float(os.getenv("PORTFOLIO_QUOTE_CACHE_SEC", "15"))
_QUOTE_CACHE: Dict[tuple, tuple] = {}


def quotes_for(symbols: List[str]) -> Dict[str, Dict[str, Any]]:
    import time

    from modules.api import vci_client

    key = tuple(sorted(symbols))
    hit = _QUOTE_CACHE.get(key)
    if hit and time.monotonic() - hit[0] < QUOTE_CACHE_SEC:
        return hit[1]
    board = vci_client.live_board(symbols)
    out = {}
    for row in board.to_dict("records"):
        out[str(row.get("symbol")).upper()] = {
            "close": row.get("close_price"),
            "reference": row.get("reference_price"),
        }
    if len(_QUOTE_CACHE) > 100:
        _QUOTE_CACHE.clear()
    _QUOTE_CACHE[key] = (time.monotonic(), out)
    return out


def _vnd(v: Optional[float]) -> str:
    if v is None:
        return "không rõ"
    if abs(v) >= 1e9:
        return f"{v / 1e9:,.2f} tỷ đồng"
    return f"{v / 1e6:,.1f} triệu đồng"


def _weight(w: Optional[float]) -> str:
    return "không rõ" if w is None else f"{w:.0%}"


def _pct(v: Optional[float]) -> str:
    return "không rõ" if v is None else f"{v:+.2f}%"


SUMMARY_PROMPT = """Bạn là trợ lý theo dõi danh mục chứng khoán Việt Nam.
Viết 3 đến 4 câu tiếng Việt tóm tắt phiên hôm nay của danh mục dưới đây: kết quả trong phiên, mã đóng góp nhiều nhất
theo hai chiều, và nhắc lại các điểm tập trung rủi ro nếu có. Chỉ dùng số liệu được cho, không dự đoán giá,
không khuyến nghị mua/bán hay cơ cấu lại.

Tổng giá trị: {value}; lãi/lỗ trong phiên: {day} ({day_pct}); lãi/lỗ so với giá vốn: {pnl} ({pnl_pct})
Từng mã (giá trị, % trong phiên, tỷ trọng):
{rows}
Cảnh báo: {warnings}"""


def fallback_summary(a: Dict[str, Any]) -> str:
    rows = [r for r in a["holdings"] if r["day_pnl"] is not None]
    parts = [f"Danh mục trị giá {_vnd(a['total_value'])}, trong phiên {_pct(a['day_pct'])} ({_vnd(a['day_pnl'])})."]
    if rows:
        best = max(rows, key=lambda r: r["day_pnl"])
        worst = min(rows, key=lambda r: r["day_pnl"])
        if best["day_pnl"] > 0:
            parts.append(f"Đóng góp tăng nhiều nhất là {best['symbol']} ({_vnd(best['day_pnl'])}).")
        if worst["day_pnl"] < 0:
            parts.append(f"Kéo giảm nhiều nhất là {worst['symbol']} ({_vnd(worst['day_pnl'])}).")
    parts.append(f"So với giá vốn: {_pct(a['total_pnl_pct'])}.")
    if a["warnings"]:
        parts.append("Lưu ý: " + " ".join(a["warnings"]))
    return " ".join(parts)


def summarize(a: Dict[str, Any], llm: Optional[Callable[[str, int], Optional[str]]] = None) -> Dict[str, str]:
    llm = llm or live.llm_chat
    rows = "\n".join(
        f"- {r['symbol']}: {_vnd(r['market_value'])}, {_pct(r['day_pct'])}, {_weight(r['weight'])}"
        for r in a["holdings"]
    )
    prompt = SUMMARY_PROMPT.format(
        value=_vnd(a["total_value"]), day=_vnd(a["day_pnl"]), day_pct=_pct(a["day_pct"]),
        pnl=_vnd(a["total_pnl"]), pnl_pct=_pct(a["total_pnl_pct"]),
        rows=rows or "(trống)", warnings="; ".join(a["warnings"]) or "không có",
    )
    text = (llm(prompt, 350) or "").strip()
    return {"text": text or fallback_summary(a), "by": "llm" if text else "template"}
