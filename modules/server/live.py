"""Dữ liệu thời gian thực cho frontend: giá VN30 trong phiên và cảnh báo tin tức.

- `vn30_snapshot()`: bảng giá VN30 (giá khớp trong phiên nếu Vietcap trả được,
  nếu không thì nến ngày gần nhất).
- `NewsAlertFeed`: đọc Qdrant các bài ingestion vừa nạp (theo `collected_at_ts`),
  gom chunk theo URL, chấm mức tác động bằng LLM (fallback: điểm sentiment đã lưu)
  và giữ danh sách cảnh báo có số thứ tự tăng dần để luồng SSE gửi phần mới.

Mức tác động chỉ là đánh giá nội dung tin (tích cực/tiêu cực, mạnh/yếu),
không phải khuyến nghị mua/bán.
"""
from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from collections import deque
from datetime import datetime, time as dtime
from typing import Any, Callable, Dict, Iterable, List, Optional

import pytz

logger = logging.getLogger(__name__)

VN_TZ = pytz.timezone("Asia/Ho_Chi_Minh")

ALERT_POLL_SEC = int(os.getenv("ALERT_POLL_SEC", "60"))
ALERT_LOOKBACK_SEC = int(os.getenv("ALERT_LOOKBACK_SEC", str(6 * 3600)))
ALERT_MAX_PER_POLL = int(os.getenv("ALERT_MAX_PER_POLL", "10"))
ALERT_LLM_TIMEOUT = float(os.getenv("ALERT_LLM_TIMEOUT", "20"))
ALERT_USE_LLM = os.getenv("ALERT_USE_LLM", "1") == "1"

DIRECTIONS = ("tích cực", "tiêu cực", "trung tính")
STRENGTHS = ("mạnh", "vừa", "yếu")

# Phiên HOSE: 9:00–11:30 và 13:00–14:45 (gồm ATC), thứ 2–6.
_SESSIONS = ((dtime(9, 0), dtime(11, 30)), (dtime(13, 0), dtime(14, 45)))


def is_trading_hours(now: Optional[datetime] = None) -> bool:
    now = now.astimezone(VN_TZ) if now else datetime.now(VN_TZ)
    if now.weekday() >= 5:
        return False
    t = now.time()
    return any(start <= t <= end for start, end in _SESSIONS)


# ---------------------------------------------------------------------------
# Giá VN30
# ---------------------------------------------------------------------------

def vn30_snapshot() -> Dict[str, Any]:
    """Raise VCIError/RuntimeError khi Vietcap lỗi hoặc trả rỗng."""
    from modules.api import vci_client
    from modules.server.explain import sector_of

    symbols = vci_client.symbols_by_group("VN30")
    board = vci_client.live_board(symbols)
    if board.empty:
        raise RuntimeError(f"Vietcap không trả về giá cho {len(symbols)} mã VN30")

    items = []
    for row in board.to_dict("records"):
        close = row.get("close_price")
        volume = row.get("total_trades")
        value = close * volume if close is not None and volume is not None else None
        items.append({
            "symbol": row.get("symbol"),
            "sector": sector_of(str(row.get("symbol"))),
            "close": close,
            "reference": row.get("reference_price"),
            "percent_change": row.get("percent_change"),
            "volume": volume,
            "trading_value": value,
            "trading_date": row.get("trading_date"),
        })
    source = str(board["source"].iloc[0]) if "source" in board.columns else "daily"
    return {
        "group": "VN30",
        "source": source,
        "updated_at": datetime.now(VN_TZ).isoformat(timespec="seconds"),
        "items": items,
    }


INTRADAY_STEP_MIN = int(os.getenv("INTRADAY_STEP_MIN", "5"))


def vn30_intraday(step_min: int = INTRADAY_STEP_MIN) -> Dict[str, Any]:
    """Đường giá trong phiên của từng mã VN30 cho bản đồ 3D.

    Lấy nến 1 phút, chỉ giữ ngày giao dịch gần nhất của mỗi mã (trước giờ mở cửa là
    phiên hôm trước) và lấy mẫu mỗi `step_min` phút (giữ nến cuối cùng). Mỗi điểm là
    [epoch giây, giá đóng cửa VNĐ].
    """
    import pandas as pd

    from modules.api import vci_client

    symbols = vci_client.symbols_by_group("VN30")
    frames = vci_client.intraday_board(symbols)
    if not frames:
        raise RuntimeError("Vietcap không trả về nến 1 phút cho VN30")

    series = {}
    session_date = None
    for symbol, frame in frames.items():
        closes = frame["close"].dropna()
        if closes.empty:
            continue
        last_day = closes.index[-1].date()
        day = closes[closes.index.date == last_day]
        step = max(1, int(step_min))
        sampled = day.iloc[::step]
        if sampled.index[-1] != day.index[-1]:
            sampled = pd.concat([sampled, day.iloc[[-1]]])
        series[symbol] = [
            [int(VN_TZ.localize(ts.to_pydatetime()).timestamp()), float(px)]
            for ts, px in sampled.items()
        ]
        session_date = max(session_date, last_day) if session_date else last_day
    return {
        "group": "VN30",
        "step_min": step_min,
        "session_date": session_date.isoformat() if session_date else None,
        "updated_at": datetime.now(VN_TZ).isoformat(timespec="seconds"),
        "series": series,
    }


# ---------------------------------------------------------------------------
# Chấm mức tác động của tin
# ---------------------------------------------------------------------------

def impact_from_sentiment(label: str, score: float) -> Dict[str, str]:
    """Fallback khi không gọi được LLM: dùng nhãn/điểm sentiment ingestion đã lưu."""
    label = (label or "").lower()
    try:
        score = float(score)
    except (TypeError, ValueError):
        score = 0.0
    if label.startswith("pos") or (not label.startswith("neg") and score > 0.15):
        direction = "tích cực"
    elif label.startswith("neg") or score < -0.15:
        direction = "tiêu cực"
    else:
        direction = "trung tính"
    mag = abs(score)
    strength = "mạnh" if mag >= 0.6 else "vừa" if mag >= 0.3 else "yếu"
    if direction == "trung tính":
        strength = "yếu"
    return {"direction": direction, "strength": strength, "reason": "", "by": "sentiment"}


IMPACT_PROMPT = """Bạn là chuyên viên phân tích tin tức chứng khoán Việt Nam.
Đánh giá tác động của tin sau tới cổ phiếu {symbols}. Chỉ đánh giá nội dung tin, không khuyến nghị mua/bán.
Trả lời DUY NHẤT một JSON: {{"direction": "tích cực|tiêu cực|trung tính", "strength": "mạnh|vừa|yếu", "reason": "<một câu tiếng Việt, tối đa 25 từ>"}}

Tiêu đề: {title}
Tóm tắt: {summary}"""


def _parse_impact(text: str) -> Optional[Dict[str, str]]:
    match = re.search(r"\{.*\}", text or "", re.S)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except ValueError:
        return None
    direction = str(data.get("direction", "")).strip().lower()
    strength = str(data.get("strength", "")).strip().lower()
    if direction not in DIRECTIONS or strength not in STRENGTHS:
        return None
    return {
        "direction": direction,
        "strength": strength,
        "reason": str(data.get("reason", "")).strip()[:300],
        "by": "llm",
    }


def llm_chat(prompt: str, max_tokens: int = 160) -> Optional[str]:
    """Gọi LLM OpenAI-compatible (vLLM) cùng cấu hình với agent; None nếu lỗi."""
    import requests

    from modules.agent.config import AgentConfig

    cfg = AgentConfig()
    try:
        resp = requests.post(
            f"{cfg.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {cfg.api_key}"},
            json={
                "model": cfg.model_name,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.0,
                "max_tokens": max_tokens,
            },
            timeout=ALERT_LLM_TIMEOUT,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]
    except Exception as exc:  # noqa: BLE001
        logger.warning("Không gọi được LLM: %s", exc)
        return None


def llm_impact(title: str, summary: str, symbols: List[str]) -> Optional[Dict[str, str]]:
    prompt = IMPACT_PROMPT.format(
        symbols=", ".join(symbols), title=title, summary=(summary or "")[:1200]
    )
    content = llm_chat(prompt)
    return _parse_impact(content) if content else None


def score_impact(article: Dict[str, Any]) -> Dict[str, str]:
    if ALERT_USE_LLM:
        scored = llm_impact(article["title"], article.get("summary", ""), article["symbols"])
        if scored:
            return scored
    return impact_from_sentiment(article.get("label", ""), article.get("sentiment", 0.0))


# ---------------------------------------------------------------------------
# Đọc bài mới từ Qdrant
# ---------------------------------------------------------------------------

_PAYLOAD_FIELDS = [
    "title", "url", "summary", "content", "symbols", "time_ts",
    "collected_at_ts", "sentiment", "label",
]


def fetch_new_articles(after_ts: int, limit: int = 256) -> List[Dict[str, Any]]:
    """Các chunk có collected_at_ts > after_ts, gom theo URL (mỗi bài một dòng)."""
    from qdrant_client import QdrantClient, models

    from modules.utils.qdrant_schema import collection_name

    client = QdrantClient(
        host=os.getenv("QDRANT_HOST", "localhost"),
        port=int(os.getenv("QDRANT_PORT", "6333")),
        timeout=10,
        check_compatibility=False,
    )
    points, _ = client.scroll(
        collection_name=collection_name(),
        scroll_filter=models.Filter(must=[
            models.FieldCondition(key="collected_at_ts", range=models.Range(gt=after_ts)),
        ]),
        limit=limit,
        with_payload=_PAYLOAD_FIELDS,
        with_vectors=False,
    )
    return group_articles([p.payload or {} for p in points])


def group_articles(chunks: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    by_url: Dict[str, Dict[str, Any]] = {}
    for c in chunks:
        url = str(c.get("url") or c.get("title") or "").strip()
        if not url:
            continue
        art = by_url.setdefault(url, {
            "url": c.get("url") or "",
            "title": c.get("title") or "",
            "summary": c.get("summary") or c.get("content", "")[:500],
            "symbols": [],
            "time_ts": int(c.get("time_ts") or 0),
            "collected_at_ts": int(c.get("collected_at_ts") or 0),
            "sentiment": float(c.get("sentiment") or 0.0),
            "label": c.get("label") or "neu",
        })
        for s in c.get("symbols") or []:
            if s not in art["symbols"]:
                art["symbols"].append(s)
        art["collected_at_ts"] = max(art["collected_at_ts"], int(c.get("collected_at_ts") or 0))
    return sorted(by_url.values(), key=lambda a: (a["collected_at_ts"], a["time_ts"]))


# ---------------------------------------------------------------------------
# Feed cảnh báo
# ---------------------------------------------------------------------------

class NewsAlertFeed:
    """Giữ các cảnh báo gần nhất; `poll()` an toàn khi nhiều kết nối SSE gọi cùng lúc."""

    def __init__(
        self,
        fetch: Callable[[int], List[Dict[str, Any]]] = fetch_new_articles,
        scorer: Callable[[Dict[str, Any]], Dict[str, str]] = score_impact,
        poll_sec: int = ALERT_POLL_SEC,
        lookback_sec: int = ALERT_LOOKBACK_SEC,
        max_per_poll: int = ALERT_MAX_PER_POLL,
        clock: Callable[[], float] = time.time,
    ):
        self.fetch = fetch
        self.scorer = scorer
        self.poll_sec = poll_sec
        self.max_per_poll = max_per_poll
        self.clock = clock
        self.alerts: deque = deque(maxlen=200)
        self.seen_urls: deque = deque(maxlen=2000)
        self.after_ts = int(clock()) - lookback_sec
        self.next_poll = 0.0
        self.seq = 0
        self._lock = threading.Lock()

    def poll(self) -> None:
        if not self._lock.acquire(blocking=False):
            return  # kết nối khác đang poll
        try:
            now = self.clock()
            if now < self.next_poll:
                return
            self.next_poll = now + self.poll_sec
            try:
                articles = self.fetch(self.after_ts)
            except Exception as exc:  # noqa: BLE001 - Qdrant tắt thì chỉ không có cảnh báo
                logger.warning("Không đọc được tin mới từ Qdrant: %s", exc)
                return
            fresh = [a for a in articles if a["url"] not in self.seen_urls]
            if articles:
                self.after_ts = max(self.after_ts, max(a["collected_at_ts"] for a in articles))
            with_symbols = [a for a in fresh if a["symbols"]]
            for art in with_symbols[-self.max_per_poll:]:
                self.seq += 1
                self.alerts.append({
                    "id": self.seq,
                    "url": art["url"],
                    "title": art["title"],
                    "symbols": art["symbols"],
                    "time_ts": art["time_ts"],
                    "collected_at_ts": art["collected_at_ts"],
                    "impact": self.scorer(art),
                })
            self.seen_urls.extend(a["url"] for a in fresh)
        finally:
            self._lock.release()

    def since(self, last_id: int = 0, limit: int = 50) -> List[Dict[str, Any]]:
        return [a for a in self.alerts if a["id"] > last_id][-limit:]


FEED = NewsAlertFeed()
