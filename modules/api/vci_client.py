"""Client HTTP tối giản cho API công khai của Vietcap (VCI), thay cho thư viện vnstock.

PyPI đã cách ly gói `vnstock` và `vnai` (24–25/09/2026), nên dự án gọi thẳng các
endpoint VCI mà vnstock 3.x vẫn bọc. Endpoint không có SLA: mọi hàm đều raise
`VCIError` khi lỗi để code gọi tự fallback.

Đơn vị: API gap-chart trả giá cổ phiếu theo **VNĐ** (đã kiểm tra trên máy thật,
FPT ≈ 46.800). `history`/`intraday` chia 1000 để giữ quy ước **nghìn đồng** của
vnstock mà `stock_api._stock_prices_to_vnd` đang dựa vào; chỉ số giữ đơn vị **điểm**.
"""

from __future__ import annotations

import os
import time
from datetime import datetime
from typing import Dict, Iterable, List, Optional

import pandas as pd
import pytz
import requests

BASE_URL = os.getenv("VCI_BASE_URL", "https://trading.vietcap.com.vn/api").rstrip("/")
TIMEOUT = float(os.getenv("VCI_TIMEOUT_SECONDS", "15"))
VN_TZ = pytz.timezone("Asia/Ho_Chi_Minh")
HEADERS = {
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "vi-VN,vi;q=0.9,en-US;q=0.8",
    "Content-Type": "application/json",
    "Referer": "https://trading.vietcap.com.vn/",
    "Origin": "https://trading.vietcap.com.vn",
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    ),
}
OHLCV = ["open", "high", "low", "close", "volume"]
INDEX_SYMBOLS = {
    "VNINDEX", "VN30", "VN100", "VNALL", "VNMID", "VNSML", "HNX", "HNXINDEX",
    "HNX30", "UPCOM", "UPCOMINDEX", "UPCOM10", "VNFINLEAD", "VNFINSELECT",
    "VNDIAMOND", "VN30TR",
}


class VCIError(RuntimeError):
    pass


def _request(method: str, path: str, *, json_body=None, params=None, retries: int = 2):
    url = f"{BASE_URL}/{path.lstrip('/')}"
    last = None
    for attempt in range(retries + 1):
        try:
            response = requests.request(
                method, url, headers=HEADERS, json=json_body, params=params, timeout=TIMEOUT
            )
            response.raise_for_status()
            return response.json()
        except (requests.RequestException, ValueError) as exc:
            last = exc
            if attempt < retries:
                time.sleep(0.5 * (attempt + 1))
    raise VCIError(f"VCI {method} {path} lỗi: {last}")


def _to_thousand_vnd(frame: pd.DataFrame, symbol: str) -> pd.DataFrame:
    if symbol.upper() in INDEX_SYMBOLS or frame.empty:
        return frame
    out = frame.copy()
    out[["open", "high", "low", "close"]] = out[["open", "high", "low", "close"]] / 1000.0
    return out


def _parse_ohlc_block(block: dict) -> pd.DataFrame:
    if not isinstance(block, dict) or not block.get("t"):
        return pd.DataFrame(columns=OHLCV)
    times = pd.to_numeric(pd.Series(block["t"]), errors="coerce")
    index = (
        pd.to_datetime(times, unit="s", utc=True).dt.tz_convert(VN_TZ).dt.tz_localize(None)
    )
    frame = pd.DataFrame(
        {
            "open": pd.to_numeric(pd.Series(block.get("o")), errors="coerce").to_numpy(),
            "high": pd.to_numeric(pd.Series(block.get("h")), errors="coerce").to_numpy(),
            "low": pd.to_numeric(pd.Series(block.get("l")), errors="coerce").to_numpy(),
            "close": pd.to_numeric(pd.Series(block.get("c")), errors="coerce").to_numpy(),
            "volume": pd.to_numeric(pd.Series(block.get("v")), errors="coerce").to_numpy(),
        },
        index=pd.DatetimeIndex(index, name="time"),
    )
    return frame[~frame.index.duplicated(keep="last")].sort_index()


def _ohlc(symbols: List[str], time_frame: str, to_ts: int, count_back: int) -> List[dict]:
    payload = {
        "timeFrame": time_frame,
        "symbols": [s.upper() for s in symbols],
        "to": int(to_ts),
        "countBack": int(count_back),
    }
    data = _request("POST", "chart/OHLCChart/gap-chart", json_body=payload)
    if not isinstance(data, list):
        raise VCIError("gap-chart trả về định dạng không hợp lệ")
    return data


def _end_ts(end: Optional[str]) -> int:
    if end:
        end_dt = VN_TZ.localize(datetime.strptime(end, "%Y-%m-%d")).replace(hour=23, minute=59)
    else:
        end_dt = datetime.now(VN_TZ)
    return int(end_dt.timestamp())


def history(symbol: str, start: str, end: Optional[str] = None) -> pd.DataFrame:
    """OHLCV ngày trong [start, end] (YYYY-MM-DD), index là ngày giờ VN không tz."""
    start_dt = datetime.strptime(start, "%Y-%m-%d")
    end_dt = datetime.strptime(end, "%Y-%m-%d") if end else datetime.now()
    # countBack tính theo phiên; dư ra một chút rồi cắt theo ngày.
    count_back = max(5, int((end_dt - start_dt).days * 5 / 7) + 20)
    blocks = _ohlc([symbol], "ONE_DAY", _end_ts(end), count_back)
    frame = _to_thousand_vnd(_parse_ohlc_block(blocks[0] if blocks else {}), symbol)
    frame = frame[(frame.index >= pd.Timestamp(start_dt)) & (frame.index.normalize() <= pd.Timestamp(end_dt))]
    if frame.empty:
        raise VCIError(f"VCI không có lịch sử cho {symbol}")
    return frame


def intraday(symbol: str, minutes: int = 600) -> pd.DataFrame:
    """Nến 1 phút gần nhất (đơn vị như history)."""
    blocks = _ohlc([symbol], "ONE_MINUTE", _end_ts(None), minutes)
    return _to_thousand_vnd(_parse_ohlc_block(blocks[0] if blocks else {}), symbol)


def intraday_board(symbols: Iterable[str], minutes: int = 600) -> Dict[str, pd.DataFrame]:
    """Nến 1 phút của nhiều mã trong một lần gọi (giá theo VNĐ như `price_board`).

    Trả dict mã → DataFrame; mã không có dữ liệu thì bỏ qua.
    """
    symbols = [str(s).strip().upper() for s in symbols if str(s).strip()]
    out: Dict[str, pd.DataFrame] = {}
    for start in range(0, len(symbols), 50):
        chunk = symbols[start:start + 50]
        blocks = _ohlc(chunk, "ONE_MINUTE", _end_ts(None), minutes)
        if not blocks and len(chunk) > 1:
            blocks = [(_ohlc([sym], "ONE_MINUTE", _end_ts(None), minutes) or [{}])[0] for sym in chunk]
        if blocks and all(isinstance(b, dict) and b.get("symbol") for b in blocks):
            pairs = [(str(b["symbol"]).upper(), b) for b in blocks]
        else:
            pairs = list(zip(chunk, blocks))
        for symbol, block in pairs:
            frame = _parse_ohlc_block(block)
            if not frame.empty:
                out[symbol] = frame
    return out


def price_board(symbols: Iterable[str]) -> pd.DataFrame:
    """Bảng giá rút gọn từ 2 nến ngày gần nhất (giá cổ phiếu theo VNĐ, chỉ số theo điểm).

    Cột theo tên mà `stock_api` đang đọc: close_price, reference_price, open_price,
    high_price, low_price, total_trades, percent_change.
    """
    symbols = [str(s).strip().upper() for s in symbols if str(s).strip()]
    rows = []
    for start in range(0, len(symbols), 50):
        chunk = symbols[start:start + 50]
        # countBack=2 trả rỗng trên API thật; lấy dư vài nến rồi dùng 2 nến cuối.
        blocks = _ohlc(chunk, "ONE_DAY", _end_ts(None), 10)
        if not blocks and len(chunk) > 1:
            # Một số trường hợp API không trả lô nhiều mã: gọi lần lượt từng mã.
            blocks = [(_ohlc([sym], "ONE_DAY", _end_ts(None), 10) or [{}])[0] for sym in chunk]
        if blocks and all(isinstance(b, dict) and b.get("symbol") for b in blocks):
            pairs = [(str(b["symbol"]).upper(), b) for b in blocks]
        else:
            pairs = list(zip(chunk, blocks))
        for symbol, block in pairs:
            frame = _parse_ohlc_block(block)
            if frame.empty:
                continue
            last = frame.iloc[-1]
            ref = frame["close"].iloc[-2] if len(frame) > 1 else float("nan")
            rows.append({
                "symbol": symbol,
                "close_price": last["close"],
                "reference_price": ref,
                "open_price": last["open"],
                "high_price": last["high"],
                "low_price": last["low"],
                "total_trades": last["volume"],
                "percent_change": (last["close"] / ref - 1.0) * 100.0 if ref else float("nan"),
                "trading_date": frame.index[-1],
            })
    return pd.DataFrame(rows)


def _first_number(obj: dict, keys: Iterable[str]) -> Optional[float]:
    for key in keys:
        value = obj.get(key) if isinstance(obj, dict) else None
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if number == number and number > 0:  # bỏ NaN và 0 (chưa khớp)
            return number
    return None


def live_board(symbols: Iterable[str]) -> pd.DataFrame:
    """Bảng giá trong phiên từ endpoint bảng giá của Vietcap (`price/symbols/getList`).

    Cùng cột với `price_board` (giá VNĐ) và thêm `source="live"`. Tên trường trong
    JSON chưa có tài liệu nên đọc nhiều tên khả dĩ; nếu endpoint lỗi hoặc không đọc
    được mã nào thì quay về `price_board` (nến ngày, `source="daily"`).
    """
    symbols = [str(s).strip().upper() for s in symbols if str(s).strip()]
    rows = []
    try:
        data = _request("POST", "price/symbols/getList", json_body={"symbols": symbols}, retries=1)
    except VCIError:
        data = None
    for item in data if isinstance(data, list) else []:
        if not isinstance(item, dict):
            continue
        listing = item.get("listingInfo") or {}
        match = item.get("matchPrice") or {}
        symbol = str(listing.get("symbol") or item.get("symbol") or "").upper()
        ref = _first_number(listing, ("refPrice", "referencePrice", "reference")) \
            or _first_number(match, ("refPrice", "referencePrice"))
        price = _first_number(match, ("matchPrice", "price", "lastPrice")) or ref
        if not symbol or price is None:
            continue
        volume = _first_number(match, ("accumulatedVolume", "totalVolume", "accumulatedVol")) or 0.0
        rows.append({
            "symbol": symbol,
            "close_price": price,
            "reference_price": ref if ref is not None else float("nan"),
            "open_price": _first_number(match, ("openPrice", "open")) or float("nan"),
            "high_price": _first_number(match, ("highest", "highPrice", "high")) or float("nan"),
            "low_price": _first_number(match, ("lowest", "lowPrice", "low")) or float("nan"),
            "total_trades": volume,
            "percent_change": (price / ref - 1.0) * 100.0 if ref else float("nan"),
            "trading_date": pd.Timestamp(datetime.now(VN_TZ).replace(tzinfo=None)),
            "source": "live",
        })
    if rows:
        return pd.DataFrame(rows)
    board = price_board(symbols)
    if not board.empty:
        board = board.assign(source="daily")
    return board


def all_symbols() -> pd.DataFrame:
    """Danh sách mã niêm yết: cột symbol, organ_name, exchange, type."""
    data = _request("GET", "price/symbols/getAll")
    frame = pd.DataFrame(data if isinstance(data, list) else [])
    if frame.empty or "symbol" not in frame.columns:
        raise VCIError("getAll không trả về danh sách mã")
    frame = frame.rename(columns={"organName": "organ_name", "board": "exchange"})
    frame["symbol"] = frame["symbol"].astype(str).str.upper().str.strip()
    return frame


def symbols_by_group(group: str) -> List[str]:
    """Thành phần hiện tại của rổ (vd. VN30)."""
    data = _request("GET", "price/symbols/getByGroup", params={"group": group.upper()})
    values = data if isinstance(data, list) else []
    out = []
    for item in values:
        symbol = item.get("symbol") if isinstance(item, dict) else item
        if symbol:
            out.append(str(symbol).strip().upper())
    if not out:
        raise VCIError(f"getByGroup không trả về thành phần {group}")
    return sorted(set(out))


__all__ = [
    "VCIError", "history", "intraday", "intraday_board", "price_board", "live_board", "all_symbols", "symbols_by_group",
]
