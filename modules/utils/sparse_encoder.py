"""Sparse vector kiểu BM25 với chỉ số token ỔN ĐỊNH (hash), dùng chung cho
ingestion (doc) và chatbot (query).

Trước đây index của sparse vector là vị trí token trong vocab của BM25 được fit
lại theo từng batch ingest (và fit riêng ở tiến trình chatbot), nên cùng một từ
có index khác nhau giữa doc và query -> tìm kiếm sparse gần như ngẫu nhiên.
Ở đây index = crc32(token), không phụ thuộc corpus:

- Doc:   trọng số = phần TF của BM25 (k1, b, độ dài doc / avgdl).
- Query: trọng số 1.0 (hoặc IDF nếu truyền bảng idf).

Collection tạo với sparse modifier=IDF nên Qdrant tự nhân IDF khi tìm kiếm;
điểm query·doc khi đó xấp xỉ điểm BM25.
"""
from __future__ import annotations

import re
import unicodedata
import zlib
from collections import Counter
from typing import Dict, List, Mapping, Optional

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)

BM25_K1 = 1.2
BM25_B = 0.75
# Ingestion cắt bài thành chunk tối đa 400 từ.
DEFAULT_AVGDL = 250.0


def tokenize(text: str) -> List[str]:
    text = unicodedata.normalize("NFC", text or "").lower()
    return _TOKEN_RE.findall(text)


def token_index(token: str) -> int:
    # Qdrant yêu cầu index sparse là uint32.
    return zlib.crc32(token.encode("utf-8")) & 0xFFFFFFFF


def _pack(weights: Dict[int, float]) -> Dict[str, list]:
    indices = sorted(weights)
    return {"indices": indices, "values": [float(weights[i]) for i in indices]}


def encode_doc(
    text: str,
    k1: float = BM25_K1,
    b: float = BM25_B,
    avgdl: float = DEFAULT_AVGDL,
) -> Dict[str, list]:
    tokens = tokenize(text)
    if not tokens:
        return {"indices": [], "values": []}
    norm = k1 * (1 - b + b * len(tokens) / max(avgdl, 1.0))
    weights: Dict[int, float] = {}
    for tok, tf in Counter(tokens).items():
        idx = token_index(tok)
        weights[idx] = weights.get(idx, 0.0) + tf * (k1 + 1) / (tf + norm)
    return _pack(weights)


def encode_query(text: str, idf: Optional[Mapping[str, float]] = None) -> Dict[str, list]:
    weights: Dict[int, float] = {}
    for tok in set(tokenize(text)):
        w = float(idf.get(tok, 1.0)) if idf else 1.0
        if w <= 0:
            continue
        idx = token_index(tok)
        weights[idx] = weights.get(idx, 0.0) + w
    return _pack(weights)
