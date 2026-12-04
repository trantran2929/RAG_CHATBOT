"""Schema collection Qdrant cho tin tức (dense + sparse), tách riêng để test
được mà không cần nạp model.

- dense_vector: COSINE, kích thước = chiều của model embedding (bge-m3: 1024).
- sparse_vector: modifier IDF, để Qdrant tự tính IDF trên toàn collection
  (doc lưu phần TF kiểu BM25, query gửi trọng số 1.0; xem sparse_encoder.py).
"""
from __future__ import annotations

import os

from qdrant_client import models

DENSE_VECTOR = "dense_vector"
SPARSE_VECTOR = "sparse_vector"
DEFAULT_COLLECTION = "cafef_articles"


class CollectionSchemaMismatch(RuntimeError):
    """Collection đã tồn tại nhưng không khớp model embedding hiện tại."""


def collection_name() -> str:
    return os.getenv("QDRANT_COLLECTION", DEFAULT_COLLECTION)


def create_collection(client, name: str, dense_dim: int) -> None:
    client.create_collection(
        collection_name=name,
        vectors_config={
            DENSE_VECTOR: models.VectorParams(size=dense_dim, distance=models.Distance.COSINE),
        },
        sparse_vectors_config={
            SPARSE_VECTOR: models.SparseVectorParams(modifier=models.Modifier.IDF),
        },
    )


def _existing_schema(client, name: str):
    params = client.get_collection(name).config.params
    vectors = params.vectors or {}
    dense = vectors.get(DENSE_VECTOR) if isinstance(vectors, dict) else None
    sparse = (params.sparse_vectors or {}).get(SPARSE_VECTOR)
    dim = getattr(dense, "size", None)
    modifier = getattr(sparse, "modifier", None)
    return dim, modifier


def ensure_collection(client, name: str, dense_dim: int) -> str:
    """Tạo collection nếu chưa có. Nếu đã có mà khác schema thì báo lỗi rõ ràng
    thay vì để Qdrant từ chối từng lần upsert/search.

    Trả về "created" hoặc "ok".
    """
    if not client.collection_exists(name):
        create_collection(client, name, dense_dim)
        return "created"

    dim, modifier = _existing_schema(client, name)
    if dim != dense_dim or modifier != models.Modifier.IDF:
        raise CollectionSchemaMismatch(
            f"Collection `{name}` có dense size={dim}, sparse modifier={modifier}; "
            f"model embedding hiện tại cần size={dense_dim} và modifier=IDF. "
            "Chạy `python -m modules.ingestion.reindex` để tạo lại collection và "
            "embed lại dữ liệu đang có."
        )
    return "ok"
