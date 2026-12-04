"""Tạo lại collection Qdrant với schema/model embedding hiện tại và embed lại dữ liệu.

Dùng khi đổi model embedding (vd. MiniLM 384 chiều -> bge-m3 1024 chiều) hoặc đổi
schema sparse. Các bước:
  1. Đọc toàn bộ payload đang có trong collection.
  2. Ghi bản sao lưu JSON (để chạy lại bằng --from-backup nếu bước sau lỗi).
  3. Xoá collection cũ.
  4. Nạp services (tạo collection mới đúng schema) và upsert lại qua loader.

Chạy:
    python -m modules.ingestion.reindex --yes
    python -m modules.ingestion.reindex --from-backup reindex_backup.json --yes
"""
from __future__ import annotations

import argparse
import json
import os
from typing import Callable, Dict, List, Optional

from modules.utils import qdrant_schema


def _client():
    from qdrant_client import QdrantClient

    return QdrantClient(
        host=os.getenv("QDRANT_HOST", "localhost"),
        port=int(os.getenv("QDRANT_PORT", "6333")),
    )


def scroll_all_payloads(client, name: str, batch_size: int = 256) -> List[Dict]:
    docs: List[Dict] = []
    offset = None
    while True:
        points, offset = client.scroll(
            collection_name=name,
            limit=batch_size,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        for p in points:
            payload = dict(p.payload or {})
            payload.setdefault("id", str(p.id))
            if payload.get("content") and "time_ts" in payload:
                docs.append(payload)
        if not offset:
            break
    return docs


def _default_loader(docs: List[Dict], collection_name: str) -> int:
    # Import muộn: services nạp model và tạo collection mới đúng schema.
    from modules.ingestion.loader import load_to_vector_db

    return load_to_vector_db(docs, collection_name=collection_name)


def reindex(
    client=None,
    name: Optional[str] = None,
    backup_path: str = "reindex_backup.json",
    from_backup: Optional[str] = None,
    loader: Callable[[List[Dict], str], int] = _default_loader,
) -> Dict[str, int]:
    client = client or _client()
    name = name or qdrant_schema.collection_name()

    if from_backup:
        with open(from_backup, "r", encoding="utf-8") as f:
            docs = json.load(f)
    else:
        docs = scroll_all_payloads(client, name) if client.collection_exists(name) else []
        with open(backup_path, "w", encoding="utf-8") as f:
            json.dump(docs, f, ensure_ascii=False)
        print(f"[Reindex] Đã sao lưu {len(docs)} doc vào {backup_path}")

    if client.collection_exists(name):
        client.delete_collection(name)
        print(f"[Reindex] Đã xoá collection `{name}`")

    upserted = loader(docs, name) if docs else 0
    print(f"[Reindex] Đã nạp lại {upserted}/{len(docs)} doc vào `{name}`")
    return {"docs": len(docs), "upserted": int(upserted)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--yes", action="store_true", help="Xác nhận xoá và tạo lại collection")
    parser.add_argument("--backup", default="reindex_backup.json")
    parser.add_argument("--from-backup", default=None)
    args = parser.parse_args()
    if not args.yes:
        parser.error("Lệnh này xoá collection hiện tại. Thêm --yes để xác nhận.")
    reindex(backup_path=args.backup, from_backup=args.from_backup)


if __name__ == "__main__":
    main()
