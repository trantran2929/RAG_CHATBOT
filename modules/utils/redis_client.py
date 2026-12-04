"""Tạo Redis client nhẹ (không kéo theo model embedding/reranker như services.py)."""
from __future__ import annotations

import os

import redis


def create_redis_client(db: int = 0) -> redis.Redis:
    host = os.getenv("REDIS_HOST", "localhost")
    port = int(os.getenv("REDIS_PORT", 6379))
    return redis.Redis(
        host=host,
        port=port,
        db=db,
        decode_responses=True,
        socket_connect_timeout=2,
        socket_timeout=5,
    )
