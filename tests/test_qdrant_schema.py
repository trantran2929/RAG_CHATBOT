import json
import os
import tempfile
import types
import unittest
from unittest.mock import patch

from qdrant_client import models

from modules.ingestion import reindex as reindex_mod
from modules.ingestion import scheduler
from modules.utils import qdrant_schema


class FakeClient:
    def __init__(self, existing=None, points=None):
        self.existing = dict(existing or {})  # name -> (dim, modifier)
        self.points = list(points or [])
        self.created = []
        self.deleted = []

    def collection_exists(self, name):
        return name in self.existing

    def create_collection(self, collection_name, vectors_config, sparse_vectors_config):
        dim = vectors_config[qdrant_schema.DENSE_VECTOR].size
        modifier = sparse_vectors_config[qdrant_schema.SPARSE_VECTOR].modifier
        self.existing[collection_name] = (dim, modifier)
        self.created.append((collection_name, dim, modifier))

    def get_collection(self, name):
        dim, modifier = self.existing[name]
        params = types.SimpleNamespace(
            vectors={qdrant_schema.DENSE_VECTOR: types.SimpleNamespace(size=dim)},
            sparse_vectors={qdrant_schema.SPARSE_VECTOR: types.SimpleNamespace(modifier=modifier)},
        )
        return types.SimpleNamespace(config=types.SimpleNamespace(params=params))

    def delete_collection(self, name):
        self.existing.pop(name, None)
        self.deleted.append(name)

    def scroll(self, collection_name, limit, offset=None, **kwargs):
        start = offset or 0
        chunk = self.points[start:start + limit]
        nxt = start + limit if start + limit < len(self.points) else None
        return chunk, nxt


def point(pid, content="nội dung", ts=100):
    return types.SimpleNamespace(id=pid, payload={"id": pid, "content": content, "time_ts": ts})


class EnsureCollectionTests(unittest.TestCase):
    def test_creates_missing_collection_with_idf_sparse(self):
        c = FakeClient()
        self.assertEqual(qdrant_schema.ensure_collection(c, "news", 1024), "created")
        self.assertEqual(c.created, [("news", 1024, models.Modifier.IDF)])

    def test_matching_collection_is_ok(self):
        c = FakeClient(existing={"news": (1024, models.Modifier.IDF)})
        self.assertEqual(qdrant_schema.ensure_collection(c, "news", 1024), "ok")
        self.assertEqual(c.created, [])

    def test_old_minilm_collection_raises_with_reindex_hint(self):
        c = FakeClient(existing={"news": (384, None)})
        with self.assertRaises(qdrant_schema.CollectionSchemaMismatch) as ctx:
            qdrant_schema.ensure_collection(c, "news", 1024)
        self.assertIn("modules.ingestion.reindex", str(ctx.exception))

    def test_collection_name_from_env(self):
        with patch.dict(os.environ, {"QDRANT_COLLECTION": "abc"}):
            self.assertEqual(qdrant_schema.collection_name(), "abc")
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(qdrant_schema.collection_name(), "cafef_articles")


class ReindexTests(unittest.TestCase):
    def test_backs_up_deletes_and_reloads_all_docs(self):
        pts = [point(f"id{i}") for i in range(5)] + [point("empty", content="")]
        c = FakeClient(existing={"news": (384, None)}, points=pts)
        loaded = {}

        def fake_loader(docs, name):
            loaded["docs"], loaded["name"] = docs, name
            return len(docs)

        with tempfile.TemporaryDirectory() as tmp:
            backup = os.path.join(tmp, "b.json")
            stats = reindex_mod.reindex(client=c, name="news", backup_path=backup, loader=fake_loader)
            with open(backup, encoding="utf-8") as f:
                self.assertEqual(len(json.load(f)), 5)

        self.assertEqual(stats, {"docs": 5, "upserted": 5})
        self.assertEqual(c.deleted, ["news"])
        self.assertEqual(loaded["name"], "news")
        self.assertEqual([d["id"] for d in loaded["docs"]], [f"id{i}" for i in range(5)])

    def test_scroll_paginates(self):
        c = FakeClient(points=[point(i) for i in range(600)])
        self.assertEqual(len(reindex_mod.scroll_all_payloads(c, "news", batch_size=256)), 600)

    def test_from_backup_skips_scroll(self):
        c = FakeClient()
        with tempfile.TemporaryDirectory() as tmp:
            backup = os.path.join(tmp, "b.json")
            with open(backup, "w", encoding="utf-8") as f:
                json.dump([{"id": "x", "content": "c", "time_ts": 1}], f)
            stats = reindex_mod.reindex(
                client=c, name="news", from_backup=backup, loader=lambda d, n: len(d)
            )
        self.assertEqual(stats, {"docs": 1, "upserted": 1})


class SchedulerMissingCollectionTests(unittest.TestCase):
    def test_missing_collection_means_no_existing_ids(self):
        with patch.object(scheduler, "_get_qdrant_client", return_value=FakeClient()):
            self.assertEqual(scheduler._get_existing_ids_from_qdrant("news"), set())


if __name__ == "__main__":
    unittest.main()
