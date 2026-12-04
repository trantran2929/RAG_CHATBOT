import sys
import types
import unittest
from unittest.mock import patch


class RerankerDisabledTests(unittest.TestCase):
    def test_disabled_reranker_keeps_rrf_order(self):
        # RERANKER_ENABLED=0 → services.reranker_services là None.
        services = types.ModuleType("modules.utils.services")
        services.reranker_services = None
        with patch.dict(sys.modules, {"modules.utils.services": services}):
            sys.modules.pop("modules.nodes.reranker", None)
            from modules.nodes import reranker
            from modules.core.state import GlobalState

            state = GlobalState(user_query="tin FPT")
            state.route_to = "rag"
            state.retrieved_docs = [{"id": 1, "score": 0.9}, {"id": 2, "score": 0.5}]
            out = reranker.rerank_documents(state)
        sys.modules.pop("modules.nodes.reranker", None)

        self.assertEqual([d["id"] for d in out.retrieved_docs], [1, 2])
        self.assertEqual(out.llm_status, "reranker_disabled")


if __name__ == "__main__":
    unittest.main()
