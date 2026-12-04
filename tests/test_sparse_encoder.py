import unittest

from modules.utils import sparse_encoder as se


def dot(q, d):
    dv = dict(zip(d["indices"], d["values"]))
    return sum(v * dv.get(i, 0.0) for i, v in zip(q["indices"], q["values"]))


class SparseEncoderTests(unittest.TestCase):
    def test_index_is_stable_and_independent_of_corpus(self):
        # Cùng một từ phải có cùng index ở doc và query, bất kể batch ingest nào.
        doc_a = se.encode_doc("FPT báo lãi kỷ lục")
        doc_b = se.encode_doc("Ngân hàng VCB và FPT")
        idx = se.token_index("fpt")
        self.assertIn(idx, doc_a["indices"])
        self.assertIn(idx, doc_b["indices"])
        self.assertIn(idx, se.encode_query("fpt")["indices"])

    def test_case_and_punctuation_are_normalized(self):
        self.assertEqual(se.tokenize("FPT, Lợi nhuận!"), ["fpt", "lợi", "nhuận"])
        self.assertEqual(se.encode_doc("FPT.")["indices"], se.encode_doc("fpt")["indices"])

    def test_relevant_doc_scores_higher(self):
        q = se.encode_query("lợi nhuận fpt")
        relevant = se.encode_doc("FPT công bố lợi nhuận quý 3 tăng mạnh")
        other = se.encode_doc("Giá thép HPG giảm do nhu cầu yếu")
        self.assertGreater(dot(q, relevant), dot(q, other))
        self.assertEqual(dot(q, other), 0.0)

    def test_query_uses_idf_weights_and_drops_non_positive(self):
        q = se.encode_query("fpt và", idf={"fpt": 2.5, "và": 0.0})
        self.assertEqual(q["indices"], [se.token_index("fpt")])
        self.assertEqual(q["values"], [2.5])

    def test_indices_are_sorted_uint32(self):
        d = se.encode_doc("một hai ba bốn năm sáu bảy")
        self.assertEqual(d["indices"], sorted(d["indices"]))
        self.assertTrue(all(0 <= i <= 0xFFFFFFFF for i in d["indices"]))

    def test_empty_text(self):
        self.assertEqual(se.encode_doc(""), {"indices": [], "values": []})
        self.assertEqual(se.encode_query("  "), {"indices": [], "values": []})


if __name__ == "__main__":
    unittest.main()
