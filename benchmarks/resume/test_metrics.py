import unittest
from math import log2

from metrics import evaluate


class MetricsTests(unittest.TestCase):
    def test_duplicate_source(self):
        m = evaluate("ABC", ["AB"], [1, 3])
        self.assertEqual(m["Recall@1"], 0.5)
        self.assertEqual(m["Complete@1"], 1)
        self.assertEqual(m["nDCG@3"], 1)

    def test_required_sources(self):
        m = evaluate("XAYB", ["A", "B"], [3, 4])
        self.assertEqual(m["RR"], 0.5)
        self.assertEqual(m["Recall@3"], 0.5)
        self.assertEqual(m["Precision@3"], 1/3)
        self.assertAlmostEqual(m["nDCG@3"], 1/(log2(3)+1))
        self.assertEqual(m["EvidenceRecall@3"], 0.5)
        self.assertEqual(m["Complete@3"], 0)
        self.assertEqual(m["Complete@4"], 1)

    def test_shared_chunk(self):
        m = evaluate("AB", ["A", "A"], [1])
        self.assertEqual(m["Recall@1"], 1)
        self.assertEqual(m["Complete@1"], 1)

    def test_miss(self):
        self.assertFalse(any(evaluate("XYZ", ["A"], [3]).values()))

    def test_invalid(self):
        for ranking, groups in [("AA", ["A"]), ("AB", []), ("AB", [""])]:
            with self.assertRaises(ValueError):
                evaluate(ranking, groups, [1])
