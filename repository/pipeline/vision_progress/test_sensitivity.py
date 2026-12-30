import unittest
import numpy as np
from .sensitivity import ablate, metrics


class Evaluation(unittest.TestCase):
    def test_exclusion(self):
        rows = [
            dict(
                frame=i * 100,
                sha256=str(i),
                source_hash=str(i),
                file=str(i),
                reference=str(i % 2),
            )
            for i in range(10)
        ]
        ids = [{str(i % 2)} for i in range(10)]
        ablate(np.eye(2)[np.arange(10) % 2], rows, ids, 45)
        for i, r in enumerate(rows):
            j = int(r["disjoint_example"])
            self.assertTrue(ids[i].isdisjoint(ids[j]))
            self.assertFalse(r["disjoint_available"])
            self.assertNotEqual(i // 2, j // 2)
        self.assertEqual(metrics(rows, "time")["macro_f1"], 1)
        self.assertEqual(metrics(rows, "disjoint")["macro_f1"], 0)

    def test_no_candidates(self):
        rows = [
            dict(
                frame=i * 10,
                sha256=str(i),
                source_hash=str(i),
                file=str(i),
                reference="wall",
            )
            for i in range(5)
        ]
        ablate(np.eye(5), rows, [{"same"}] * 5, 1)
        self.assertEqual(metrics(rows, "disjoint")["available"], 0)
        self.assertTrue(all(not r["disjoint_example"] for r in rows))
