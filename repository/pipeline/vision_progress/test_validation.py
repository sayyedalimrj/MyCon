import unittest, tempfile, json
from pathlib import Path
from .capture_lock import KEYS, lock, verify
from .validation import geometry, change


class Tests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        d = Path(tmp.name)
        self.files = {k: d / k for k in KEYS}
        for k, f in self.files.items():
            f.write_text(k)
        self.lock = d / "capture.json"
        self.payload = lock("A", "2025-02-01", self.files)
        self.lock.write_text(json.dumps(self.payload))

    def test_change(self):
        self.assertEqual(self.payload, verify(self.lock, self.files))
        for k, f in self.files.items():
            f.write_text("X" * len(k))
            with self.assertRaisesRegex(ValueError, k):
                verify(self.lock, self.files)
            f.write_text(k)

    def test_geometry(self):
        rows = [
            dict(
                id=str(j),
                role="holdout",
                ref_x=x,
                ref_y=y,
                ref_z=z,
                observed_x=x + 0.03,
                observed_y=y,
                observed_z=z,
            )
            for j, (x, y, z) in enumerate([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)])
        ]
        self.assertAlmostEqual(geometry(rows, 0.04)["rmse_m"], 0.03)
        self.assertFalse(geometry(rows, 0.02)["within_rmse"])
        rows[-1]["role"] = "fit"
        with self.assertRaises(ValueError):
            geometry(rows, 0.01)

    def test_change_visibility(self):
        a = self.lock.parent
        b = a / "b"
        b.mkdir()
        self.payload["design_sha256"] = "design"
        self.lock.write_text(json.dumps(self.payload))
        for d, pct in [(a, 50), (b, 40)]:
            (d / "elements.csv").write_text(
                "guid,activity,material,design_m2\ng,t,m,5\n"
            )
            (d / "policy.json").write_text("{}")
            (d / "surface.json").write_text('{"elements":{"g":{"area":[5]}}}')
            (d / "result.json").write_text(
                json.dumps(
                    dict(
                        rows=[
                            dict(
                                activity="t",
                                weight=1,
                                pct=pct,
                                visible_m2=4,
                                design_m2=5,
                            )
                        ]
                    )
                )
            )
        with self.assertRaises(ValueError):
            change(a, a)
        self.payload["captured"] = "2025-02-03"
        self.payload["sha256"]["video"] = "different"
        (b / "capture.json").write_text(json.dumps(self.payload))
        self.assertEqual(change(a, b)["rows"][0]["delta_evidence_pp"], -10)
        for d, value in [(a, 20), (b, 40)]:
            (d / "colour").mkdir()
            (d / "colour" / "result.json").write_text(
                json.dumps({"rows": [{"activity": "t", "pct": value}]})
            )
        row = change(a, b)["rows"][0]
        self.assertEqual(row["reason"], "direction_conflict")
        self.assertFalse(row["auto_approved"])
        self.payload["site"] = "B"
        (b / "capture.json").write_text(json.dumps(self.payload))
        with self.assertRaises(ValueError):
            change(a, b)
