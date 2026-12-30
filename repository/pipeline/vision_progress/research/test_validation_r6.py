import unittest, tempfile
import numpy as np, pandas as pd
from pathlib import Path
from progress import xml, NS, audit_field
from anchors import estimate, aggregate
from evaluate_dense import fit, surface


class Check(unittest.TestCase):
    def setUp(self):
        self.spans = [
            dict(
                role="fit" if i < 3 else "check",
                scan=1,
                measured_m=v,
                **{"from": 2 * i, "to": 2 * i + 1},
            )
            for i, v in enumerate([2, 2, 9, 2.1])
        ]

    def test_scale(self):
        r = estimate(self.spans)
        self.assertAlmostEqual(r["consensus"]["mae_m"], 0.1)
        self.assertEqual(r["accepted_fit_indices"], [0, 1])

    def test_leakage(self):
        self.spans[-1]["to"] = 0
        with self.assertRaises(ValueError):
            estimate(self.spans)

    def test_ambiguous(self):
        self.spans.pop(0)
        self.assertEqual(estimate(self.spans)["consensus"]["status"], "no_consensus")

    def test_post(self):
        p = np.zeros((200, 3))
        p[:, 2] = np.linspace(0, 2, 200)
        c = np.tile([175, 21, 30], (200, 1))
        self.assertEqual(len(aggregate(p, c)), 1)
        self.assertEqual(len(aggregate(p, c[:, ::-1])), 0)
        p[:, 2] = 0
        self.assertEqual(len(aggregate(p, c)), 0)

    def test_fit(self):
        p = np.eye(3)
        s, R, t = fit(p, p * 2 + 1)
        np.testing.assert_allclose(s * p @ R.T + t, p * 2 + 1)
        with self.assertRaises(ValueError):
            fit(p * 0, p)

    def test_scoring(self):
        self.assertEqual(surface(np.eye(3), np.eye(3))["f1"], 1)
        self.assertEqual(surface(np.eye(3), np.eye(3) + 12)["f1"], 0)

    def test_approval(self):
        df = pd.DataFrame(
            [
                dict(
                    guid="A",
                    activity="X",
                    weight=100.0,
                    unit="m",
                    design=4.0,
                    done=1.0,
                    reference=2.0,
                    approved_by="T",
                    record_id="r",
                    basis_id="test",
                )
            ]
        )
        self.assertEqual(audit_field(df)[1]["mae_pp"], 25)
        for key, val in [
            ("basis_id", "SIM-R1"),
            ("done", 5),
            ("weight", np.nan),
            ("record_id", ""),
            ("reference", np.nan),
        ]:
            with self.assertRaises(ValueError):
                audit_field(df.assign(**{key: val}))

    def test_msp(self):
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "base.xml"
            dest = Path(d) / "review.xml"
            src.write_text(
                f'<Project xmlns="{NS[1:-1]}"><ExtendedAttributes/><Tasks><Task><Start>2026-01-01</Start><ExtendedAttribute><FieldID>188743731</FieldID><Value>X</Value></ExtendedAttribute></Task></Tasks></Project>'
            )
            xml(src, dest, {"X": 0.37}, "research")
            self.assertIn(b"0.37", dest.read_bytes())
            for p, q, v in [(src, src, 1), (dest, src, 1), (src, dest, 101)]:
                with self.assertRaises(ValueError):
                    xml(p, q, {"X": v}, "x")
            with self.assertRaises(ValueError):
                xml(src, dest, {"Y": 1}, "x")


if __name__ == "__main__":
    unittest.main()
