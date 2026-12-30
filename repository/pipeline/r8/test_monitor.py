from monitor import face, coverage, need
import numpy as np
import unittest


class Geometry(unittest.TestCase):
    def test_both(self):
        r = coverage(np.array([[0.03, 0.12, 0.6], [0.06, 0.08, 0.5]]), [1, 2, 1])
        self.assertEqual(list(r.values()), [25, 75, 75, 25])

    def test_face(self):
        p, w = face(dict(center=[-0.05, 1, 1], size=[0.1, 2, 2], material="Block"))
        self.assertAlmostEqual(len(p) * w, 4)
        self.assertTrue(np.all(p[:, 0] == 0))

    def test_corner(self):
        p, w = face(
            dict(center=[0.45, 4.18, 1.3], size=[1, 0.15, 2.6], material="Block")
        )
        np.testing.assert_allclose(p[:, 1], 4.105)

    def test_similarity(self):
        from scale import sim3, apply

        x = np.array([[0, 0, 0], [1, 0, 0], [0, 2, 0], [1, 1, 1]], float)
        y = 1.08 * x[:, [1, 2, 0]] + [0.5, -1, 2]
        np.testing.assert_allclose(apply(x, sim3(x, y, [1, 1, 1, 1])), y, atol=1e-10)

    def test_collinear(self):
        from scale import sim3

        x = np.arange(9).reshape(3, 3)
        with self.assertRaises(ValueError):
            sim3(x, x, [1] * 3)

    def test_evidence(self):
        from visual import estimate

        a = dict(file="frame1", label="block")
        b = dict(file="frame2", label="block")
        self.assertIsNone(estimate("A06", [a, a], 98))
        self.assertIsNone(estimate("A10", [a, b], 98))
        self.assertIsNone(estimate("A06", [a, dict(b, label="unknown")], 98))
        self.assertEqual(estimate("A06", [a, b], 98), 98)

    def test_pinhole(self):
        from locate import projection

        uv, z = projection(
            np.array([[200, 0, 20, 0], [0, 200, 30, 0], [0, 0, 1, 0]]),
            np.array([[0.2, 0.1, 2.0], [0, 0, -1]]),
        )
        np.testing.assert_allclose(uv[0], [40, 40])
        self.assertLess(z[1], 0)

    def test_multiview(self):
        from locate import assess
        from unittest.mock import patch
        from pathlib import Path
        import tempfile, json

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "crops").mkdir()

            def item(i, ix):
                f = str(i) + ".jpg"
                (root / "crops" / f).write_bytes(b"demo")
                return dict(
                    key="A06",
                    frame="f00000000" + str(i) + ".jpg",
                    file=f,
                    indices=ix,
                    guids=["G"],
                    sha256="x",
                    source_hash="y",
                )

            rec = [item(1, [0, 1]), item(2, [1, 2])]
            groups = {
                "A06": (
                    np.zeros((3, 3)),
                    np.array([1.0, 2.0, 1.0]),
                    np.array(["G"] * 3),
                    np.ones(3, bool),
                )
            }
            labels = {
                r["file"]: dict(
                    label="block", reason="observed", sha256="x", source_hash="y"
                )
                for r in rec
            }
            with patch("locate.locate", return_value=(rec, groups)):

                def score():
                    (root / "crop_reviews.json").write_text(json.dumps(labels))
                    return assess(root, root)["summary"]["A06"]["supported_pct"]

                self.assertEqual(score(), 50.0)
                labels["1.jpg"]["source_hash"] = "bad"
                self.assertIsNone(score())
                with patch(
                    "visual.infer", return_value={"label": "block", "reason": "mock"}
                ) as m:
                    self.assertEqual(
                        assess(root, root, "mock")["summary"]["A06"]["supported_pct"],
                        50.0,
                    )
                    self.assertEqual(m.call_count, 2)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            need(False, "mismatch")


if __name__ == "__main__":
    unittest.main()
