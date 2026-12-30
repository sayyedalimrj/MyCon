import unittest
from control import fit, robust, apply, survey, distances
from locate import locate, rot, posts
import numpy as np


class Geometry(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(42).normal(size=(7, 3))
        self.y = self.x @ rot(42).T * 1.78 + [7, 3, 4]

    def test_exact(self):
        m = fit(self.x, self.y)
        self.assertAlmostEqual(m[0], 1.78)
        np.testing.assert_allclose(apply(self.x, m), self.y)

    def test_scale(self):
        self.assertEqual(distances([[2, 4], [1, 2], [4, 100]])["excluded"], [2])
        for x in ([[0, 0], [1, 2]], [[1, 2]], [[1, 2], [1, 3]], [[1, 2], [1, np.nan]]):
            with self.assertRaises(ValueError):
                distances(x)

    def test_proper(self):
        self.assertAlmostEqual(np.linalg.det(fit(self.x, -self.y)[1]), 1.0)

    def test_outlier(self):
        self.y[0] += 100
        m, ok = robust(self.x, self.y)
        self.assertEqual(ok.sum(), 6)
        self.assertAlmostEqual(m[0], 1.78)

    def test_degenerate(self):
        for x in [np.ones((4, 3)), np.arange(12).reshape(4, 3), self.x[:2]]:
            with self.assertRaises(ValueError):
                fit(x, x)

    def test_external(self):
        events = [
            dict(
                valid_mycon_anchor=True,
                anchor=str(i),
                project="A",
                crs="L",
                marker_pose_arcore_tx_ty_tz_qx_qy_qz_qw=a.tolist() + [0, 0, 0, 1],
                anchor_xyz_m=b.tolist(),
                marker_reprojection_error_px=1,
            )
            for i, (a, b) in enumerate(zip(self.x, self.y))
        ] * 3
        q = survey(events, "A", "L", ["5", "6"])
        self.assertTrue(q["within_tolerance"])
        events[6]["anchor_xyz_m"][1] += 1
        z = survey(events, "A", "L", ["5", "6"])
        self.assertFalse(z["within_tolerance"])
        self.assertEqual(q["scale"], z["scale"])
        with self.assertRaises(ValueError):
            survey(events, "A", "L", ["missing"])

    def test_red_floor(self):
        a = np.zeros((600, 3))
        self.assertEqual(len(posts(a)), 0)

    def test_duplicate_room(self):
        x = np.random.default_rng(3).uniform([0, 0, 0], [3, 4, 3], (8000, 3))
        for i in range(6):
            x[i::6, i % 3] = [0, 0, 0, 3, 4, 3][i]
        opts = [dict(id=k, size_m=[3, 4, 3], steel_xy_m=[]) for k in ["a", "b"]]
        self.assertEqual(locate(x, np.empty((0, 3)), opts)["status"], "ambiguous")


class Bridge(unittest.TestCase):
    def test_mapping(self):
        from field_bridge import bind, reconcile

        row = dict(project="P", crs="L", floor="", anchor="1", activity_id="a", plan=10)
        tasks = [dict(activity_id="a", wbs_code="1.1", activity_name="Wall")]
        plan = bind([row], tasks)
        ev = dict(
            **plan[0],
            observed_pct=22,
            planned_pct=10,
            variance_pp=12,
            status="manual_review_only",
            saved_utc_ms=1,
        )
        ledger = dict(activities=[dict(id="a", evidence_pct=None)])
        self.assertIsNone(
            list(reconcile(plan, [ev], tasks, ledger))[0]["visual_support"]
        )
        with self.assertRaises(ValueError):
            bind([row, row], tasks)
        ev["planned_pct"] = 20
        with self.assertRaises(ValueError):
            list(reconcile(plan, [ev], tasks, ledger))
