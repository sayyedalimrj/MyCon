import unittest
from .pixel import integrate, regions
import numpy as np


class SurfaceTest(unittest.TestCase):
    def setUp(self):
        self.spec = dict(
            elements={
                "new": dict(
                    activity="T",
                    area=[2.0, 3.0, 5.0],
                    distance_m=[0, 0.07, 0.12],
                    material="custom",
                )
            },
            rules={"custom": ["green"]},
            links=[
                dict(
                    file=str(i),
                    image=str(i),
                    guid="new",
                    idx=[0, 1, 2],
                    uv=[[0, 0], [1, 0], [2, 0]],
                    frame=i,
                    sha256=str(i),
                )
                for i in [3, 65, 125]
            ],
        )
        self.masks = {str(i): np.array([[0, 0, 0]]) for i in [3, 65, 125]}

    def calc(self, **kw):
        return integrate(self.spec, self.masks, ["green", "red", "unknown"], **kw)[0][
            "T"
        ]

    def test_multiple_views_once(self):
        self.assertEqual(self.calc()["supported_m2"], 5.0)
        self.assertEqual(self.calc(distance=0.15)["pct"], 100.0)
        self.assertEqual(self.calc(distance=0.05)["pct"], 20.0)

    def test_conflict(self):
        self.masks["125"][0, 1] = 1
        self.assertEqual(self.calc()["conflict_m2"], 3.0)
        self.assertEqual(self.calc()["pct"], 20.0)

    def test_missing(self):
        self.masks["3"][:] = 2
        self.masks["65"][:] = 2
        self.assertIsNone(self.calc()["pct"])

    def test_same_pixels(self):
        for r in self.spec["links"]:
            r["sha256"] = "same"
        self.assertIsNone(self.calc()["pct"])

    def test_unobservable(self):
        self.spec["rules"] = {}
        self.assertIsNone(self.calc()["pct"])

    def test_invalid_pixel(self):
        self.spec["links"][0]["uv"][0] = [-1, 0]
        with self.assertRaises(ValueError):
            self.calc()

    def test_region(self):
        m = regions((4, 4), [["red", 0, 0, 1, 1]], (2, 2), ["red"])
        self.assertEqual((m == 0).sum(), 4)
        self.assertEqual((m == -1).sum(), 12)
