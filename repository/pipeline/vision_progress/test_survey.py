import unittest

import numpy as np

from .evidence import evidence, summarize
from .visible import visible


class TestEvidence(unittest.TestCase):
    def setUp(self):
        self.spec = dict(
            elements={
                "g": dict(
                    activity="job",
                    material="metal",
                    distance_m=[0.02, 0.08, 0.2, 0.04],
                    area=[2, 3, 4, 1],
                )
            },
            rules={"metal": ["beam"]},
            links=[
                dict(
                    guid="g",
                    image=str(i),
                    frame=i,
                    sha256=str(i),
                    idx=list(range(4)),
                    uv=[[j, 0] for j in range(4)],
                )
                for i in [0, 60, 125]
            ],
        )
        self.m = {str(i): np.array([[0, 0, 0, 2]]) for i in [0, 60, 125]}
        self.labels = ["beam", "deck", "unknown"]

    def test_conflict(self):
        self.m["125"][0, 1] = 1
        d, s = evidence(self.spec, self.m, self.labels)
        self.assertEqual(list(s["g"]), [3, 2, 0, 1])
        self.assertEqual(summarize(d, {"job": 25})["weighted"], 20)

    def test_unsupported(self):
        self.spec["rules"] = {}
        d, s = evidence(self.spec, self.m, self.labels)
        r = summarize(d, {"job": 1})
        self.assertIsNone(r["rows"][0]["pct"])
        self.assertEqual(r["semantic_ceiling"], 0)

    def test_duplicate(self):
        for l in self.spec["links"]:
            l["sha256"] = "same"
        self.assertFalse(evidence(self.spec, self.m, self.labels)[1]["g"].any())

    def test_bad_point(self):
        self.spec["links"][0]["uv"][0] = [4, 0]
        with self.assertRaises(ValueError):
            evidence(self.spec, self.m, self.labels)

    def test_occlusion(self):
        xyz = np.array(
            [[x / 100, y / 100, 1] for x in range(-5, 6) for y in range(-5, 6)]
        )
        camera = dict(
            frame=0,
            image="x",
            sha256="x",
            size=[40, 40],
            P=[[100, 0, 20, 0], [0, 100, 20, 0], [0, 0, 1, 0]],
        )
        v = visible(
            xyz,
            dict(
                g=dict(
                    activity="task",
                    material="wall",
                    area=[1, 1],
                    samples=[[0, 0, 1], [0, 0, 2]],
                )
            ),
            [camera],
        )
        self.assertEqual(v["links"][0]["idx"], [0])
