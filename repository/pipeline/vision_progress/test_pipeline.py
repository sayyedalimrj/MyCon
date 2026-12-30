from pathlib import Path
import tempfile, unittest, json
import xml.etree.ElementTree as ET
import numpy as np
import cv2
from .measure import measure, msp
from .io_tools import project, frames
from .inference import vocabulary


class General(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.meta = {
            "other": dict(activity="build", material="custom", weight=2, area=[1, 2, 1])
        }
        self.pred = {"x": dict(label="pipe"), "y": dict(label="pipe")}
        self.links = [
            dict(file="x", guid="other", frame=1, idx=[0, 1]),
            dict(file="y", guid="other", frame=6, idx=[1, 2]),
        ]

    def tearDown(self):
        self.tmp.cleanup()

    def calc(self):
        return measure(
            self.meta, self.links, self.pred, {"custom": ["pipe"]}, vocabulary(), 2
        )

    def test_repeated_image(self):
        for item in self.pred.values():
            item["sha256"] = "identical"
        elements, tasks = self.calc()
        self.assertEqual(elements[0]["views"], 1)
        self.assertIsNone(tasks["build"]["estimate_pct"])

    def test_mesh(self):
        from .build_manifest import surface

        v = np.array([[0, 0, 1], [2, 0, 1], [0, 2, 1], [2, 2, 1]])
        f = np.array([[0, 1, 2], [1, 2, 3]])
        pts, areas = surface(v, f, 0.1, 120)
        self.assertEqual(len(pts), 120)
        self.assertAlmostEqual(sum(areas), 4)
        self.assertTrue(np.allclose(np.array(pts)[:, 2], 1))
        self.assertEqual(surface(v, f, 0.1, 120)[0], pts)
        with self.assertRaises(ValueError):
            surface(v * 0, f, 0.1, 120)

    def test_weight(self):
        elements, activities = self.calc()
        self.assertEqual(activities["build"]["estimate_pct"], 50)
        self.meta["second"] = dict(
            activity="build", material="custom", weight=2, area=[1]
        )
        self.assertEqual(self.calc()[1]["build"]["estimate_pct"], 25)

    def test_missing(self):
        self.links = []
        self.assertIsNone(self.calc()[1]["build"]["estimate_pct"])

    def test_duplicate(self):
        self.links[1]["frame"] = 1
        self.assertIsNone(self.calc()[1]["build"]["estimate_pct"])

    def test_disagree(self):
        self.pred["y"] = {"label": "deck"}
        self.assertEqual(self.calc()[0][0]["status"], "mixed")

    def test_msp(self):
        p = self.base / "in.xml"
        s = self.base / "out.xml"
        p.write_text(
            '<Project xmlns="http://schemas.microsoft.com/project"><Tasks><Task><UID>build</UID><PercentComplete>20</PercentComplete><PhysicalPercentComplete>8</PhysicalPercentComplete></Task></Tasks></Project>'
        )
        msp(p, s, self.calc()[1], "UID")
        root = ET.parse(s)
        self.assertEqual(root.findtext(".//{*}PercentComplete"), "20")
        self.assertEqual(root.findtext(".//{*}PhysicalPercentComplete"), "50")
        self.links = []
        msp(p, s, self.calc()[1], "UID")
        self.assertEqual(ET.parse(s).findtext(".//{*}PhysicalPercentComplete"), "8")

    def test_temporal_split(self):
        from .benchmark import folds

        frames = [0, 0, 10, 20, 30, 40, 50, 60, 70, 80, 90]
        hashes = list(range(len(frames)))
        hashes[-1] = hashes[0]
        sources = frames.copy()
        sources[2] = sources[-2]
        used = []
        for train, test in folds(frames, hashes, sources, 11):
            used.extend(test)
            for i in train:
                for j in test:
                    self.assertGreater(abs(frames[i] - frames[j]), 11)
                    self.assertNotEqual(hashes[i], hashes[j])
                    self.assertNotEqual(sources[i], sources[j])
        self.assertEqual(sorted(used), list(range(len(frames))))

    def test_independent_checks(self):
        from .control import control

        p = self.base / "control.json"
        points = np.array([[0, 0, 0], [1, 0, 0], [0, 2, 0]])
        self.assertFalse(control(None)["passed"])
        for shift in (0.01, 0.2):
            p.write_text(
                json.dumps(
                    dict(
                        independent=True,
                        tolerance_m=0.05,
                        registered_m=(points + [shift, 0, 0]).tolist(),
                        surveyed_m=points.tolist(),
                    )
                )
            )
            self.assertEqual(control(p)["passed"], shift < 0.05)
            self.assertAlmostEqual(control(p)["rmse_m"], shift)
        p.write_text(p.read_text().replace("true", "false"))
        with self.assertRaises(ValueError):
            control(p)

    def test_joint(self):
        for r in self.pred.values():
            r.update(clip={"label": "pipe"}, descriptive={"label": "pipe"})
        self.assertEqual(self.calc()[1]["build"]["joint_pct"], 50)
        self.pred["y"]["clip"]["label"] = "wire"
        self.assertIsNone(self.calc()[1]["build"]["joint_pct"])

    def test_controlled_copy(self):
        p = self.base / "in.xml"
        s = self.base / "out.xml"
        p.write_text(
            '<Project xmlns="http://schemas.microsoft.com/project"><Tasks><Task><UID>build</UID><PhysicalPercentComplete>25</PhysicalPercentComplete></Task></Tasks></Project>'
        )
        for passed, share, expected in [
            (False, 90, 25),
            (True, None, 25),
            (True, 20, 25),
            (True, 63, 63),
        ]:
            tasks = {"build": dict(estimate_pct=90, joint_pct=share)}
            msp(p, s, tasks, "UID", dict(passed=passed))
            self.assertEqual(
                int(ET.parse(s).findtext(".//{*}PhysicalPercentComplete")), expected
            )

    def test_prompts(self):
        from .runner import join_passes

        r = dict(sha256="123", model="model", label="pipe")
        q = dict(r, label="tile", clip={"label": "tile"})
        out = join_passes({"f": r}, {"f": q})["f"]
        self.assertEqual(out["label"], "pipe")
        self.assertEqual(out["descriptive"]["label"], "tile")
        self.assertEqual(out["clip"], q["clip"])
        with self.assertRaises(ValueError):
            join_passes({"f": r}, {"f": dict(q, sha256="wrong")})

    def test_comparison(self):
        from .runner import produce
        from .models import digest
        from .io_tools import read

        for k, r in self.pred.items():
            (self.base / k).write_bytes(k.encode())
            r.update(
                sha256=digest(k.encode()),
                clip=dict(label="unknown"),
                model="fixture",
                cue="example",
            )
        produce(
            self.base,
            self.meta,
            self.links,
            self.pred,
            vocabulary(),
            {"custom": ["pipe"]},
            self.base,
            None,
            "UID",
            2,
            [],
        )
        report = read(self.base / "activities.csv")[0]
        self.assertEqual(report["estimate_pct"], "50.0")
        self.assertEqual(report["clip_pct"], "")
        self.assertEqual(report["compared"], "2")
        self.assertEqual(report["agreed"], "0")

    def test_video(self):
        video = self.base / "other.avi"
        w = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 4, (128, 96))
        for i in range(12):
            a = np.zeros((96, 128, 3), np.uint8)
            cv2.circle(a, (64, 48), 30, (230, 200, 30), -1)
            w.write(a)
        w.release()
        self.assertEqual(len(frames(video, self.base, 1)), 3)
        pts = [[i / 10, j / 10, 1] for i in range(-3, 4) for j in range(-3, 4)]
        p = self.base / "manifest.json"
        p.write_text(
            json.dumps(
                dict(
                    elements=[
                        dict(
                            guid="unit-7",
                            activity="99",
                            material="pipe",
                            area=[0.01] * 49,
                            samples=pts,
                            weight=1,
                        )
                    ],
                    cameras=[
                        dict(
                            frame=i,
                            size=[128, 96],
                            P=[[90, 0, 64, 0], [0, 90, 48, 0], [0, 0, 1, 0]],
                        )
                        for i in (0, 7)
                    ],
                )
            )
        )
        m, links = project(video, p, self.base)
        self.assertEqual(len(links), 2)
        self.assertEqual(len(links[0]["idx"]), 49)
        _, dense = project(video, p, self.base, include_uv=True)
        self.assertEqual(len(dense[0]["uv"]), 49)
        self.assertNotIn("uv", links[0])


if __name__ == "__main__":
    unittest.main()
