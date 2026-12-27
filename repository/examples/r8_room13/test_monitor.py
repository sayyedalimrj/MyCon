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

    def test_invalid(self):
        with self.assertRaises(ValueError):
            need(False, "mismatch")


if __name__ == "__main__":
    unittest.main()
