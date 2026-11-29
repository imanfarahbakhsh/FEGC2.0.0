"""Check that the code reproduces the numbers quoted in the paper.

Run with the standard library only:   python -m unittest discover -s tests -v
(pytest also works if it is installed:  python -m pytest tests)
"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir))

from fegc import circular, kmax_rect, rectangular  # noqa: E402

H = np.sqrt(3.0) / 2.0


class RectangularDuct(unittest.TestCase):
    def test_square_duct_focus(self):
        zb, _ = rectangular.primary_max(1.0)
        self.assertAlmostEqual(zb, 0.637018, places=5)

    def test_focus_tends_to_plane_poiseuille(self):
        zb, _ = rectangular.primary_max(10.0)
        self.assertAlmostEqual(zb, 1 / np.sqrt(3), delta=2e-4)

    def test_critical_reynolds_numbers_for_kc_380(self):
        expected = {1: 1574, 1.5: 1424, 2: 1450, 3: 1619, 4: 1788, 5: 1920, 10: 2243}
        for beta, re_c in expected.items():
            with self.subTest(beta=beta):
                c = kmax_rect.c_of_beta(beta)
                self.assertAlmostEqual(380.0 / c, re_c, delta=1.5)

    def test_planar_limit(self):
        self.assertAlmostEqual(1 / (4 * np.sqrt(3)), 0.144338, places=6)
        self.assertAlmostEqual(380 * 4 * np.sqrt(3), 2633, delta=1)

    def test_coefficient_maximum_near_beta_1p6(self):
        betas = np.linspace(1.2, 2.2, 41)
        c = [kmax_rect.c_of_beta(b) for b in betas]
        self.assertAlmostEqual(betas[int(np.argmax(c))], 1.6, delta=0.1)
        self.assertAlmostEqual(max(c), 0.267, delta=0.001)


class CircularPipe(unittest.TestCase):
    def test_kmax_and_position(self):
        self.assertAlmostEqual(circular.K_OVER_RE_MAX, 1 / (3 * np.sqrt(3)), places=12)
        xi = np.linspace(0, 1, 200001)
        self.assertAlmostEqual(xi[np.argmax(circular.k_over_re(xi))], 0.57735, places=4)

    def test_critical_reynolds_numbers(self):
        for kc, re_c in ((380, 1975), (385, 2001), (389, 2021), (404, 2099)):
            with self.subTest(kc=kc):
                self.assertAlmostEqual(circular.critical_reynolds(kc), re_c, delta=0.6)


class EquilateralTriangle(unittest.TestCase):
    @staticmethod
    def kn(y, z):
        """K / Re_p = f |grad f| / 12 with f = (h - z)(z^2 - 3 y^2), side a = 1."""
        f = (H - z) * (z**2 - 3 * y**2)
        fy = -6 * y * (H - z)
        fz = -(z**2 - 3 * y**2) + 2 * z * (H - z)
        return abs(f) * np.hypot(fy, fz) / 12.0

    def test_focus_and_coefficient(self):
        z = np.linspace(0.05, H - 0.01, 400001)
        k = self.kn(0.0 * z, z)
        # the primary maximum on the altitude y = 0 is at z/h = (10 + sqrt(10)) / 15
        zf = (10 + np.sqrt(10)) / 15 * H
        self.assertAlmostEqual(self.kn(0.0, zf), float(np.max(k)), delta=1e-9)
        c_dh = 80 * np.sqrt(3) * self.kn(0.0, zf)        # K_max / Re_Dh
        self.assertAlmostEqual(c_dh, 0.29448, places=5)

    def test_critical_reynolds_numbers(self):
        c_dh = 0.29448
        for kc, re_c in ((380, 1290), (385, 1307), (389, 1321), (404, 1372)):
            with self.subTest(kc=kc):
                self.assertAlmostEqual(kc / c_dh, re_c, delta=1.0)


if __name__ == "__main__":
    unittest.main()
