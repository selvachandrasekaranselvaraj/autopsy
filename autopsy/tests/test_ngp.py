# test_ngp.py

import unittest
import numpy as np
from autopsy.ngp.calc_ngp import calc_ngp


class TestCalcNGP(unittest.TestCase):
    def test_translation_invariance(self):
        # NGP depends only on displacements, so shifting every frame by the
        # same constant offset must not change it.
        # https://github.com/selvachandrasekaranselvaraj/autopsy/issues/1
        rng = np.random.default_rng(0)
        pos = np.cumsum(rng.normal(size=(40, 6, 3)), axis=0)
        shifted = pos + rng.normal(size=3) * 100

        ngp = calc_ngp(pos)
        ngp_shifted = calc_ngp(shifted)

        np.testing.assert_allclose(ngp[1:], ngp_shifted[1:])

    def test_uniform_drift_matches_closed_form(self):
        # A particle moving by a fixed vector every frame is deterministic
        # (zero variance in |dr|), so alpha2 = 3/5 - 1 = -0.4 at every lag,
        # regardless of the trajectory's origin.
        pos = np.zeros((8, 1, 3))
        pos[:, 0, 0] = 10.0 + np.arange(8)

        ngp = calc_ngp(pos)

        np.testing.assert_allclose(ngp[1:], -0.4)


if __name__ == "__main__":
    unittest.main()
