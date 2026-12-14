"""Independent identities, exceptional points and grid regression tests."""
import unittest

import numpy as np

from reproduce import (LAMBDA, SHIFT, STATES, angle, finite_current, grid_row,
                       ring_row, sample)


class AlignmentTests(unittest.TestCase):
    def test_gaussian_controls(self):
        z = np.array([0.6 + 0.1j, -1.5j, -0.85 - 0.2j])
        for state, centre in (("centred", 0), ("shifted", SHIFT)):
            _, q, j = sample(state, z)
            np.testing.assert_allclose(j, 1j * (z - centre) * np.exp(-abs(z)**2))
            np.testing.assert_allclose(angle(q, j), 0, atol=1e-14)
            np.testing.assert_allclose(angle(q, -j), 0, atol=1e-14)

    def test_two_nodes(self):
        z = np.array([0.3, 0.75j, -0.45j, 1.5j, 0.35 + 0.72j])
        _, q, j = sample("two_nodes", z)
        expected = 0.5 * abs(np.angle(1 + 1 / z**2))
        np.testing.assert_allclose(angle(q, j), expected, atol=1e-14)
        np.testing.assert_allclose(angle(q, j)[:4], [0, np.pi / 2, np.pi / 2, 0])
        psi, q, j = sample("two_nodes", np.array([-1, 1, 0, -1j, 1j]))
        self.assertTrue(np.all(psi[:2] == 0))
        self.assertTrue(np.all(~np.isfinite(q[:2])))
        self.assertEqual(j[2], 0)
        self.assertTrue(np.all(q[3:] == 0))

    def test_contours(self):
        for d in np.arange(15, 90, 15) * np.pi / 180:
            t = np.linspace(d, np.pi / 2, 102)[1:-1]
            z = np.sqrt(np.sin(2 * (t - d)) / np.sin(2 * d)) * np.exp(1j * t)
            _, q, j = sample("two_nodes", z)
            np.testing.assert_allclose(angle(q, j), d, atol=2e-13)

    def test_anisotropic(self):
        t = 2 * np.pi * np.arange(49152) / 49152
        for r in (0.01, 1.5):
            z = r * np.exp(1j * t)
            _, q, j = sample("anisotropic", z)
            np.testing.assert_allclose(j, 1j * z * (1 - LAMBDA**2) * np.exp(-r**2))
            error = angle(q, j)
            limit = abs(np.angle(1 + LAMBDA * np.exp(-2j * t)))
            np.testing.assert_allclose(error, limit, atol=1e-14)
            self.assertAlmostEqual(max(error), np.arcsin(LAMBDA), places=11)
            self.assertAlmostEqual(np.mean(np.sin(error)), 2 * LAMBDA / np.pi, places=7)

    def test_finite_current(self):
        for state in STATES:
            errors = []
            for n in (41, 81):
                x = np.linspace(-1.5, 1.5, n)
                z = x[None, :] + 1j * x[:, None]
                psi, _, exact = sample(state, z)
                errors.append(np.max(abs(finite_current(psi, x[1] - x[0]) - exact)))
            self.assertLess(errors[1], 0.30 * errors[0])

    def test_grid_table(self):
        expected = [(153436, 0.0001008241), (153246, 0.0001109932),
                    (159824, 0.1166045259), (154096, 0.3351894835)]
        for state, (count, alpha) in zip(STATES, expected, strict=True):
            row = grid_row(state, 401)
            self.assertEqual(row["retained"], count)
            self.assertAlmostEqual(row["alpha_fd"], alpha, places=9)

    def test_perturbed_limit(self):
        coarse = ring_row(2.0**-9)
        fine = ring_row(2.0**-11)
        self.assertAlmostEqual(fine["mean_sine"], 1 / np.pi, places=5)
        self.assertLess(abs(fine["maximum_deg"] - 30.0), 0.03)
        self.assertLess(fine["sup_difference_deg"], 0.26 * coarse["sup_difference_deg"])


if __name__ == "__main__":
    unittest.main()
