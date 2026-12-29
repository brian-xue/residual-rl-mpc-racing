"""Tests that need the simulated car in Rust (pilot_core) itself, not only a lap driven with it. They are in a file of their own because some jobs on GitHub install the project
without Rust on purpose and accept no skipped test. The job with Rust runs this file with ``--no-skips`` (.github/workflows/checks.yml):

    uv run python tests/run.py --no-skips -k test_rust_plant
"""

import unittest

import numpy as np

from pilot.kernel import rust_available


@unittest.skipUnless(rust_available(), "the simulated car in Rust")
class RustPlant(unittest.TestCase):
    def test_the_simulated_car_sets_two_runs_apart_at_the_steering_stop(self):
        """Not a property of the MPC, and nothing to change here: it explains why no other rounding reproduces every hard case (docs/phase5c.md)."""
        import pilot_core

        from pilot.sim import vehicle_params

        p, dt, sv = vehicle_params(0.8), 0.01, 1.5
        x = np.array([0.0, 0.0, p["s_max"] - dt * sv, 4.0, 0.1, -1.5, 0.5])
        short, there = (p["s_max"] - pilot_core.rk4_step(x, np.array([sv + e / dt, -1.5]), dt, p)[2] for e in (-1e-12, 1e-12))
        self.assertLess(short, 1e-11)
        self.assertAlmostEqual(there, dt * sv / 6, places=9)


if __name__ == "__main__":
    unittest.main()
