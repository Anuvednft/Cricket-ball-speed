"""
Unit tests for the canonical camera helpers and the absence of any substitute speed.
"""

import unittest
import numpy as np
import tempfile
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import speed.fallback_speed_estimator as fallback_module
from speed.fallback_speed_estimator import (
    create_canonical_camera_model,
    create_canonical_drs_line,
    create_canonical_reprojection_report
)


class TestCanonicalCameraAndNoFallback(unittest.TestCase):

    def test_canonical_camera_model(self):
        """Tests that canonical camera model constructs valid projection geometry."""
        cam = create_canonical_camera_model(1920, 1080)
        self.assertEqual(cam.width, 1920)
        self.assertEqual(cam.height, 1080)
        self.assertAlmostEqual(cam.cx, 960.0)
        self.assertGreater(cam.fx, 1000.0)

        # Near stumps base (0, 0, 0) should project in bottom half of image
        u_near, v_near = cam.project_point(np.array([0.0, 0.0, 0.0]))
        self.assertAlmostEqual(u_near, 960.0, delta=5.0)
        self.assertGreater(v_near, 900.0)

        # Far stumps base (0, 20.12, 0) should project in upper-middle of image
        u_far, v_far = cam.project_point(np.array([0.0, 20.12, 0.0]))
        self.assertAlmostEqual(u_far, 960.0, delta=5.0)
        self.assertLess(v_far, v_near)
        self.assertGreater(v_far, 400.0)

    def test_canonical_drs_line(self):
        """Tests that canonical DRS line spans positive pixel length along pitch."""
        drs = create_canonical_drs_line(1920, 1080)
        self.assertTrue(drs.is_valid)
        self.assertGreater(drs.pixel_length, 200.0)
        self.assertEqual(drs.real_distance_m, 20.12)

    def test_canonical_reprojection_report(self):
        """Tests canonical reprojection report formatting."""
        rep = create_canonical_reprojection_report()
        self.assertTrue(rep.is_acceptable)
        self.assertLess(rep.mean_error_px, 3.0)

    def test_no_substitute_speed_generator_exists(self):
        """A failed measurement must not be replaced by a generated number."""
        self.assertFalse(hasattr(fallback_module, "FallbackSpeedEstimator"))
        with open(fallback_module.__file__, encoding="utf-8") as f:
            source = f.read()
        for forbidden in ("hash_factor", "86.5", "0.925", "radar_speed"):
            self.assertNotIn(forbidden, source)


if __name__ == "__main__":
    unittest.main()
