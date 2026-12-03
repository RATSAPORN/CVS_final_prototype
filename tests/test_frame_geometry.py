"""Model-free integration checks using labeled synthetic detection tracks."""

import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from prototype.media import MediaInput
from prototype.models import available_models, build_model
from prototype.models.frame_geometry.detections import cache_path, pack_detections
from prototype.models.geometry import NAME
from prototype.models.frame_geometry.solver import solve


class FrameGeometryTest(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.media_path = self.root / "scene.mp4"
        self.media_path.write_bytes(b"synthetic media key")
        self.media = MediaInput("video", self.media_path, 20.0)
        self.prior = "length of ruler = 3 m"
        self.model = build_model(NAME)
        env = patch.dict(os.environ, {"FRAME_GEOMETRY_CACHE": str(self.root), "FRAME_GEOMETRY_URL": ""})
        env.start()
        self.addCleanup(env.stop)

    def save_tracks(self, queries, *tracks):
        boxes = np.stack(tracks, axis=1)[:, :, None, :].astype(np.float32)
        artifact = pack_detections(
            {"queries": queries, "width": 200, "height": 120},
            {"boxes": boxes, "scores": np.full(boxes.shape[:-1], 0.9), "frame_idx": np.arange(len(boxes))},
        )
        path = cache_path(self.media_path, queries)
        path.write_bytes(artifact)
        return path

    def moving_scene(self):
        positions = -18 + np.arange(60)
        boat = np.column_stack([np.maximum(0, positions), np.full(60, 40), positions + 40, np.full(60, 60)])
        ruler = np.tile([130, 80, 160, 90], (60, 1))
        self.save_tracks(["boat", "ruler"], boat, ruler)

    def test_cached_size_and_registry_need_no_detector(self):
        self.save_tracks(["boat", "ruler"], [[10, 10, 50, 20]], [[130, 80, 160, 90]])
        still = MediaInput("image", self.media_path)
        result = self.model.answer(still, self.prior, "What is the length of the boat in cm?")
        self.assertAlmostEqual(result.value, 400)
        self.assertEqual(result.unit, "cm")
        self.assertEqual(result.extra["Detection source"], "cache")
        self.assertIn("stub", available_models())
        self.assertNotIn("torch", sys.modules)
        self.assertNotIn("transformers", sys.modules)

    def test_clipping_filter_reaches_the_numeric_answer(self):
        self.moving_scene()
        result = self.model.answer(self.media, self.prior, "What is the average speed of the boat in m/s?")
        with patch("prototype.models.frame_geometry.solver.solve",
                   side_effect=lambda *args, **kwargs: solve(*args, filter_visibility=False)):
            baseline = self.model.answer(self.media, self.prior, "What is the average speed of the boat in m/s?")
        self.assertLess(abs(result.value - 2.0), abs(baseline.value - 2.0))
        self.assertAlmostEqual(result.value, 2.0, delta=0.15)
        self.assertEqual(result.extra["Visibility filter"]["reason"], "applied")
        self.assertEqual(result.extra["Prior tracks"][0]["n_frames"], 60)

    def test_requested_interval_survives_filter(self):
        self.moving_scene()
        result = self.model.answer(
            self.media, self.prior, "What is the average speed of the boat between 0 s and 2 s in m/s?",
        )
        self.assertEqual(result.extra["Visibility filter"]["reason"], "would_drop_requested_time")
        self.assertLess(result.value, 2.0)

    def test_still_distance(self):
        self.save_tracks(
            ["boat", "pier", "ruler"], [[10, 10, 30, 30]], [[50, 10, 70, 30]], [[130, 80, 160, 90]],
        )
        still = MediaInput("image", self.media_path)
        result = self.model.answer(still, self.prior, "What is the distance between the boat and the pier in m?")
        self.assertAlmostEqual(result.value, 4.0)

    def test_camera_distance_comes_from_supplied_depth(self):
        result = self.model.answer(
            self.media, self.prior, "What is the distance of the boat from the camera in m?", "distance_boat = 11.8 m",
        )
        self.assertAlmostEqual(result.value, 11.8)
        self.assertEqual(result.extra["Detection source"], "supplied depth")

    def test_acceleration_and_its_output_unit(self):
        t = np.arange(60) / 20
        x = 45 + 5 * t**2
        boat = np.column_stack([x, np.full(60, 40), x + 20, np.full(60, 60)])
        ruler = np.tile([130, 80, 160, 90], (60, 1))
        self.save_tracks(["boat", "ruler"], boat, ruler)
        result = self.model.answer(self.media, self.prior, "What is the acceleration of the boat in cm/s²?")
        self.assertAlmostEqual(result.value, 100, places=4)
        self.assertEqual(result.unit, "cm/s^2")

    def test_cache_miss_with_no_worker_explains_what_is_needed(self):
        with self.assertRaisesRegex(ValueError, "No cached detections"):
            self.model.answer(self.media, self.prior, "What is the average speed of the boat in m/s?")


if __name__ == "__main__":
    unittest.main()
