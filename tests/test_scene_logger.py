"""Rerun scene logger: timeline, rendered/GT views, 3D Gaussians and paths."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.flow_droid.visualization.contracts import (
    GaussianSnapshot,
    KeyframeSnapshot,
)
from src.flow_droid.visualization.scene_logger import (
    SceneLogger,
    VisualizationConfig,
    VisualizationError,
)


def pose(x=0.0, y=0.0, z=0.0):
    c2w = np.eye(4)
    c2w[:3, 3] = [x, y, z]
    return c2w


def gaussians(count=2):
    return GaussianSnapshot(
        means=np.array([[0.0, 0.0, 0.5], [0.1, 0.0, 0.5]][:count]),
        scales=np.full((count, 3), 0.02, dtype=np.float32),
        rotations_xyzw=np.tile(
            np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), (count, 1)
        ),
        colors=np.tile(
            np.array([0.8, 0.2, 0.1], dtype=np.float32), (count, 1)
        ),
        opacities=np.full((count,), 0.9, dtype=np.float32),
    )


def snapshot(frame_id=0, *, gt=True, uncertainty=True):
    image = np.zeros((4, 5, 3), dtype=np.uint8)
    depth = np.full((4, 5), 1.5, dtype=np.float32)
    return KeyframeSnapshot(
        frame_id=frame_id,
        keyframe_id=frame_id,
        sensor_time=100.0 + frame_id,
        time_base="seconds",
        input_rgb=image,
        input_depth=depth,
        rendered_rgb=image.copy(),
        rendered_depth=depth.copy(),
        rendered_opacity=np.ones((4, 5), dtype=np.float32),
        uncertainty=np.ones((2, 3), dtype=np.float32) if uncertainty else None,
        estimated_c2w=pose(0.1 * frame_id),
        gt_c2w=pose(0.2 * frame_id) if gt else None,
        gaussians=gaussians(),
        valid_depth_ratio=1.0,
        timings_ms={"snapshot": 1.0, "render": 2.0},
    )


class FakeEntity:
    def __init__(self, kind, *args, **kwargs):
        self.kind = kind
        self.args = args
        self.kwargs = kwargs


class FakeRR:
    def __init__(self):
        self.calls = []
        self.logs = []

    def init(self, *args, **kwargs):
        self.calls.append(("init", args, kwargs))

    def save(self, *args, **kwargs):
        self.calls.append(("save", args, kwargs))

    def serve_web(self, *args, **kwargs):
        self.calls.append(("serve_web", args, kwargs))

    def disconnect(self, *args, **kwargs):
        self.calls.append(("disconnect", args, kwargs))

    def set_time_sequence(self, *args, **kwargs):
        self.calls.append(("time_sequence", args, kwargs))

    def set_time_seconds(self, *args, **kwargs):
        self.calls.append(("time_seconds", args, kwargs))

    def log(self, path, entity):
        self.logs.append((path, entity))

    def __getattr__(self, name):
        if name in {
            "Image",
            "DepthImage",
            "Tensor",
            "Ellipsoids3D",
            "Points3D",
            "LineStrips3D",
            "Transform3D",
            "Scalar",
            "TextLog",
            "Clear",
            "ViewCoordinates",
        }:
            return lambda *args, **kwargs: FakeEntity(name, *args, **kwargs)
        raise AttributeError(name)


def last_log(fake, path):
    matches = [entity for entity_path, entity in fake.logs if entity_path == path]
    if not matches:
        raise AssertionError(f"no log for {path}")
    return matches[-1]


class SceneLoggerTests(unittest.TestCase):
    def make_logger(self, directory, **overrides):
        fake = FakeRR()
        config = VisualizationConfig(
            rerun=True,
            mode="file",
            output=str(Path(directory) / "visualization"),
            app_id="flow_droid_test",
            **overrides,
        )
        logger = SceneLogger(
            Path(directory) / "visualization",
            "run-1",
            config=config,
            rr_module=fake,
            blueprint=None,
        )
        return logger, fake

    def test_one_snapshot_logs_timeline_views_gaussians_and_metrics(self):
        with tempfile.TemporaryDirectory() as directory:
            logger, fake = self.make_logger(directory)
            logger.log_keyframe(snapshot(0))
            logger.close()

            self.assertIn(("time_sequence", ("frame_id", 0), {}), fake.calls)
            self.assertIn(("time_seconds", ("sensor_time", 100.0), {}), fake.calls)
            self.assertIn(("time_sequence", ("keyframe_id", 0), {}), fake.calls)

            for path in (
                "view/input_rgb",
                "view/render_rgb",
                "view/input_depth",
                "view/render_depth",
                "error/rgb",
                "error/depth",
                "uncertainty/droid",
                "world/gaussians",
                "world/camera",
                "world/camera/frustum",
                "world/trajectory/estimated",
                "world/trajectory/gt",
                "metrics/psnr_db",
                "metrics/depth_l1_m",
                "metrics/gaussian_count",
            ):
                self.assertTrue(
                    any(entity_path == path for entity_path, _ in fake.logs),
                    path,
                )
            self.assertEqual(last_log(fake, "view/input_rgb").kind, "Image")
            self.assertEqual(last_log(fake, "view/input_depth").kind, "DepthImage")
            gaussian_entity = last_log(fake, "world/gaussians")
            self.assertEqual(gaussian_entity.kind, "Ellipsoids3D")
            np.testing.assert_allclose(
                gaussian_entity.kwargs["quaternions"][0],
                [0.0, 0.0, 0.0, 1.0],
            )
            self.assertEqual(
                last_log(fake, "world/trajectory/estimated").kind,
                "LineStrips3D",
            )
            self.assertEqual(
                last_log(fake, "world/trajectory/gt").kind, "LineStrips3D"
            )
            self.assertEqual(last_log(fake, "world/camera").kind, "Transform3D")

            lines = (Path(directory) / "visualization" / "keyframes.jsonl").read_text().splitlines()
            self.assertEqual(len(lines), 1)
            row = json.loads(lines[0])
            self.assertEqual(row["frame_id"], 0)
            self.assertEqual(row["render"]["gaussian_count"], 2)
            self.assertIn("psnr_db", row["render"])
            manifest = json.loads(
                (Path(directory) / "visualization" / "visualization_manifest.json").read_text()
            )
            self.assertEqual(manifest["status"], "complete")
            self.assertEqual(manifest["keyframes_logged"], 1)

    def test_gt_trajectory_is_aligned_and_cumulative(self):
        with tempfile.TemporaryDirectory() as directory:
            logger, fake = self.make_logger(directory)
            # First pair defines a translation of +1m on X.
            first = snapshot(0)
            first = first.__class__(
                **{
                    **first.__dict__,
                    "estimated_c2w": pose(1.0, 0.0, 0.0),
                    "gt_c2w": pose(0.0, 0.0, 0.0),
                }
            )
            second = snapshot(1)
            second = second.__class__(
                **{
                    **second.__dict__,
                    "estimated_c2w": pose(1.5, 0.0, 0.0),
                    "gt_c2w": pose(0.5, 0.0, 0.0),
                }
            )
            logger.log_keyframe(first)
            logger.log_keyframe(second)
            logger.close()

            gt = last_log(fake, "world/trajectory/gt")
            strips = np.asarray(gt.args[0])
            self.assertEqual(strips.shape, (1, 2, 3))
            np.testing.assert_allclose(
                strips[0, :, 0], [1.0, 1.5], atol=1e-6
            )

    def test_final_phase_uses_prefixed_entities_and_keeps_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            logger, fake = self.make_logger(directory)
            logger.log_keyframe(snapshot(0))
            logger.log_keyframe(
                snapshot(0), prefix="final", phase="final"
            )
            logger.log_final_trajectories()
            logger.close()

            for path in (
                "final/view/render_rgb",
                "final/view/input_rgb",
                "final/view/render_depth",
                "final/world/gaussians",
                "final/world/camera",
                "final/world/trajectory/estimated",
                "final/world/trajectory/gt",
                "final/metrics/psnr_db",
            ):
                self.assertTrue(
                    any(entity_path == path for entity_path, _ in fake.logs),
                    path,
                )
            rows = (
                (Path(directory) / "visualization" / "keyframes.jsonl")
                .read_text()
                .splitlines()
            )
            self.assertEqual(
                [json.loads(row)["phase"] for row in rows],
                ["progressive", "final"],
            )

    def test_missing_gt_and_uncertainty_use_clear(self):
        with tempfile.TemporaryDirectory() as directory:
            logger, fake = self.make_logger(directory)
            logger.log_keyframe(snapshot(0, gt=False, uncertainty=False))
            logger.close()
            self.assertEqual(
                last_log(fake, "world/trajectory/gt").kind, "Clear"
            )
            self.assertEqual(
                last_log(fake, "uncertainty/droid").kind, "Clear"
            )

    def test_empty_gaussians_are_cleared(self):
        with tempfile.TemporaryDirectory() as directory:
            logger, fake = self.make_logger(directory)
            empty = GaussianSnapshot(
                means=np.zeros((0, 3)),
                scales=np.zeros((0, 3)),
                rotations_xyzw=np.zeros((0, 4)),
                colors=np.zeros((0, 3)),
                opacities=np.zeros((0,)),
            )
            item = snapshot(0)
            item = item.__class__(
                **{**item.__dict__, "gaussians": empty}
            )
            logger.log_keyframe(item)
            logger.close()
            self.assertEqual(
                last_log(fake, "world/gaussians").kind, "Clear"
            )

    def test_existing_visualization_directory_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            logger, _ = self.make_logger(directory)
            logger.log_keyframe(snapshot(0))
            logger.close()
            with self.assertRaises(VisualizationError):
                self.make_logger(directory)

    def test_real_sdk_writes_a_recording(self):
        try:
            import rerun  # noqa: F401
        except Exception as exc:  # pragma: no cover
            self.skipTest(f"rerun unavailable: {exc}")
        with tempfile.TemporaryDirectory() as directory:
            config = VisualizationConfig(
                rerun=True,
                mode="file",
                output=str(Path(directory) / "visualization"),
            )
            logger = SceneLogger(
                Path(directory) / "visualization", "run-1", config=config
            )
            logger.log_keyframe(snapshot(0))
            logger.close()
            self.assertTrue(
                (Path(directory) / "visualization" / "scene.rrd").is_file()
            )


if __name__ == "__main__":
    unittest.main()
