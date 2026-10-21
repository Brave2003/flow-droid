"""Read-only Rerun + JSONL logging for the native DROID-W mapper.

The mapper is the only producer. This logger does not own a queue, a training
loop or map state: it receives immutable CPU snapshots and writes a timeline
that can be replayed after the run.
"""

from __future__ import annotations

import importlib
import json
import math
import os
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional

import numpy as np

from .alignment import align_gt_to_estimate, apply_alignment
from .contracts import ContractError, KeyframeSnapshot

SCHEMA_VERSION = "flow_droid.visualization.v1"
_RECORDING_STATUSES = frozenset(
    {"running", "complete", "interrupted", "failed"}
)
_CAMERA_POINTS = np.array(
    [
        [0.0, 0.0, 0.0],
        [-1.0, -1.0, 1.5],
        [1.0, -1.0, 1.5],
        [1.0, 1.0, 1.5],
        [-1.0, 1.0, 1.5],
    ],
    dtype=np.float32,
)
_CAMERA_LINES = np.array(
    [[1, 2], [2, 3], [3, 4], [4, 1], [1, 0], [0, 2], [3, 0], [0, 4]],
    dtype=np.int32,
)


class VisualizationError(RuntimeError):
    """Raised when the visualization archive cannot be written safely."""


@dataclass(frozen=True)
class VisualizationConfig:
    rerun: bool = True
    mode: str = "file"  # file | serve
    output: Optional[str] = None
    app_id: str = "flow_droid"
    max_gaussians: int = 30_000
    min_opacity: float = 0.02
    depth_range_m: tuple[float, float] = (0.0, 5.0)
    log_uncertainty: bool = True
    http_port: int = 9090
    ws_port: int = 9877

    def __post_init__(self) -> None:
        if self.mode not in {"file", "serve"}:
            raise ContractError("visualization.mode must be 'file' or 'serve'")
        if int(self.max_gaussians) < 1:
            raise ContractError("visualization.max_gaussians must be >= 1")
        if not 0.0 <= float(self.min_opacity) <= 1.0:
            raise ContractError("visualization.min_opacity must be in [0, 1]")
        if len(self.depth_range_m) != 2 or not (
            0.0 <= float(self.depth_range_m[0])
            < float(self.depth_range_m[1])
        ):
            raise ContractError(
                "visualization.depth_range_m must be a strictly increasing pair"
            )
        for name in ("http_port", "ws_port"):
            if not 0 <= int(getattr(self, name)) <= 65535:
                raise ContractError(f"visualization.{name} is out of range")

    @classmethod
    def from_dict(
        cls, payload: Optional[Mapping[str, Any]]
    ) -> "VisualizationConfig":
        values = dict(payload or {})
        depth_range = values.get("depth_range_m", (0.0, 5.0))
        return cls(
            rerun=bool(values.get("rerun", True)),
            mode=str(values.get("mode", "file")),
            output=(
                str(values["output"])
                if values.get("output") is not None
                else None
            ),
            app_id=str(values.get("app_id", "flow_droid")),
            max_gaussians=int(values.get("max_gaussians", 30_000)),
            min_opacity=float(values.get("min_opacity", 0.02)),
            depth_range_m=(float(depth_range[0]), float(depth_range[1])),
            log_uncertainty=bool(values.get("log_uncertainty", True)),
            http_port=int(values.get("http_port", 9090)),
            ws_port=int(values.get("ws_port", 9877)),
        )


class SceneLogger:
    """Write one keyframe timeline to JSONL and (optionally) Rerun."""

    def __init__(
        self,
        output_dir: Path,
        run_id: str,
        *,
        config: Optional[VisualizationConfig] = None,
        rr_module: Optional[Any] = None,
        blueprint: Optional[Any] = None,
        start_time_utc: Optional[str] = None,
    ) -> None:
        if not isinstance(run_id, str) or not run_id.strip():
            raise ContractError("run_id must be a non-empty string")
        self.output_dir = Path(output_dir)
        self.run_id = run_id
        self.config = config or VisualizationConfig()
        if self.config.output is not None:
            self.output_dir = Path(self.config.output)
        self.start_time_utc = start_time_utc or _utc_now()
        self.end_time_utc: Optional[str] = None
        self._closed = False
        self._status = "running"
        self._keyframes_logged = 0
        self._warnings: list[str] = []
        self._gt_alignment: Optional[np.ndarray] = None
        self._estimated_points: list[np.ndarray] = []
        self._gt_points: list[np.ndarray] = []
        self._last_record: Optional[dict[str, Any]] = None

        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._reject_existing()
        self._keyframes_path = self.output_dir / "keyframes.jsonl"
        self._keyframes_path.touch()
        self._manifest_path = self.output_dir / "visualization_manifest.json"
        self._recording_path = self.output_dir / "scene.rrd"
        self._rr = None
        if self.config.rerun:
            self._rr = rr_module or importlib.import_module("rerun")
            self._rr.init(self.config.app_id)
            if blueprint is None and rr_module is None:
                from .blueprint import build_blueprint

                blueprint = build_blueprint()
            if self.config.mode == "file":
                kwargs = {}
                if blueprint is not None:
                    kwargs["default_blueprint"] = blueprint
                self._rr.save(str(self._recording_path), **kwargs)
            else:
                kwargs = {
                    "open_browser": False,
                    "web_port": self.config.http_port,
                    "ws_port": self.config.ws_port,
                }
                if blueprint is not None:
                    kwargs["default_blueprint"] = blueprint
                self._rr.serve_web(**kwargs)
        self._write_manifest("running")

    # ------------------------------------------------------------------ API
    def log_keyframe(
        self,
        snapshot: KeyframeSnapshot,
        *,
        prefix: str = "",
        phase: str = "progressive",
    ) -> dict[str, Any]:
        if self._closed:
            raise VisualizationError("scene logger is closed")
        if not isinstance(snapshot, KeyframeSnapshot):
            raise ContractError("log_keyframe expects a KeyframeSnapshot")
        if phase not in {"progressive", "final"}:
            raise ContractError("phase must be 'progressive' or 'final'")
        started = time.perf_counter()
        record = self._record(snapshot, prefix=prefix, phase=phase)
        if self._rr is not None:
            self._log_timeline(snapshot, phase)
            self._log_2d(snapshot, prefix)
            self._log_3d(snapshot, prefix)
            self._log_metrics(record, prefix)
        log_ms = (time.perf_counter() - started) * 1000.0
        record["timings_ms"]["log"] = log_ms
        with self._keyframes_path.open("a", encoding="utf-8") as handle:
            handle.write(
                json.dumps(record, sort_keys=True, allow_nan=False) + "\n"
            )
            handle.flush()
        self._keyframes_logged += 1
        self._last_record = record
        return record

    def close(
        self, status: str = "complete", error: Optional[str] = None
    ) -> None:
        if self._closed:
            return
        if status not in _RECORDING_STATUSES - {"running"}:
            raise ContractError(f"invalid visualization status {status!r}")
        self._closed = True
        self._status = status
        self.end_time_utc = _utc_now()
        if error:
            self._warnings.append(str(error))
        if self._rr is not None:
            try:
                self._rr.disconnect()
            except Exception as exc:  # pragma: no cover - viewer boundary
                self._warnings.append(f"rerun disconnect failed: {exc}")
        self._write_manifest(status, error=error)

    def log_final_trajectories(self) -> None:
        """Copy the accumulated estimated/GT paths into the final 3D view."""

        if self._rr is None or not self._estimated_points:
            return
        self._rr.log(
            "final/world/trajectory/estimated",
            self._rr.LineStrips3D(
                [_strip(self._estimated_points)], colors=[[0.2, 0.9, 0.3]]
            ),
        )
        if self._gt_points:
            self._rr.log(
                "final/world/trajectory/gt",
                self._rr.LineStrips3D(
                    [_strip(self._gt_points)], colors=[[0.2, 0.45, 1.0]]
                ),
            )

    @property
    def keyframes_logged(self) -> int:
        return self._keyframes_logged

    @property
    def last_record(self) -> Optional[dict[str, Any]]:
        return self._last_record

    # -------------------------------------------------------------- records
    def _record(
        self,
        snapshot: KeyframeSnapshot,
        *,
        prefix: str = "",
        phase: str = "progressive",
    ) -> dict[str, Any]:
        gt_aligned = None
        if snapshot.gt_c2w is not None:
            if self._gt_alignment is None:
                self._gt_alignment = align_gt_to_estimate(
                    snapshot.gt_c2w, snapshot.estimated_c2w
                )
            gt_aligned = apply_alignment(
                self._gt_alignment, snapshot.gt_c2w
            )
        psnr = _psnr(snapshot.rendered_rgb, snapshot.input_rgb)
        depth_l1 = _depth_l1(
            snapshot.rendered_depth, snapshot.input_depth
        )
        return {
            "schema_version": SCHEMA_VERSION,
            "run_id": self.run_id,
            "frame_id": snapshot.frame_id,
            "keyframe_id": snapshot.keyframe_id,
            "sensor_time": snapshot.sensor_time,
            "time_base": snapshot.time_base,
            "status": "complete",
            "phase": phase,
            "prefix": prefix,
            "input": {
                "height": int(snapshot.input_rgb.shape[0]),
                "width": int(snapshot.input_rgb.shape[1]),
                "valid_depth_ratio": snapshot.valid_depth_ratio,
                "has_gt_pose": snapshot.gt_c2w is not None,
            },
            "render": {
                "psnr_db": psnr,
                "depth_l1_m": depth_l1,
                "gaussian_count": snapshot.gaussians.count,
                "valid_pixels": int(
                    np.count_nonzero(
                        np.isfinite(snapshot.input_depth)
                        & (snapshot.input_depth > 0.0)
                    )
                ),
            },
            "poses": {
                "estimated_c2w": snapshot.estimated_c2w.tolist(),
                "gt_c2w": (
                    snapshot.gt_c2w.tolist()
                    if snapshot.gt_c2w is not None
                    else None
                ),
                "gt_aligned_c2w": (
                    gt_aligned.tolist() if gt_aligned is not None else None
                ),
            },
            "timings_ms": dict(snapshot.timings_ms),
            "warnings": [],
        }

    # --------------------------------------------------------------- rerun
    def _log_timeline(
        self, snapshot: KeyframeSnapshot, phase: str
    ) -> None:
        self._rr.set_time_sequence("frame_id", int(snapshot.frame_id))
        self._rr.set_time_seconds("sensor_time", float(snapshot.sensor_time))
        self._rr.set_time_sequence(
            "keyframe_id", int(snapshot.keyframe_id)
        )
        self._rr.set_time_sequence(
            "phase", 0 if phase == "progressive" else 1
        )

    def _log_2d(self, snapshot: KeyframeSnapshot, prefix: str) -> None:
        rr = self._rr
        root = f"{prefix}/" if prefix else ""
        rr.log(f"{root}view/input_rgb", rr.Image(snapshot.input_rgb))
        rr.log(f"{root}view/render_rgb", rr.Image(snapshot.rendered_rgb))
        rr.log(
            f"{root}view/input_depth",
            rr.DepthImage(
                snapshot.input_depth,
                meter=1.0,
                depth_range=list(self.config.depth_range_m),
            ),
        )
        rr.log(
            f"{root}view/render_depth",
            rr.DepthImage(
                snapshot.rendered_depth,
                meter=1.0,
                depth_range=list(self.config.depth_range_m),
            ),
        )
        if snapshot.rendered_opacity is not None:
            opacity = (
                np.clip(snapshot.rendered_opacity, 0.0, 1.0) * 255.0
            ).astype(np.uint8)
            rr.log(f"{root}view/render_opacity", rr.Image(opacity))

        rgb_error = np.abs(
            snapshot.rendered_rgb.astype(np.float32)
            - snapshot.input_rgb.astype(np.float32)
        ).mean(axis=-1)
        rr.log(f"{root}error/rgb", rr.Tensor(rgb_error.astype(np.float32)))

        valid = (
            np.isfinite(snapshot.input_depth)
            & (snapshot.input_depth > 0.0)
            & np.isfinite(snapshot.rendered_depth)
            & (snapshot.rendered_depth > 0.0)
        )
        depth_error = np.zeros_like(snapshot.input_depth, dtype=np.float32)
        depth_error[valid] = np.abs(
            snapshot.rendered_depth[valid] - snapshot.input_depth[valid]
        )
        rr.log(f"{root}error/depth", rr.Tensor(depth_error))

        if self.config.log_uncertainty and snapshot.uncertainty is not None:
            rr.log(
                f"{root}uncertainty/droid",
                rr.Tensor(snapshot.uncertainty.astype(np.float32)),
            )
        else:
            rr.log(f"{root}uncertainty/droid", rr.Clear(recursive=False))

    def _log_3d(self, snapshot: KeyframeSnapshot, prefix: str) -> None:
        rr = self._rr
        root = f"{prefix}/" if prefix else ""
        c2w = snapshot.estimated_c2w
        rr.log(
            f"{root}world/camera",
            rr.Transform3D(
                translation=c2w[:3, 3],
                mat3x3=c2w[:3, :3],
            ),
        )
        local = _CAMERA_POINTS * 0.12
        segments = []
        for start, end in _CAMERA_LINES:
            pair = np.stack([local[start], local[end]], axis=0)
            homogeneous = np.concatenate(
                [pair, np.ones((2, 1), dtype=np.float32)], axis=1
            )
            segments.append((c2w @ homogeneous.T).T[:, :3])
        rr.log(
            f"{root}world/camera/frustum",
            rr.LineStrips3D(
                np.stack(segments, axis=0), colors=[[0.95, 0.75, 0.2]]
            ),
        )

        if not prefix:
            self._estimated_points.append(
                np.asarray(c2w[:3, 3], dtype=np.float32).copy()
            )
            rr.log(
                "world/trajectory/estimated",
                rr.LineStrips3D(
                    [_strip(self._estimated_points)], colors=[[0.2, 0.9, 0.3]]
                ),
            )

        if prefix:
            pass
        elif snapshot.gt_c2w is not None:
            if self._gt_alignment is None:
                self._gt_alignment = align_gt_to_estimate(
                    snapshot.gt_c2w, snapshot.estimated_c2w
                )
            gt_aligned = apply_alignment(
                self._gt_alignment, snapshot.gt_c2w
            )
            self._gt_points.append(
                np.asarray(gt_aligned[:3, 3], dtype=np.float32).copy()
            )
            rr.log(
                "world/trajectory/gt",
                rr.LineStrips3D(
                    [_strip(self._gt_points)], colors=[[0.2, 0.45, 1.0]]
                ),
            )
        else:
            rr.log("world/trajectory/gt", rr.Clear(recursive=False))

        gaussians = snapshot.gaussians
        if gaussians.count == 0:
            rr.log(f"{root}world/gaussians", rr.Clear(recursive=False))
            return
        rgba = np.concatenate(
            (
                gaussians.colors,
                (gaussians.opacities * 255.0).astype(np.uint8)[:, None],
            ),
            axis=1,
        )
        rr.log(
            f"{root}world/gaussians",
            rr.Ellipsoids3D(
                half_sizes=gaussians.scales,
                centers=gaussians.means,
                quaternions=gaussians.rotations_xyzw,
                colors=rgba,
            ),
        )

    def _log_metrics(
        self, record: Mapping[str, Any], prefix: str
    ) -> None:
        rr = self._rr
        root = f"{prefix}/" if prefix else ""
        render = record["render"]
        values = {
            "psnr_db": render["psnr_db"],
            "depth_l1_m": render["depth_l1_m"],
            "gaussian_count": float(render["gaussian_count"]),
            "valid_depth_ratio": record["input"]["valid_depth_ratio"],
        }
        for name, value in values.items():
            if value is not None and math.isfinite(float(value)):
                rr.log(f"{root}metrics/{name}", rr.Scalar(float(value)))
        rr.log(
            f"{root}status/keyframe",
            rr.TextLog(
                f"frame {record['frame_id']} / keyframe "
                f"{record['keyframe_id']} mapped"
            ),
        )

    # -------------------------------------------------------------- manifest
    def _reject_existing(self) -> None:
        existing = [
            name
            for name in (
                "keyframes.jsonl",
                "visualization_manifest.json",
                "scene.rrd",
            )
            if (self.output_dir / name).exists()
        ]
        if existing:
            raise VisualizationError(
                f"visualization artifacts already exist in {self.output_dir}: "
                f"{', '.join(existing)}; choose a new output directory"
            )

    def _manifest(self, status: str, error: Optional[str] = None) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "run_id": self.run_id,
            "app_id": self.config.app_id,
            "status": status,
            "start_time_utc": self.start_time_utc,
            "end_time_utc": self.end_time_utc,
            "config": asdict(self.config),
            "keyframes_logged": self._keyframes_logged,
            "files": {
                "keyframes": "keyframes.jsonl",
                "rrd": "scene.rrd" if self.config.rerun else None,
            },
            "warnings": list(self._warnings),
            "error": error,
        }

    def _write_manifest(
        self, status: str, error: Optional[str] = None
    ) -> None:
        if status not in _RECORDING_STATUSES:
            raise ContractError(f"invalid visualization status {status!r}")
        payload = self._manifest(status, error=error)
        temporary = self._manifest_path.with_name(
            self._manifest_path.name + ".tmp"
        )
        temporary.write_text(
            json.dumps(payload, indent=2, sort_keys=True, allow_nan=False)
            + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, self._manifest_path)


def _strip(points: list[np.ndarray]) -> np.ndarray:
    array = np.asarray(points, dtype=np.float32)
    if array.shape[0] == 1:
        return np.repeat(array, 2, axis=0)
    return array


def _psnr(rendered: np.ndarray, target: np.ndarray) -> float:
    mse = float(
        np.mean(
            (
                rendered.astype(np.float32) / 255.0
                - target.astype(np.float32) / 255.0
            )
            ** 2
        )
    )
    if mse <= 0.0:
        return 100.0
    return float(min(100.0, 10.0 * math.log10(1.0 / mse)))


def _depth_l1(rendered: np.ndarray, target: np.ndarray) -> float:
    valid = (
        np.isfinite(target)
        & (target > 0.0)
        & np.isfinite(rendered)
        & (rendered > 0.0)
    )
    if not bool(valid.any()):
        return 0.0
    return float(np.mean(np.abs(rendered[valid] - target[valid])))


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()
