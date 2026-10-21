"""Default Rerun blueprint for native-mapper visualization."""

from __future__ import annotations

from typing import Any, Optional


def build_blueprint(rr_blueprint: Optional[Any] = None) -> Any:
    """Progressive/final RGB-D tabs, 3D scene and metric panels."""

    if rr_blueprint is None:
        import rerun.blueprint as rr_blueprint  # type: ignore[no-redef]

    tensor_mapping = rr_blueprint.TensorScalarMapping(colormap="turbo")
    progressive_views = rr_blueprint.Horizontal(
        rr_blueprint.Spatial2DView(
            origin="view/input_rgb", name="Input RGB (GT)"
        ),
        rr_blueprint.Spatial2DView(
            origin="view/render_rgb", name="Rendered RGB (progressive)"
        ),
        rr_blueprint.Spatial2DView(
            origin="view/input_depth", name="Input depth (GT)"
        ),
        rr_blueprint.Spatial2DView(
            origin="view/render_depth", name="Rendered depth (progressive)"
        ),
    )
    final_views = rr_blueprint.Horizontal(
        rr_blueprint.Spatial2DView(
            origin="final/view/input_rgb", name="Input RGB (GT)"
        ),
        rr_blueprint.Spatial2DView(
            origin="final/view/render_rgb", name="Rendered RGB (final)"
        ),
        rr_blueprint.Spatial2DView(
            origin="final/view/input_depth", name="Input depth (GT)"
        ),
        rr_blueprint.Spatial2DView(
            origin="final/view/render_depth", name="Rendered depth (final)"
        ),
    )
    return rr_blueprint.Blueprint(
        rr_blueprint.Vertical(
            rr_blueprint.Tabs(
                progressive_views,
                final_views,
                name="RGB-D: progressive / final",
                active_tab=0,
            ),
            rr_blueprint.Horizontal(
                rr_blueprint.Tabs(
                    rr_blueprint.Spatial3DView(
                        origin="world", name="Progressive Gaussians / paths"
                    ),
                    rr_blueprint.Spatial3DView(
                        origin="final/world", name="Final Gaussians"
                    ),
                    name="3D scene",
                    active_tab=0,
                ),
                rr_blueprint.Vertical(
                    rr_blueprint.TensorView(
                        origin="error/rgb",
                        name="RGB absolute error",
                        scalar_mapping=tensor_mapping,
                    ),
                    rr_blueprint.TensorView(
                        origin="error/depth",
                        name="Depth absolute error",
                        scalar_mapping=tensor_mapping,
                    ),
                    rr_blueprint.TensorView(
                        origin="uncertainty/droid",
                        name="DROID U (raw)",
                        scalar_mapping=tensor_mapping,
                    ),
                    rr_blueprint.TimeSeriesView(
                        origin="metrics", name="Metrics"
                    ),
                ),
            ),
        )
    )
