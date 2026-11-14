import runpy, sys, torch
from src.flow_droid.mapping.flow4d_backend import Flow4DBackend, static_motion_mask, known_uncertainty_mask
from src.flow_droid.mapping.nonrigid_evidence import motion_known, motion_static, motion_dynamic

old = Flow4DBackend._camera
def checked(self, frame, viewpoint, rgb, depth, uncertainty, *, temporary=False):
    camera = old(self, frame, viewpoint, rgb, depth, uncertainty, temporary=temporary)
    if not temporary:
        assert self.options.get("mask_source") == "u_only"
        assert not self.nonrigid_evidence and not self.temporal_motion_support
        u = uncertainty.to(self.device)
        known = known_uncertainty_mask(u, depth.shape)
        static = static_motion_mask(u, depth.shape, float(self.options.get("u_threshold", .7)))
        assert torch.equal(motion_known(camera), known)
        assert torch.equal(motion_static(camera), static)
        assert torch.equal(motion_dynamic(camera), known & ~static)
        print(f"U_MASK frame={frame} dynamic_pixels={(known & ~static).sum().item()} unknown_pixels={(~known).sum().item()}", flush=True)
    return camera
Flow4DBackend._camera = checked
sys.argv[0] = "scripts/replay_flow4d.py"
runpy.run_path(sys.argv[0], run_name="__main__")
