"""Exposure state and image-formation semantics for optional quality trials."""
import torch


def camera_image(camera, device):
    getter=getattr(camera,'device_image',None)
    return getter() if getter is not None else camera.original_image.to(device)


def observed_image(image, camera, *, refined, refine_exposure):
    if refined and not refine_exposure:
        return image
    return camera.exposure_a.exp()*image+camera.exposure_b


def masked_psnr(image, target, mask=None):
    error = (image-target).square()
    if mask is not None:
        if not bool(mask.any()):
            return None
        error = error[mask.expand_as(error)]
    return float(-10*error.mean().clamp_min(1e-12).log10())


class ExposureOptimizer:
    """One fixed anchor; Adam moments survive camera-window changes."""
    def __init__(self):
        self.frames = {}
        self.optimizer = torch.optim.Adam([{'params':[],'lr':.01}])

    def add(self, frame, camera):
        if frame in self.frames:
            if self.frames[frame] is not camera:
                raise ValueError('exposure frame already refers to another camera')
            return
        parameters = [camera.exposure_a,camera.exposure_b]
        if not self.frames:
            for parameter in parameters:
                parameter.requires_grad_(False)
        else:
            self.optimizer.add_param_group({'params':parameters,'lr':.01})
        self.frames[frame] = camera
