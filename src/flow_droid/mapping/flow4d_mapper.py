"""Adapter for the existing DROID tracker pipe and the shared Flow4D backend."""
from pathlib import Path

import torch

from src.utils.camera_utils import Camera
from src.utils.datasets import get_dataset
from thirdparty.gaussian_splatting.utils.graphics_utils import getProjectionMatrix2
from .flow4d_backend import Flow4DBackend, static_motion_mask


def projection_for_dataset(reader):
    return getProjectionMatrix2(znear=.01,zfar=100.,fx=reader.fx,fy=reader.fy,
                  cx=reader.cx,cy=reader.cy,W=reader.W_out,H=reader.H_out).T


class Flow4DMapper:
    def __init__(self, slam, pipe):
        self.config, self.video, self.pipe = slam.cfg,slam.video,pipe
        self.device = torch.device(self.config['mapping']['flow4d'].get('device',self.config['device']))
        self.save_dir = Path(slam.save_dir)
        self.reader = get_dataset(self.config,device=self.device,
                                  rectify_depth=self.config['mapping']['flow4d'].get('rectify_depth'))
        self.backend = Flow4DBackend(self.config['mapping']['flow4d'],self.device,
                                     self.save_dir/'flow4d',nframes=len(self.reader))
        self.gaussians = self.backend.gaussians
        self.frame_idxs, self.video_idxs = [],[]
        self.cameras = {}
        self.projection = projection_for_dataset(self.reader).to(self.device)

    def _map(self, video_idx):
        for old_index,old_frame in zip(self.video_idxs,self.frame_idxs):
            revised = torch.linalg.inv(self.video.get_pose(old_index,self.device)).detach()
            self.backend.revise_pose(old_frame,revised)
            with self.video.get_lock():
                u = self.video.uncertainties[old_index].detach().to(self.device).clone()
            old = self.backend.viewpoints[old_frame]
            old.motion_mask = static_motion_mask(u,old.depth.shape,
                                float(self.backend.options.get('u_threshold',.7)))
        frame = int(self.video.timestamp[video_idx])
        _,rgb,depth,_ = self.reader[frame]
        pose = torch.linalg.inv(self.video.get_pose(video_idx,self.device)).detach()
        with self.video.get_lock():
            uncertainty = self.video.uncertainties[video_idx].detach().to(self.device).clone()
        camera = Camera(frame,rgb.squeeze(0).to(self.device),depth.cpu().numpy(),pose,
                        self.projection,self.reader.fx,self.reader.fy,self.reader.cx,self.reader.cy,
                        self.reader.fovx,self.reader.fovy,self.reader.H_out,self.reader.W_out,
                        device=self.device)
        camera.update_RT(pose[:3,:3],pose[:3,3])
        self.backend.step(frame,camera,rgb.squeeze(0),depth,uncertainty)
        if self.backend.options.get('memory_efficient',False):
            # Backend already owns a CPU RGB archive. Keep compatibility cameras
            # for trajectory consumers without retaining a second GPU image.
            camera.original_image=camera.original_image.detach().cpu()
            if torch.is_tensor(camera.grad_mask):
                camera.grad_mask=camera.grad_mask.detach().cpu()
        self.cameras[video_idx] = camera
        self.frame_idxs.append(frame)
        self.video_idxs.append(video_idx)

    def run(self):
        pending, init_end, initialized = [],None,False
        with torch.cuda.device(self.device):
            while True:
                message = self.pipe.recv()
                if message['end']:
                    if not initialized and init_end is not None:
                        for index in range(init_end+1):
                            self._map(index)
                    for index in pending:
                        self._map(index)
                    self.backend.save('before_refine.pt')
                    self.backend.save()
                    self.backend.evaluate('before_refine',ground_truth=self.reader.poses)
                    if self.backend.refine_iterations > 0:
                        self.backend.color_refinement(dynamic_network='offset')
                        self.backend.save()
                        self.backend.evaluate('after_refine',ground_truth=self.reader.poses)
                    self.backend.save()
                    return
                if message['just_initialized']:
                    init_end = int(message['video_idx'])
                else:
                    pending.append(int(message['video_idx']))
                self.pipe.send('continue')
                if not initialized and init_end is not None and len(pending)>=5:
                    for index in range(init_end+1):
                        self._map(index)
                    initialized = True
                if initialized and len(pending)>5:
                    self._map(pending.pop(0))

    def save_all_kf_figs(self, *args, **kwargs):
        # Already exported before/after refinement inside the same mapping process.
        return

    def close_visualization(self, *args, **kwargs):
        return
