import torch
import lietorch

import src.geom.projective_ops as pops
from src.modules.droid_net import CorrBlock
from src.utils.mono_priors.metric_depth_estimators import get_metric_depth_estimator, predict_metric_depth
from src.utils.datasets import load_metric_depth, load_img_feature
from src.utils.mono_priors.img_feature_extractors import predict_img_features, get_feature_extractor
from src.flow_droid.tracking.localization_runtime import (
    information_candidate, information_enabled, store_sensor_depth)

class MotionFilter:
    """ This class is used to filter incoming frames and extract features 
        mainly inherited from DROID-SLAM
    """

    def __init__(self, net, video, cfg, thresh=2.5, device="cuda:0"):
        self.cfg = cfg
        # split net modules
        self.cnet = net.cnet
        self.fnet = net.fnet
        self.update = net.update

        self.video = video
        self.thresh = thresh
        self.device = device

        self.count = 0

        # mean, std for image normalization
        self.MEAN = torch.as_tensor([0.485, 0.456, 0.406], device=self.device)[:, None, None]
        self.STDV = torch.as_tensor([0.229, 0.224, 0.225], device=self.device)[:, None, None]
        
        self.uncertainty_aware = cfg['tracking']["uncertainty_params"]['activate']
        self.save_dir = cfg['data']['output'] + '/' + cfg['scene']
        depth_prior = cfg['tracking'].get('depth_prior', 'learned')
        if depth_prior not in ('learned', 'sensor', 'hybrid'):
            raise ValueError('tracking.depth_prior must be learned, sensor, or hybrid')
        if depth_prior in ('sensor', 'hybrid') and cfg['mapping']['enable'] and cfg['mapping'].get('backend') != 'flow4d':
            raise ValueError('sensor prior currently supports tracker-only or shared Flow4D mapping')
        self.metric_depth_estimator = get_metric_depth_estimator(cfg) if depth_prior in ('learned', 'hybrid') else None
        if cfg['mapping']["uncertainty_params"]['activate']:
            # If mapping needs dino features, we still need feature extractor
            self.feat_extractor = get_feature_extractor(cfg)

    @torch.amp.autocast('cuda',enabled=True)
    def __context_encoder(self, image):
        """ context features """
        net, inp = self.cnet(image).split([128,128], dim=2)
        return net.tanh().squeeze(0), inp.relu().squeeze(0)

    @torch.amp.autocast('cuda',enabled=True)
    def __feature_encoder(self, image):
        """ features for correlation volume """
        return self.fnet(image).squeeze(0)

    @torch.amp.autocast('cuda',enabled=True)
    @torch.no_grad()
    def track(self, tstamp, image, intrinsics=None, sensor_depth=None, *, flow_initializer=None):
        """ main update operation - run on every frame in video """

        Id = lietorch.SE3.Identity(1,).data.squeeze()
        ht = image.shape[-2] // self.video.down_scale
        wd = image.shape[-1] // self.video.down_scale

        store_sensor_depth(self.video, tstamp, sensor_depth, image.shape[-2:])
        initial_pose = None
        if flow_initializer is not None:
            self.flow_initial_w2c, self.flow_initialization_report = None, None
            depths = getattr(self.video, 'localization_sensor_depths', {})
            self.flow_initial_w2c, self.flow_initialization_report = flow_initializer.propose(
                tstamp, image[0], depths.get(int(tstamp)), intrinsics)
            if self.flow_initial_w2c is not None:
                from src.flow_droid.tracking.flow_initialization import pose7_from_w2c
                initial_pose = pose7_from_w2c(self.flow_initial_w2c,
                    device=self.video.poses.device, dtype=self.video.poses.dtype)

        # normalize images
        inputs = image[None, :, :].to(self.device)
        inputs = inputs.sub_(self.MEAN).div_(self.STDV)

        # extract features
        gmap = self.__feature_encoder(inputs)       # [1, 128, 45, 80]
        if self.cfg['tracking'].get('causal_tracking',False):
            self.current_features = gmap.detach()

        force_to_add_keyframe = False

        ### always add first frame to the depth video ###
        if self.video.counter.value == 0:
            net, inp = self.__context_encoder(inputs[:,[0]])
            self.net, self.inp, self.fmap = net, inp, gmap
            mono_depth = self.depth_prior(tstamp,image,sensor_depth,intrinsics=intrinsics)
            if self.uncertainty_aware:
                dino_features = predict_img_features(self.feat_extractor,tstamp,image,self.cfg,self.device,save_feat=self.cfg['mono_prior']['save_feature'])
            else:
                dino_features = None
                if self.cfg['mapping']["uncertainty_params"]['activate']:
                    # If mapping needs dino features, we predict here and store the value in local disk
                    _ = predict_img_features(self.feat_extractor,tstamp,image,self.cfg,self.device,save_feat=True)
            self.video.append(tstamp, image[0], Id, 1.0, mono_depth, intrinsics / float(self.video.down_scale), gmap, net[0,0], inp[0,0], dino_features)
            if flow_initializer is not None:
                self.flow_initialization_report.update(candidate_seed='identity_anchor', seed_used='identity_anchor')
        ### only add new frame if there is enough motion ###
        else:                
            # index correlation volume
            coords0 = pops.coords_grid(ht, wd, device=self.device)[None,None]
            corr = CorrBlock(self.fmap[None,[0]], gmap[None,[0]])(coords0)

            # approximate flow magnitude using 1 update iteration
            _, delta, weight = self.update(self.net[None], self.inp[None], corr)

            if self.cfg['tracking']['force_keyframe_every_n_frames'] > 0:
                # Actually, tstamp is the frame idx
                last_tstamp = self.video.timestamp[self.video.counter.value-1]
                force_to_add_keyframe = (tstamp - last_tstamp) >= self.cfg['tracking']['force_keyframe_every_n_frames']


            # check motion magnitue / add new frame to video
            legacy_motion = delta.norm(dim=-1).mean().item()
            add_keyframe = legacy_motion > self.thresh or force_to_add_keyframe
            if information_enabled(self.cfg):
                add_keyframe = information_candidate(self.video, tstamp, image[0],
                    legacy_motion, self.thresh, bool(force_to_add_keyframe))
            if add_keyframe:
                self.count = 0
                net, inp = self.__context_encoder(inputs[:,[0]])
                self.net, self.inp, self.fmap = net, inp, gmap
                mono_depth = self.depth_prior(tstamp,image,sensor_depth,intrinsics=intrinsics)
                if self.uncertainty_aware:
                    dino_features = predict_img_features(self.feat_extractor,tstamp,image,self.cfg,self.device,save_feat=self.cfg['mono_prior']['save_feature'])
                else:
                    dino_features = None
                    if self.cfg['mapping']["uncertainty_params"]['activate']:
                        # if mapping needs dino features, we predict here and store the value in local disk
                        _ = predict_img_features(self.feat_extractor,tstamp,image,self.cfg,self.device,save_feat=True)
                # add new frame to video, all params
                self.video.append(tstamp, image[0], initial_pose, None, mono_depth, intrinsics / float(self.video.down_scale), gmap, net[0], inp[0], dino_features)     # video.counter += 1
                if flow_initializer is not None:
                    seed = 'flow_init' if initial_pose is not None else 'legacy'
                    self.flow_initialization_report.update(candidate_seed=seed, seed_used=seed)
                # gmap: torch.Size([1, 128, 45, 80]) net[0]: [128, 45, 80] inp: [1, 128, 45, 80], dino_features: [25, 45, 384]
            else:
                self.count += 1

        return force_to_add_keyframe

    def depth_prior(self, tstamp, image, sensor_depth, *, intrinsics=None):
        depth_prior = self.cfg['tracking'].get('depth_prior', 'learned')
        if depth_prior in ('sensor', 'hybrid'):
            from src.flow_droid.tracking.depth_prior import sensor_depth_prior
            sensor = sensor_depth_prior(sensor_depth,image.shape[-2:],self.device)
            before = int((sensor>0).sum())
            if self.cfg['tracking'].get('sensor_depth_filter','none') == 'edges':
                from src.flow_droid.tracking.depth_prior import reliable_depth_prior
                sensor = reliable_depth_prior(sensor)
            depth = sensor
            if depth_prior == 'hybrid':
                input_fx = None if intrinsics is None else intrinsics[0]
                learned = predict_metric_depth(self.metric_depth_estimator,tstamp,image,self.cfg,self.device,
                                    save_depth=False,input_fx=input_fx)
                if learned.shape != sensor.shape:
                    raise ValueError('learned and sensor depth must have matching shapes')
                learned = learned.to(device=sensor.device, dtype=sensor.dtype)
                learned_valid = torch.isfinite(learned) & (learned > 0)
                depth = torch.where(sensor > 0, sensor, torch.where(learned_valid, learned, torch.zeros_like(sensor)))
            self.last_prior_stats = {'frame_id':int(tstamp),'valid_input_pixels':before,
                                     'valid_prior_pixels':int((depth>0).sum())}
            if depth_prior == 'hybrid':
                self.last_prior_stats.update(reliable_sensor_pixels=int((sensor>0).sum()),
                    learned_fallback_pixels=int(((sensor<=0)&learned_valid).sum()),
                    invalid_learned_pixels=int(((sensor<=0)&~learned_valid).sum()))
            if self.cfg.get('mono_prior',{}).get('save_depth',False) or self.cfg.get('mapping',{}).get('enable',False):
                from pathlib import Path
                from src.utils.mono_priors.metric_depth_estimators import _save_depth_map
                folder = Path(self.cfg['data']['output'])/self.cfg['scene']/'mono_priors/depths'
                folder.mkdir(parents=True,exist_ok=True)
                _save_depth_map(depth,self.cfg,tstamp)
            return depth
        input_fx = None if intrinsics is None else intrinsics[0]
        return predict_metric_depth(self.metric_depth_estimator,tstamp,image,self.cfg,self.device,
                                    save_depth=(self.cfg['mono_prior']['save_depth'] or self.cfg['mapping']['enable']),
                                    input_fx=input_fx)

    @torch.no_grad()
    def get_img_feature(self, tstamp, image, suffix=''):
        dino_features = predict_img_features(self.feat_extractor,tstamp,image,self.cfg,self.device,suffix=suffix,save_feat=self.cfg['mono_prior']['save_feature'])
        return dino_features
