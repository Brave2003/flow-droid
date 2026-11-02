import torch
import lietorch
from lietorch import SE3
from src.factor_graph import FactorGraph
from tqdm import tqdm
from src.utils.datasets import BaseDataset
from src.utils.Printer import FontColor
from src.utils.mono_priors.img_feature_extractors import predict_img_features, get_feature_extractor

class PoseTrajectoryFiller:
    """ This class is used to fill in non-keyframe poses 
        mainly inherited from DROID-SLAM
    """
    def __init__(self, cfg, net, video, printer, device='cuda:0'):
        self.cfg = cfg

        # split net modules
        self.cnet = net.cnet
        self.fnet = net.fnet
        self.update = net.update

        self.count = 0
        self.video = video
        self.device = device
        self.printer = printer

        # mean, std for image normalization
        self.MEAN = torch.tensor([0.485, 0.456, 0.406], device=device)[:, None, None]
        self.STDV = torch.tensor([0.229, 0.224, 0.225], device=device)[:, None, None]

        self.uncertainty_aware = cfg['tracking']["uncertainty_params"]['activate']        
        
    def setup_feature_extractor(self):
        if self.uncertainty_aware:
            self.feat_extractor = get_feature_extractor(self.cfg)

    @torch.amp.autocast('cuda',enabled=True)
    def __feature_encoder(self, image):
        """ features for correlation volume """
        return self.fnet(image)

    def __fill(self, timestamps, images, depths, intrinsics, dino_features, *, causal=False, fmap=None, upsample=True, initial_w2c=None):
        """ fill operator """
        tt = torch.tensor(timestamps, device=self.device)
        images = torch.stack(images, dim=0)
        if depths is not None:
            depths = torch.stack(depths, dim=0)
        intrinsics = torch.stack(intrinsics, 0)
        if dino_features is not None:
            dino_features = torch.stack(dino_features, dim=0).to(self.device)
        inputs = images.to(self.device)

        ### linear pose interpolation ###
        N = self.video.counter.value
        M = len(timestamps)

        ts = self.video.timestamp[:N]
        Ps = SE3(self.video.poses[:N])

        # found the location of current timestamp in keyframe queue
        if causal:
            from src.flow_droid.tracking.causal_pose import past_references
            first,second = past_references(ts,min(timestamps))
            t0 = torch.full((M,),first,device=self.device,dtype=torch.long)
            t1 = torch.full((M,),second,device=self.device,dtype=torch.long)
        else:
            t0 = torch.tensor([ts[ts<=t].shape[0] - 1 for t in timestamps])
            t1 = torch.where(t0 < N-1, t0+1, t0)

        # time interval between nearby keyframes
        dt = ts[t1] - ts[t0] + 1e-3
        dP = Ps[t1] * Ps[t0].inv()

        v = dP.log() / dt.unsqueeze(dim=-1)
        w = v * (tt - ts[t0]).unsqueeze(dim=-1)
        Gs = SE3.exp(w) * Ps[t0]
        if causal and initial_w2c is not None:
            from src.flow_droid.tracking.flow_initialization import pose7_from_w2c
            if M != 1:
                raise ValueError('causal flow initialization requires one current input')
            seed = pose7_from_w2c(initial_w2c, device=Gs.data.device, dtype=Gs.data.dtype)
            Gs = SE3(seed[None])

        # extract features (no need for context features)
        if fmap is None:
            inputs = inputs.sub_(self.MEAN).div_(self.STDV)
            fmap = self.__feature_encoder(inputs)

        # temporally put the non-keyframe at the end of keyframe queue
        self.video.counter.value += M
        self.video[N:N+M] = (tt, images[:, 0], Gs.data, 1, depths, intrinsics / 8.0, fmap, None, None, dino_features)

        if self.uncertainty_aware:
            # interpolate the uncertainty mask
            w0 = ((ts[t1] - tt) / dt).view(-1, 1, 1)
            if causal:
                w0 = w0.clamp(0,1)
            w1 = (1 - ((ts[t1] - tt) / dt)).view(-1, 1, 1)
            self.video.uncertainties[N:N+M] = w0 * self.video.uncertainties[t0] + w1 * self.video.uncertainties[t1]

        graph = FactorGraph(self.video, self.update, device=self.device)
        # build edge between current frame and nearby keyframes for optimization
        graph.add_factors(t0.cuda(), torch.arange(N, N+M).cuda())
        graph.add_factors(t1.cuda(), torch.arange(N, N+M).cuda())

        for _ in range(12):
            graph.update(N, N+M, motion_only=True, enable_update_uncer=False, enable_udba=True,
                         upsample=upsample and not causal)

        Gs = SE3(self.video.poses[N:N+M].clone())
        self.video.counter.value -= M

        return [Gs]

    @torch.no_grad()
    def estimate_intermediate(self, frame, image, intrinsics):
        """Solve a bracketed map-time pose on an OWNED snapshot, never shared video."""
        from src.flow_droid.tracking.causal_pose import temporary_video_slot
        if not getattr(self.video,'_mapping_snapshot',False):
            raise ValueError('intermediate map pose requires an owned video snapshot')
        times=self.video.timestamp[:self.video.counter.value]
        if (len(times)<2 or not bool((times[1:]>times[:-1]).all())
                or frame<=float(times[0]) or frame>=float(times[-1])
                or bool((times==frame).any())):
            raise ValueError('intermediate pose requires two observed bracketing keyframes')
        left=int((times<frame).sum())-1
        references=[int(times[left]),int(times[left+1])]
        with torch.cuda.device(self.device),temporary_video_slot(self.video):
            result=self.__fill([frame],[image],None,[intrinsics],None,upsample=False)
            pose=result[0].inv().matrix()[0].clone()
        return pose,references

    @torch.no_grad()
    def estimate_causal(self, frame, image, intrinsics, feature, *, initial_w2c=None, return_uncertainty=False):
        """Estimate one current pose with an optional metric W2C seed; restore scratch state."""
        from src.flow_droid.tracking.causal_pose import past_references,temporary_video_slot
        count = self.video.counter.value
        first,second = past_references(self.video.timestamp[:count],frame)
        references = [int(self.video.timestamp[index]) for index in (first,second)]
        sources = (first,second) if self.cfg['tracking'].get('depth_prior') in ('sensor', 'hybrid') else ()
        with temporary_video_slot(self.video,source_indices=sources):
            if sources:
                measured = self.video.mono_disps[list(sources)]
                estimated = self.video.disps[list(sources)]
                valid = torch.isfinite(measured)&(measured>0)
                self.video.disps[list(sources)] = torch.where(valid,measured,estimated)
            estimate = self.__fill([frame],[image],None,[intrinsics],None,
                                   causal=True,fmap=feature[None],initial_w2c=initial_w2c)
            c2w = estimate[0].inv().matrix()[0].clone()
            if return_uncertainty:
                uncertainty = (self.video.uncertainties[count].detach().cpu().clone()
                               if hasattr(self.video, 'uncertainties') else None)
        if return_uncertainty:
            return c2w,references,uncertainty
        return c2w,references

    @torch.no_grad()
    def __call__(self, image_stream:BaseDataset):
        """ fill in poses of non-keyframe images. """

        # store all camera poses
        pose_list = []
        dino_feats = None
        if self.uncertainty_aware:
            dino_feats = []

        timestamps = []
        images = []
        intrinsics = []
        dino_features = []

        self.printer.print("Filling full trajectory ...",FontColor.INFO)
        intrinsic = image_stream.get_intrinsic()
        for (timestamp, image, _ , _)  in tqdm(image_stream):
            timestamps.append(timestamp)
            images.append(image)
            intrinsics.append(intrinsic)
            if self.uncertainty_aware and self.cfg['traj_filler']['use_dino_features']:
                dino_feature = predict_img_features(self.feat_extractor,
                                                    timestamp,image,
                                                    self.cfg,
                                                    self.device,
                                                    save_feat=False)
                dino_features.append(dino_feature)
            else:
                dino_features = None

            if len(timestamps) == 16:
                pose_list += self.__fill(timestamps, images, None, intrinsics, dino_features)
                if dino_features is not None:
                    dino_feats += dino_features 
                timestamps, images, intrinsics, dino_features = [], [], [], []

        if len(timestamps) > 0:
            pose_list += self.__fill(timestamps, images, None, intrinsics, dino_features)
            if dino_features is not None:
                dino_feats += dino_features

        # stitch pose segments together
        return lietorch.cat(pose_list, dim=0), dino_feats
