"""Read-only native Flow4D execution; evaluation replaced by explicit exports.

Original frontend/YOLO/map/refine routines are unchanged. Own cwd contains
weights symlinks and incidental debug images; no writes to source repositories.
Native scalar render metrics are null because a common evaluator is used later.
"""
from pathlib import Path
import argparse
import os
import sys
import json
import time
import hashlib
import random
import numpy as np
import torch
import yaml

sys.dont_write_bytecode=True
DROOT=Path(__file__).resolve().parents[1]
SOURCE=DROOT.parent/'Flow4DGS-SLAM'
OUT=Path(os.environ.get('FLOW_DROID_REFERENCE_OUTPUT',DROOT/'Outputs/native_reference'))
sys.path.insert(0,str(DROOT));sys.path.insert(0,str(SOURCE))
random.seed(43);np.random.seed(43);torch.manual_seed(43)
torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
import slam as native
from utils.slam_backend import BackEnd
from utils.slam_frontend import FrontEnd

_map=BackEnd.map
_run=BackEnd.run
_initialize=FrontEnd.initialize


def counted_map(self,*args,**kwargs):
    started=time.perf_counter()
    result=_map(self,*args,**kwargs)
    if not hasattr(self,'_native_work'):self._native_work=[]
    self._native_work.append(dict(iters=int(kwargs.get('iters',1)),
                                  prune=bool(kwargs.get('prune',False)),seconds=time.perf_counter()-started))
    return result


def counted_run(self):
    error=None
    try:return _run(self)
    except BaseException as exc:
        error=repr(exc);raise
    finally:
        (OUT/'backend_work.json').write_text(json.dumps(dict(error=error,calls=getattr(self,'_native_work',[])),indent=2))


def counted_initialize(self,frame,*args,**kwargs):
    with (OUT/'gt_gauge_initializations.jsonl').open('a') as handle:
        handle.write(json.dumps({'frame_id':int(frame),'source':'original first/reset GT world gauge'})+'\n')
    return _initialize(self,frame,*args,**kwargs)


BackEnd.map=counted_map;BackEnd.run=counted_run;BackEnd.counted_run=counted_run
FrontEnd.initialize=counted_initialize


def export_render_state(cameras,gs,dataset,save_dir,pipe,background,**kwargs):
    from types import SimpleNamespace
    from src.flow_droid.mapping.flow4d_backend import Flow4DBackend
    stage=kwargs.get('iteration','unknown')
    output=OUT/stage
    output.mkdir(exist_ok=True)
    options=dict(init_iterations=1050,iterations=50,temporal_model='gmm',refine_iterations=1500,
                 save_images=False)
    adapter=Flow4DBackend(options,'cuda:0',output,nframes=len(dataset),flow_estimator=lambda a,b:None)
    adapter.config=gs.config
    adapter.gaussians=gs;gs.fourier=None
    adapter.background=background
    adapter.refinement_completed=stage=='after_opt'
    adapter.iteration_count=0
    adapter.source_commit='Flow4DGS-SLAM@ecb4e94c4a3dc3b06430bfb73c528393b3403178'
    adapter.source_hashes={str(SOURCE/p):hashlib.sha256((SOURCE/p).read_bytes()).hexdigest() for p in
                          ['slam.py','utils/slam_frontend.py','utils/slam_backend.py','utils/dataset.py',
                           'utils/camera_utils.py','gaussian_splatting/scene/gaussian_model.py',
                           'gaussian_splatting/gaussian_renderer/__init__.py']}
    for frame in gs.kf_list:
        c=cameras[frame]
        rgb,measured,_,mask=dataset[frame]
        depth=torch.as_tensor(measured,device='cuda:0',dtype=torch.float32)
        adapter.viewpoints[frame]=adapter._camera(frame,c,rgb,depth,(~mask).float())
        adapter.viewpoints[frame].motion_mask=mask.detach().clone()
        for name in ('exposure_a','exposure_b'):
            if getattr(c,name) is not None:
                setattr(adapter.viewpoints[frame],name,getattr(c,name))
    adapter.save()
    poses=[]
    for frame,c in sorted(cameras.items()):
        w2c=torch.eye(4,device=c.R.device);w2c[:3,:3]=c.R;w2c[:3,3]=c.T
        poses.append(torch.linalg.inv(w2c).detach().cpu().numpy())
    np.savez_compressed(output/'all_cameras.npz',frame_ids=np.array(sorted(cameras)),c2w=np.stack(poses))
    (output/'input_paths.json').write_text(json.dumps({'rgb':[str(p) for p in dataset.color_paths],
                                                    'depth':[str(p) for p in dataset.depth_paths]},indent=2))
    return dict(mean_psnr=None,mean_ssim=None,mean_lpips=None)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--weights-dir',type=Path,required=True,help='Existing raft-things.pth and yolov9e-seg.pt; no downloads')
    parser.add_argument('--frames',type=int,default=140)
    args=parser.parse_args()
    OUT=args.output.resolve()
    if OUT.exists() and any(OUT.iterdir()):
        parser.error('choose a fresh native-reference output directory')
    if args.frames<2:
        parser.error('at least two input frames required')
    weights=args.weights_dir.resolve()
    if any(not (weights/name).is_file() for name in ('raft-things.pth','yolov9e-seg.pt')):
        parser.error('provide existing RAFT and YOLO weights')
    os.environ['FLOW_DROID_REFERENCE_OUTPUT']=str(OUT)
    OUT.mkdir(parents=True,exist_ok=True)
    runtime=OUT/'runtime';runtime.mkdir(exist_ok=True)
    for name,target in [('pretrained',weights),
                        ('RAFT',SOURCE/'RAFT'),('GMA',SOURCE/'GMA')]:
        if not (runtime/name).exists():(runtime/name).symlink_to(target,target_is_directory=True)
    os.chdir(runtime)
    native.mp.set_start_method('spawn')
    cfg=yaml.safe_load((SOURCE/'configs/rgbd/bonn/config.yaml').read_text())
    cfg['Dataset']['dataset_path']=str((DROOT/'datasets/Bonn/rgbd_bonn_balloon').resolve())
    cfg['Dataset']['Calibration'].update(start=0,end=args.frames)
    cfg['Results'].update(save_dir=str(OUT),use_gui=False,use_wandb=False,eval_rendering=True,save_results=False)
    (OUT/'effective_config.yaml').write_text(yaml.safe_dump(cfg))
    native.eval_rendering=export_render_state
    native.wandb.init(project='flow4d-native-baseline',mode='disabled')
    started=time.perf_counter()
    try:
        runner=native.SLAM(cfg,save_dir=str(OUT),save_interval=1000,iters=50)
        runner.run()
        status={'status':'complete','seconds':time.perf_counter()-started}
    except BaseException as exc:
        status={'status':'failed','error':repr(exc),'seconds':time.perf_counter()-started}
        for process in native.mp.active_children():
            process.terminate()
            process.join(timeout=5)
        raise
    finally:
        (OUT/'status.json').write_text(json.dumps(status,indent=2))
        native.wandb.finish()
