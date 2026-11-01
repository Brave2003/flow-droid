"""Append a matched opacity-only final refinement to sealed P0; no online replay."""
import argparse,hashlib,json,math,sys,time,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
P0='7687c50f833f8b26b39fd23d81f8d09f314002961dfe2023ceae9a2034299f25'
NATIVE='a77f892a6ddd96884d48aec092c9e58da8b6b8e10be9dc116ff9a25aad7ddcbb'
def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for c in iter(lambda:f.read(1048576),b''):h.update(c)
 return h.hexdigest()
def camera_snapshot(camera):
 import numpy as np
 import torch
 result={}
 for name,value in sorted(vars(camera).items()):
  if name=='backend':continue
  if torch.is_tensor(value):
   arr=value.detach().cpu().contiguous().numpy()
  elif isinstance(value,np.ndarray):
   arr=np.ascontiguousarray(value)
  elif value is None or isinstance(value,(bool,int,float,str)):
   result[name]=value;continue
  else:
   raise ValueError('unsupported camera field: '+name)
  result[name]={'dtype':str(arr.dtype),'shape':list(arr.shape),'sha256':hashlib.sha256(arr.tobytes()).hexdigest()}
 return result


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--evidence',type=Path);p.add_argument('--weight',type=float,default=0.);p.add_argument('--min-free-weight',type=float,default=.01);p.add_argument('--ray-samples',type=int,default=1);p.add_argument('--iterations',type=int,default=4500);p.add_argument('--seed',type=int,default=43);p.add_argument('--device',default='cuda:0');a=p.parse_args()
 if (a.iterations<1 or a.ray_samples<1 or a.seed!=43 or not math.isfinite(a.weight) or a.weight<0 or not math.isfinite(a.min_free_weight) or a.min_free_weight<.01 or (a.output.exists() and any(a.output.iterdir()))):p.error('invalid weight, threshold, budget, seed or output')
 if a.weight and a.evidence is None:p.error('positive weight requires confirmed ray evidence file')
 if sha(a.checkpoint)!=P0:raise ValueError('expected P0 final checkpoint')
 import torch
 import diff_gaussian_rasterization._C as native
 from src.utils.common import setup_seed
 from src.flow_droid.mapping.checkpoint import load_map
 if sha(native.__file__)!=NATIVE:raise ValueError('unexpected native rasterizer')
 start=time.perf_counter();setup_seed(a.seed)
 overrides={'refine_iterations':a.iterations,'refine_exposure':False,'refine_view_limit':0,'refine_seed':a.seed,'isotropic_weight':0.,'refine_opacity_only':True,'refine_opacity_ray_weight':a.weight,'refine_opacity_ray_min_weight':a.min_free_weight,'refine_opacity_ray_samples':a.ray_samples}
 if a.evidence:overrides['refine_opacity_ray_evidence_path']=str(a.evidence.resolve())
 backend=load_map(a.checkpoint,a.output/'flow4d',a.device,trainable=True,overrides=overrides);gs=backend.gaussians
 if len(gs.dygs)!=33519 or int(gs.dygs.sum())!=8051 or len(gs.kf_list)!=196 or not backend.refinement_completed:raise ValueError('unexpected P0 topology or stage')
 camera_before={uid:camera_snapshot(camera) for uid,camera in backend.viewpoints.items()}
 gradient_flags={group['name']:[bool(p.requires_grad) for p in group['params']] for group in gs.optimizer.param_groups}
 backend.save('fork_start.pt');backend.evaluate('before_refine',ground_truth=None);setup_seed(a.seed);backend.color_refinement(dynamic_network='offset')
 # Verify every original non-opacity tensor and each offset is bitwise unchanged.
 original=torch.load(str(a.checkpoint),map_location='cpu',weights_only=False,mmap=True);unchanged={}
 for name,value in original['state'].items():
  if name in ('_gmm_logits','_gmm_amp'):continue
  unchanged[name]=torch.equal(value,getattr(gs,name).detach().cpu())
 unchanged['offsets']=len(original['offsets'])==len(gs._delta_xyz) and all(torch.equal(x,y.detach().cpu()) for x,y in zip(original['offsets'],gs._delta_xyz))
 camera_after={uid:camera_snapshot(camera) for uid,camera in backend.viewpoints.items()}
 unchanged['all_camera_fields']=camera_before==camera_after
 unchanged['original_parameter_gradient_flags']=all(gradient_flags[g['name']]==[bool(p.requires_grad) for p in g['params']] for g in gs.optimizer.param_groups if g['name'] in gradient_flags)
 if not all(unchanged.values()):raise RuntimeError('frozen P0 field changed: '+str([k for k,v in unchanged.items() if not v]))
 old_optimizer=original['optimizer'];current=gs.optimizer.state_dict();unchanged_optimizer=all(k in current['state'] and all(torch.equal(v,current['state'][k][n].cpu()) if torch.is_tensor(v) else v==current['state'][k][n] for n,v in item.items()) for k,item in old_optimizer['state'].items())
 if not unchanged_optimizer:raise RuntimeError('original Adam state changed')
 backend.save();backend.evaluate('after_refine',ground_truth=None)
 if sha(a.checkpoint)!=P0:raise RuntimeError('parent checkpoint changed')
 info={'status':'complete','mode':'additional opacity-only refinement of P0 final; not online replay','checkpoint_sha256':P0,'final_map_sha256':sha(backend.output/'flow4d_map.pt'),'source_head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),'native_sha256':sha(native.__file__),'script_sha256':sha(__file__),'iterations':a.iterations,'seed':a.seed,'weights':{'ray':a.weight,'min_free':a.min_free_weight,'ray_samples':a.ray_samples},'evidence':str(a.evidence) if a.evidence else None,'evidence_sha256':sha(a.evidence) if a.evidence else None,'effective_options':backend.options,'frozen_fields_bitwise':unchanged,'camera_field_names':sorted(next(iter(camera_before.values())).keys()),'camera_count':len(camera_before),'original_optimizer_state_unchanged':unchanged_optimizer,'optimizer_semantics':'Fresh Adam only on logits, independent means/scales and amplitude during this run; original Adam restored unchanged for checkpoint storage; fresh moments are not persisted. New schema is evaluation-only to prevent stale-moment resume.','seconds':time.perf_counter()-start,'peak_torch_cuda_bytes':torch.cuda.max_memory_allocated(backend.device)}
 (a.output/'refine_manifest.json').write_text(json.dumps(info,indent=2,allow_nan=False)+'\n');print(json.dumps(info,indent=2))
if __name__=='__main__':main()
