"""Prepare conservative P0 source-ray evidence; no optimization."""
import argparse, hashlib, json, subprocess, sys, time
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
P0='7687c50f833f8b26b39fd23d81f8d09f314002961dfe2023ceae9a2034299f25'
NATIVE='a77f892a6ddd96884d48aec092c9e58da8b6b8e10be9dc116ff9a25aad7ddcbb'
def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for c in iter(lambda:f.read(1048576),b''):h.update(c)
 return h.hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--visibility',type=Path,required=True);p.add_argument('--visibility-manifest',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--device',default='cuda:0');a=p.parse_args()
 if sha(a.checkpoint)!=P0:raise ValueError('expected P0 final map')
 vm=json.loads(a.visibility_manifest.read_text())
 if vm['checkpoint_sha256']!=P0 or vm['native_sha256']!=NATIVE or vm['arrays_sha256']!=sha(a.visibility) or vm.get('script_sha256')!='bfebb04ba02abf0c459209519ecf6be3fbfe4a636f436522e9fba45afafa07d0':raise ValueError('visibility cache provenance mismatch')
 import diff_gaussian_rasterization._C as native
 if sha(native.__file__)!=NATIVE:raise ValueError('native mismatch')
 from src.flow_droid.mapping.checkpoint import load_map
 from src.flow_droid.mapping.opacity_ray_evidence import prepare_ray_evidence
 a.output.mkdir(parents=True,exist_ok=False);start=time.perf_counter();backend=load_map(a.checkpoint,a.output/'state',a.device,trainable=True);gs=backend.gaussians
 data=np.load(a.visibility);uids=data['uids'];dynamic=data['dynamic'];visible=data['source_visible_all']
 if not np.array_equal(uids,np.asarray(gs.kf_list)) or not np.array_equal(dynamic,gs.dygs.cpu().numpy()) or len(uids)!=196:raise ValueError('visibility row or camera mismatch')
 hashes={'source_checkpoint':P0,'native':NATIVE,'visibility':sha(a.visibility),'visibility_manifest':sha(a.visibility_manifest),'visibility_producer':vm['script_sha256'],'ray_module':sha(ROOT/'src/flow_droid/mapping/opacity_ray_evidence.py'),'ray_tiles':sha(ROOT/'src/flow_droid/mapping/opacity_ray_tiles.py'),'nonrigid_evidence':sha(ROOT/'src/flow_droid/mapping/nonrigid_evidence.py'),'flow_estimator_source':sha(ROOT/'src/flow_droid/mapping/u2d_flow.py'),'raft_weights':backend.flow.weight_sha256,'raft_scale':backend.flow.scale,'raft_iterations':backend.flow.iterations,'renderer':sha(ROOT/'src/flow_droid/mapping/reference/renderer.py'),'script':sha(__file__),'source_head_start':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()}
 (a.output/'provenance_start.json').write_text(json.dumps(hashes,indent=2)+'\n')
 evidence=prepare_ray_evidence(backend,visible);evidence['provenance']=hashes;evidence['uids']=list(map(int,uids));evidence['counts']['seconds']=time.perf_counter()-start
 temp=a.output/'pairs.pt.tmp';torch.save(evidence,temp);temp.replace(a.output/'pairs.pt');counts=evidence['counts'];counts.update(status='complete',pairs_sha256=sha(a.output/'pairs.pt'),provenance=hashes,source_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),peak_torch_cuda_bytes=torch.cuda.max_memory_allocated(backend.device));(a.output/'coverage.json').write_text(json.dumps(counts,indent=2,allow_nan=False)+'\n');print('COMPLETE',json.dumps(counts),flush=True)
if __name__=='__main__':main()
