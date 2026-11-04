#!/usr/bin/env python3
"""Run the missing evidence-only motion arms; never rerun successful controls."""
import fcntl, hashlib, importlib.util, json, os, subprocess, sys, time, traceback
from pathlib import Path
import yaml
H=Path.home(); LIVE=H/'code/Flow-Droid-live-runs/brave'; ROOT=LIVE/'motion-evidence-study-20261104'; OLD=LIVE/'motion-15-5090-rerun-20261104'; WT=H/'code/Flow-Droid/DROID-W/worktrees/motion-evidence-study-20261104'; GPU=int(sys.argv[1])
spec=importlib.util.spec_from_file_location('runner',LIVE/'motion-20261103/runner.py'); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
m.CAMPAIGN=ROOT; m.GPU=GPU; m.PY=str(H/'.local/share/flow-droid/env/bin/python')
SEALED=m.SNAP; source=m.verify_source(); m.SNAP=WT; m.verify_source=lambda: source
os.chdir(WT)
def read(p): return json.loads(Path(p).read_text())
def sha(p): return m.sha256(p)
def admission(stage,required=None,sleep_seconds=30):
 while True:
  state=m.gpu_state(); permitted={6833} if GPU==2 else set(); threshold=m.MIN_FREE_MIB if required is None else required
  ok=state['free_mib']>=threshold and all(a['pid'] in permitted for a in state['apps'])
  m.append_jsonl(ROOT/'admission.jsonl',{'stage':stage,'gpu':GPU,'required_free_mib':threshold,'permitted_pids':sorted(permitted),'admitted':ok,**state})
  if ok: return state
  time.sleep(sleep_seconds)
m.admission=admission
T=read(OLD/'tum/reuse_audit.json'); S=read(OLD/'tum/static_ledger.json')
scenes={}
for name, row in T.items():
 a=Path(row['train_attempt']); state=read(a/'worker_state.json'); scenes[name]={'attempt':str(a),'peak':state['peak_gpu_used_mib'],'count':row['frame_count'],'metric_hash':row['metrics_sha256'],'candidate_audit':str(OLD/'tum/reuse_audit.json')}
for key,row in S.items():
 name=row['scene']; a=Path(row['train_attempt']); state=read(a/'worker_state.json'); scenes[name]={'attempt':str(a),'peak':state['peak_gpu_used_mib'],'count':row['frame_count'],'metric_hash':row['metrics_sha256'],'candidate_audit':str(OLD/'tum/static_ledger.json')}
for p in sorted((OLD/'bonn/jobs').glob('*/attempt-001')):
 name=p.parent.name; rc=read(p/'train.rc.json'); peak=rc['peak_gpu_used_mib']
 pre=read(p/'preflight.json'); scenes[name]={'attempt':str(p),'peak':peak,'count':pre['frame_count'],'candidate_audit':str(p/'training_validation.json'),'bonn':True}
# A pre-existing completed sitting_static B arm is intentionally not scheduled.
assign={0:['freiburg3_sitting_rpy','bonn_person_tracking2','bonn_placing_nonobstructing_box3'],
        1:['freiburg3_walking_xyz','freiburg3_sitting_xyz','bonn_person_tracking'],
        2:['bonn_balloon2','bonn_placing_nonobstructing_box2','bonn_balloon','bonn_placing_nonobstructing_box'],
        3:['bonn_synchronous2','freiburg3_walking_rpy','freiburg3_walking_static','bonn_synchronous']}
for name in assign[GPU]:
 root=ROOT/'jobs'/name; root.mkdir(parents=True,exist_ok=True)
 with (root/'owner.lock').open('w') as lock:
  try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  except BlockingIOError: continue
  try:
   info=scenes[name]; old=Path(info['attempt']); run=old/'run'/name
   if (root/'train').exists() or (root/'own_source').exists(): raise RuntimeError('existing attempt: refusing duplicate')
   if info.get('bonn'):
    rc=read(old/'train.rc.json'); assert rc['actual_returncode']==0,rc
    assert read(old/'eval.rc.json')['actual_returncode']==0; count=info['count']
   else:
    state=read(old/'worker_state.json'); assert state['returncode']==0; count=info['count']
   valid,detail=m.validate_run(run,count)
   if not valid: raise RuntimeError('candidate validation failed '+repr(detail))
   cfg=yaml.safe_load((run/'cfg.yaml').read_text()); assert cfg['scene']==name and cfg['setup_seed']==43 and cfg['stride']==1 and cfg['max_frames']==-1
   f=cfg['mapping']['flow4d']; assert f['nonrigid_evidence'] and f['temporal_motion_support'] and (f['init_iterations'],f['iterations'],f['refine_iterations'],f['refine_isotropic_weight'],f['sampling_seed'])==(1050,50,4500,0.0,43)
   f['temporal_motion_support']=False; cfg['data']['output']=str(root/'train/attempt-001/run')
   config=root/'evidence_only.yaml'; config.write_text(yaml.safe_dump(cfg,sort_keys=True))
   candidate_cfg=yaml.safe_load((run/'cfg.yaml').read_text()); expected=yaml.safe_load(config.read_text()); candidate_cfg['mapping']['flow4d']['temporal_motion_support']=False; candidate_cfg['data']['output']=expected['data']['output']; assert candidate_cfg==expected
   m.write_json(root/'preflight.json',{'scene':name,'candidate_run':str(run),'candidate_cfg_sha256':sha(run/'cfg.yaml'),'evidence_cfg_sha256':sha(config),'candidate_checkpoint_sha256':sha(run/'flow4d/flow4d_map.pt'),'candidate_trajectory_sha256':sha(run/'traj/est_poses_full.txt'),'candidate_audit':info['candidate_audit'],'candidate_validation':detail,'source':source,'worktree_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),'frame_count':count,'peak_mib':info['peak'],'required_free_mib':info['peak']+4096,'baseline_status':'not independently established; use existing baseline receipts only after matching','config_difference':['mapping.flow4d.temporal_motion_support','data.output']})
   m.MIN_FREE_MIB=info['peak']+4096; a=root/'train/attempt-001'; state=m.launch([m.PY,'run.py','--config',str(config),'--seed','43','--output',str(a/'run')],a,'train')
   if state['returncode']!=0: raise RuntimeError('train rc '+str(state['returncode']))
   run=a/'run'/name; valid,detail=m.validate_run(run,count)
   if not valid: raise RuntimeError('B run validation failed '+repr(detail))
   m.MIN_FREE_MIB=info['peak']+4096; e=root/'own_source/attempt-001'; result=m.launch([m.PY,'scripts/evaluate_full_sequence.py','--checkpoint',str(run/'flow4d/flow4d_map.pt'),'--source-run',str(run),'--output',str(e/'output'),'--device','cuda:0','--pose-source','source'],e,'own_source')
   if result['returncode']!=0: raise RuntimeError('eval rc '+str(result['returncode']))
   metrics=e/'output/metrics.json'; data=m.validate_metrics(metrics,count)
   m.write_json(root/'result.json',{'scene':name,'frame_count':count,'validation':detail,'train':str(a),'evaluation':str(e),'checkpoint_sha256':sha(run/'flow4d/flow4d_map.pt'),'trajectory_sha256':sha(run/'traj/est_poses_full.txt'),'metrics_sha256':sha(metrics),'all_frames':m.selection(data,set(range(count))),'training_frame_ids':data['training_frame_ids'],'baseline_status':'not independently established'})
  except Exception:
   m.write_json(root/'failure.json',{'time':time.time(),'traceback':traceback.format_exc()}); traceback.print_exc()
