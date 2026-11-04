#!/usr/bin/env python3
"""Join archived accepted baselines to independently matched B/C receipts."""
import importlib.util,json,time,traceback
from pathlib import Path
import yaml
H=Path.home(); LIVE=H/'code/Flow-Droid-live-runs/brave'; ROOT=LIVE/'motion-evidence-study-20261104'; spec=importlib.util.spec_from_file_location('runner',LIVE/'motion-20261103/runner.py'); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
def read(p): return json.loads(Path(p).read_text())
def baseline(name):
 if name=='freiburg3_sitting_static':
  d=LIVE/'motion-20261103/static_ablation/reference/baseline'; return d/'run_cfg.yaml',d/'metrics.json',d/'job.json',d/'worker_state.json',None
 if name in ('freiburg3_sitting_rpy','freiburg3_sitting_xyz'):
  d=LIVE/'motion-20261103/baseline'/name; return d/'train/cfg.yaml',d/'own_source/metrics.json',d/'train/job.json',d/'train/worker_state.json',None
 if name in ('freiburg3_walking_rpy','freiburg3_walking_xyz'):
  d=LIVE/'motion-15-20261104/tum/brave_transfer'/name; return d/'cfg.yaml',d/'metrics.json',d/'train_job.json',d/'train_worker.rc',d/'input_seal.json'
 if name in ('bonn_synchronous','bonn_synchronous2'):
  d=LIVE/'motion-15-20261104/bonn/transfer'/name; return d/'cfg.yaml',d/'metrics.json',d/'train_job.json',d/'train_worker.rc',d/'input_seal.json'
 return None
def run(path):
 pair=read(path); name=pair['scene']; paths=baseline(name)
 if paths is None:
  m.write_json(ROOT/'three_arm'/f'{name}.json',{'scene':name,'status':'baseline_unavailable','B_C_comparison':str(path)}); return
 cfgp,mp,jobp,rcp,seal=paths; job=read(jobp)
 if rcp.suffix=='.json': assert read(rcp)['returncode']==0
 else: assert int(rcp.read_text())==0
 a=yaml.safe_load(cfgp.read_text()); root=ROOT/'jobs'/name
 if name=='freiburg3_sitting_static': bcfg=LIVE/'motion-20261103/static_ablation/nonrigid_only/train/attempt-001/run'/name/'cfg.yaml'
 else: bcfg=Path(read(root/'result.json')['train'])/'run'/name/'cfg.yaml'
 b=yaml.safe_load(bcfg.read_text()); a['mapping']['flow4d']['nonrigid_evidence']=True; a['mapping']['flow4d']['temporal_motion_support']=False
 for x in (a,b): x.pop('inherit_from',None); x['data'].pop('output',None); x['data']['input_folder']=Path(x['data']['input_folder']).name
 if a!=b: raise ValueError('baseline effective config differs beyond arm flags and input/output paths')
 A=m.validate_metrics(mp,pair['frame_count']); B=m.validate_metrics(pair['B']['metrics'],pair['frame_count']); C=m.validate_metrics(pair['C']['metrics'],pair['frame_count']); ids=set(range(pair['frame_count']))-set(A['training_frame_ids'])-set(B['training_frame_ids'])-set(C['training_frame_ids']); assert ids
 checks={'baseline_config_arm_budget_seed_match':True,'baseline_input_basename_match':True,'baseline_input_content':'unverified: transferred input seal unavailable'}
 if seal and seal.exists():
  s=read(seal); old=Path(yaml.safe_load(cfgp.read_text())['data']['input_folder']); local=Path(yaml.safe_load(bcfg.read_text())['data']['input_folder'])
  for p,r in s['files'].items(): assert m.sha256(local/Path(p).relative_to(old))==r['sha256']
  checks['baseline_input_content']='all archived input seal file hashes independently checked'; checks['input_seal_sha256']=m.sha256(seal)
 result={'scene':name,'frame_count':pair['frame_count'],'status':'three_arm' if seal and seal.exists() else 'three_arm_input_content_not_independently_verified','source':'accepted archived baseline trained on lishui; B and C from 5090','camera_protocol':'each arm own camera; differences cannot be attributed solely to reconstruction','checks':checks,'baseline_job':str(jobp),'baseline_cfg_sha256':m.sha256(cfgp),'B_C_comparison':str(path),'common_nontraining_frame_ids':sorted(ids),'A':{'metrics':str(mp),'metrics_sha256':m.sha256(mp),'all':m.selection(A,set(range(pair['frame_count']))),'common_nontraining':m.selection(A,ids)},'B':{'metrics':pair['B']['metrics'],'all':m.selection(B,set(range(pair['frame_count']))),'common_nontraining':m.selection(B,ids)},'C':{'metrics':pair['C']['metrics'],'all':m.selection(C,set(range(pair['frame_count']))),'common_nontraining':m.selection(C,ids)}}
 m.write_json(ROOT/'three_arm'/f'{name}.json',result)
while True:
 for p in sorted((ROOT/'comparisons').glob('*.json')):
  if p.name.endswith('.error.json'): continue
  dest=ROOT/'three_arm'/p.name; err=dest.with_suffix('.error.json')
  if dest.exists() or err.exists(): continue
  try: run(p)
  except Exception: m.write_json(err,{'traceback':traceback.format_exc()})
 if len(list((ROOT/'three_arm').glob('*.json')))>=15: break
 time.sleep(60)
