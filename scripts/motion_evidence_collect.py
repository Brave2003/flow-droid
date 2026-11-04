#!/usr/bin/env python3
"""Collect B/C results only after independent receipt, config and frame checks."""
import importlib.util,json,time,traceback
from pathlib import Path
import yaml
H=Path.home(); LIVE=H/'code/Flow-Droid-live-runs/brave'; ROOT=LIVE/'motion-evidence-study-20261104'; OLD=LIVE/'motion-15-5090-rerun-20261104'; spec=importlib.util.spec_from_file_location('runner',LIVE/'motion-20261103/runner.py'); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
def read(p): return json.loads(Path(p).read_text())
def from_job(attempt):
 job=read(Path(attempt)/'job.json'); cmd=job['command']; return Path(cmd[cmd.index('--output')+1])/'metrics.json'
def select(name, bmetrics, bruncfg, bcheckpoint, pre=None):
 if name.startswith('bonn_'):
  old=OLD/'bonn/jobs'/name/'attempt-001'; crun=old/'run'/name; cm=old/'own_source/metrics.json'; assert read(old/'train.rc.json')['actual_returncode']==0 and read(old/'eval.rc.json')['actual_returncode']==0; count=read(old/'preflight.json')['frame_count']; audit=old/'training_validation.json'; assert read(audit)['valid']
 else:
  reuse=read(OLD/'tum/reuse_audit.json'); static=read(OLD/'tum/static_ledger.json'); row=reuse.get(name) or next(x for x in static.values() if x['scene']==name); crun=Path(row['train_attempt'])/'run'/name; cm=from_job(row['own_eval_attempt']); count=row['frame_count']; assert m.sha256(cm)==row['metrics_sha256']; audit=OLD/'tum/reuse_audit.json' if name in reuse else OLD/'tum/static_ledger.json'
 c=yaml.safe_load((crun/'cfg.yaml').read_text()); b=yaml.safe_load(Path(bruncfg).read_text()); c['mapping']['flow4d']['temporal_motion_support']=False
 # These fields describe provenance, not the scientific configuration.
 for cfg in (b,c): cfg.pop('inherit_from',None); cfg['data'].pop('output',None)
 if b!=c: raise ValueError('B/C effective config mismatch; no comparison')
 if pre: assert m.sha256(crun/'flow4d/flow4d_map.pt')==pre['candidate_checkpoint_sha256']
 B=m.validate_metrics(bmetrics,count); C=m.validate_metrics(cm,count); ids=set(range(count))-set(B['training_frame_ids'])-set(C['training_frame_ids']); assert ids
 result={'scene':name,'frame_count':count,'camera_protocol':'each arm own trajectory; no causal attribution solely to reconstruction','baseline_status':'not compared: matching same-host accepted baseline not independently established','candidate_audit':str(audit),'B':{'metrics':str(bmetrics),'metrics_sha256':m.sha256(bmetrics),'checkpoint_sha256':m.sha256(bcheckpoint),'all':m.selection(B,set(range(count))),'common_nontraining':m.selection(B,ids)},'C':{'metrics':str(cm),'metrics_sha256':m.sha256(cm),'checkpoint_sha256':m.sha256(crun/'flow4d/flow4d_map.pt'),'all':m.selection(C,set(range(count))),'common_nontraining':m.selection(C,ids)},'common_nontraining_frame_ids':sorted(ids),'config_match':'identical except temporal_motion_support, data.output and inheritance metadata'}
 m.write_json(ROOT/'comparisons'/f'{name}.json',result)
def collect_static():
 name='freiburg3_sitting_static'; old=LIVE/'motion-20261103/static_ablation/nonrigid_only'; state=read(old/'state.json'); assert state['stages']['train']['worker_state']['returncode']==0 and state['stages']['own_source']['worker_state']['returncode']==0
 run=Path(state['train_attempt'])/'run'/name; select(name,old/'own_source/metrics.json',run/'cfg.yaml',run/'flow4d/flow4d_map.pt')
def collect(root):
 pre=read(root/'preflight.json'); out=read(root/'result.json'); run=Path(out['train'])/'run'/pre['scene']; bmetrics=Path(out['evaluation'])/'output/metrics.json'; assert m.sha256(bmetrics)==out['metrics_sha256']; select(pre['scene'],bmetrics,run/'cfg.yaml',run/'flow4d/flow4d_map.pt',pre)
while True:
 try:
  if not (ROOT/'comparisons/freiburg3_sitting_static.json').exists() and not (ROOT/'comparisons/freiburg3_sitting_static.error.json').exists():
   try: collect_static()
   except Exception: m.write_json(ROOT/'comparisons/freiburg3_sitting_static.error.json',{'traceback':traceback.format_exc()})
  for p in sorted((ROOT/'jobs').glob('*/result.json')):
   dest=ROOT/'comparisons'/f'{p.parent.name}.json'; error=dest.with_suffix('.error.json')
   if dest.exists() or error.exists(): continue
   try: collect(p.parent)
   except Exception: m.write_json(error,{'traceback':traceback.format_exc()})
  if len(list((ROOT/'comparisons').glob('*.json')))>=15: break
 except Exception: traceback.print_exc()
 time.sleep(60)
