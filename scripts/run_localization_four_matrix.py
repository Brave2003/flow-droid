#!/usr/bin/env python3
"""Resumable, admission-controlled localization matrix. Default is dry-run."""
import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
import signal
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.evaluate_localization_matrix import SCENES, ARMS, metrics_complete, load_checkpoint
PYTHON='/home/zhaoyong/miniconda3/envs/flow-droid/bin/python'
DEFAULT_ROOT=ROOT/'Outputs/localization_four_methods_20261101'
CONFIGS=ROOT/'configs/flow_droid/localization_four_20261101'
GPUS=(1,2,3)


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1048576),b''): h.update(chunk)
    return h.hexdigest()


def write_json(path, data):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n'); os.replace(tmp,path)


def process_info(pid):
    try:
        s=Path(f'/proc/{int(pid)}/stat').read_text(); fields=s[s.rfind(')')+2:].split()
        return {'state':fields[0], 'pgid':int(fields[2]), 'session':int(fields[3]), 'start':fields[19]}
    except (OSError,ValueError,IndexError): return None


def same_process(pid,start):
    p=process_info(pid)
    return bool(p and p['start']==str(start) and p['state']!='Z')


def group_alive(pgid, exclude=None):
    for path in Path('/proc').iterdir():
        if not path.name.isdigit() or int(path.name)==exclude: continue
        info=process_info(int(path.name))
        if info and info['pgid']==pgid and info['state']!='Z': return True
    return False


def can_admit(gpu,kind,owned,free_mib,train_min_mib,eval_min_mib):
    if gpu not in GPUS or kind not in ('train','eval') or len(owned)>=2: return False
    if kind in owned: return False
    return free_mib >= (train_min_mib if kind=='train' else eval_min_mib)


def gpu_free(gpu):
    if gpu not in GPUS: raise ValueError('physical GPU not permitted')
    text=subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True)
    return int(text.strip().splitlines()[0])


def gpu_uuid(gpu):
    if gpu not in GPUS: raise ValueError('physical GPU not permitted')
    return subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-gpu=uuid','--format=csv,noheader'],text=True).strip()


def gpu_memory_used(gpu, pgid):
    """NVML nvidia-smi sample for processes belonging to the owned process group."""
    try:
        uuid=gpu_uuid(gpu)
        rows=subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-compute-apps=pid,gpu_uuid,used_gpu_memory','--format=csv,noheader,nounits'],text=True)
        values=[]
        for row in rows.splitlines():
            cols=[x.strip() for x in row.split(',')]
            if len(cols)!=3 or cols[1]!=uuid: continue
            info=process_info(int(cols[0]))
            if info and info['pgid']==pgid: values.append(int(cols[2]))
        return sum(values)
    except (OSError,subprocess.SubprocessError,ValueError): return None


def failure_evidence(attempt):
    attempt=Path(attempt)
    for name in ('tracking_child_error.txt','mapping_child_error.txt'):
        for path in attempt.glob('run/*/'+name):
            if path.is_file(): return str(path)
    for name in ('worker.log','native.log'):
        path=attempt/name
        if path.exists():
            content=path.read_bytes()
            for marker in (b'Traceback (most recent call last)',b'tracking_child_error',b'mapping_child_error'):
                if marker in content: return f'{marker.decode()} in {path}'
    return None


def cleanup_owned(supervisor, supervisor_start, pgid, grace):
    """Signal only revalidated members of this live, dedicated supervisor session."""
    me=process_info(supervisor)
    if not me or me['start']!=str(supervisor_start) or me['pgid']!=pgid or me['session']!=supervisor or pgid!=supervisor:
        return {'permitted':False,'reason':'supervisor session identity mismatch','signalled':[]}
    result={'permitted':True,'signalled':[]}
    def members():
        found=[]
        for path in Path('/proc').iterdir():
            if not path.name.isdigit() or int(path.name)==supervisor: continue
            try:
                if path.stat().st_uid!=os.getuid(): continue
            except OSError: continue
            pid=int(path.name); info=process_info(pid)
            if info and info['pgid']==pgid and info['session']==supervisor and info['state']!='Z': found.append((pid,info['start']))
        return found
    for sig,wait in ((signal.SIGTERM,grace),(signal.SIGKILL,1.0)):
        for pid,start in members():
            current=process_info(pid)
            if not current or current['start']!=start or current['pgid']!=pgid or current['session']!=supervisor: continue
            try:
                os.kill(pid,sig); result['signalled'].append({'pid':pid,'start':start,'signal':sig.name})
            except ProcessLookupError: pass
        until=time.monotonic()+wait
        while members() and time.monotonic()<until: time.sleep(.05)
        if not members(): break
    result['remaining']=[{'pid':pid,'start':start} for pid,start in members()]
    return result


def worker(job):
    attempt=Path(job['attempt']); attempt.mkdir(parents=True,exist_ok=True)
    supervisor=os.getpid(); sup=process_info(supervisor); pgid=os.getpgrp()
    state={'status':'starting','supervisor_pid':supervisor,'supervisor_start':sup['start'],
           'pgid':pgid,'gpu':job['gpu'],'gpu_uuid':job.get('gpu_uuid'),'kind':job['kind'],'command':job['command'],
           'started_unix':time.time(),'peak_nvml_mib':None}
    write_json(attempt/'worker_state.json',state)
    start=time.monotonic(); child=None; rc=None; failure=None
    grace=float(job.get('cleanup_grace_seconds',3.)); normal_grace=float(job.get('descendant_grace_seconds',10.))
    try:
        env=os.environ.copy(); env['CUDA_DEVICE_ORDER']='PCI_BUS_ID'; env['CUDA_VISIBLE_DEVICES']=job.get('gpu_uuid',str(job['gpu']))
        with (attempt/'worker.log').open('ab',buffering=0) as log, (attempt/'nvml.jsonl').open('a') as samples:
            child=subprocess.Popen(job['command'],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
            info=process_info(child.pid)
            state.update(status='running',worker_pid=child.pid,worker_start=info['start'] if info else None)
            write_json(attempt/'worker_state.json',state)
            exited_at=None
            while True:
                rc=child.poll(); evidence=failure_evidence(attempt)
                if evidence: failure=evidence
                if rc is not None and rc!=0 and not failure: failure=f'worker exited with returncode {rc}'
                others=job.get('monitor_group') and group_alive(pgid,exclude=supervisor)
                if rc is not None and exited_at is None: exited_at=time.monotonic()
                if rc is not None and not others: break
                if rc is not None and others and not failure:
                    state['status']='waiting_for_descendants'; write_json(attempt/'worker_state.json',state)
                    if time.monotonic()-exited_at>=normal_grace: failure='descendants did not exit within grace period'
                if failure:
                    state['failure_evidence']=failure
                    state['cleanup']=cleanup_owned(supervisor,sup['start'],pgid,grace) if job.get('monitor_group') else {'permitted':False,'reason':'not a dedicated owned session'}
                    write_json(attempt/'worker_state.json',state)
                    try: rc=child.wait(timeout=2.)
                    except subprocess.TimeoutExpired: rc=None
                    break
                used=gpu_memory_used(job['gpu'],pgid)
                samples.write(json.dumps({'unix':time.time(),'owned_mib':used})+'\n'); samples.flush()
                if used is not None: state['peak_nvml_mib']=max(state['peak_nvml_mib'] or 0,used)
                time.sleep(job.get('sample_seconds',5))
            evidence=failure_evidence(attempt)
            if evidence: failure=evidence
    except BaseException as exc:
        failure=f'supervisor error: {exc!r}'
        if child is not None and child.poll() is None and job.get('monitor_group'):
            state['cleanup']=cleanup_owned(supervisor,sup['start'],pgid,grace)
            try: rc=child.wait(timeout=2.)
            except subprocess.TimeoutExpired: rc=None
    state.update(status='complete' if rc==0 and not failure else 'failed',returncode=rc,
                 seconds=time.monotonic()-start,finished_unix=time.time())
    if failure: state['failure_evidence']=failure
    if rc is not None: (attempt/'worker.rc').write_text(str(rc)+'\n')
    write_json(attempt/'worker_state.json',state)
    return rc if rc is not None and rc!=0 else (0 if state['status']=='complete' else 1)


def attempt_status(attempt,validator=None):
    attempt=Path(attempt); state_path=attempt/'worker_state.json'; launch=attempt/'launch.json'
    state=json.loads(state_path.read_text()) if state_path.exists() else {}
    identity=state
    if not state and launch.exists(): identity=json.loads(launch.read_text())
    if identity.get('supervisor_pid') and same_process(identity['supervisor_pid'],identity.get('supervisor_start')): return 'running'
    if state.get('worker_pid') and same_process(state['worker_pid'],state.get('worker_start')): return 'orphaned'
    if state.get('pgid') and group_alive(state['pgid']): return 'orphaned'
    rc=attempt/'worker.rc'
    if not rc.exists(): return 'interrupted'
    try: code=int(rc.read_text().strip())
    except ValueError: return 'invalid'
    if code!=0 or state.get('status')=='failed' or state.get('failure_evidence'): return 'failed'
    if not state or state.get('status')!='complete' or state.get('returncode')!=0: return 'invalid'
    if validator is not None and not validator(): return 'invalid'
    return 'complete'


def should_launch(attempt,retry_failed=False):
    status=attempt_status(attempt)
    return status in ('failed','invalid','interrupted') and retry_failed


def latest(base):
    paths=sorted(base.glob('attempt-*'),key=lambda p:int(p.name.split('-')[-1])) if base.exists() else []
    return paths[-1] if paths else None


def start_job(base, job):
    base.mkdir(parents=True,exist_ok=True); old=latest(base)
    n=1 if old is None else int(old.name.split('-')[-1])+1
    attempt=base/f'attempt-{n:03d}'; attempt.mkdir()
    job=dict(job,attempt=str(attempt),monitor_group=True); write_json(attempt/'job.json',job)
    with (attempt/'supervisor.log').open('ab',buffering=0) as log:
        p=subprocess.Popen([PYTHON,str(Path(__file__).resolve()),'--worker-json',str(attempt/'job.json')],
          cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    info=process_info(p.pid)
    write_json(attempt/'launch.json',{'supervisor_pid':p.pid,'supervisor_start':info['start'] if info else None,'gpu':job['gpu'],'pgid':p.pid})
    return attempt


def source_seal():
    head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    dirty=subprocess.check_output(['git','status','--porcelain','--untracked-files=all'],cwd=ROOT,text=True)
    if dirty.strip(): raise RuntimeError('source must be committed and clean before formal --run')
    names=subprocess.check_output(['git','ls-files','-z'],cwd=ROOT).decode().split('\0')
    paths=[n for n in names if n and (n.startswith(('src/','scripts/','configs/')) or n=='run.py') and (ROOT/n).is_file()]
    native={}
    for name in ('diff_gaussian_rasterization._C','droid_backends','lietorch_backends','simple_knn._C'):
        spec=importlib.util.find_spec(name)
        if spec is None or not spec.origin or not Path(spec.origin).is_file(): raise RuntimeError(f'missing native module {name}')
        native[name]={'path':str(Path(spec.origin).resolve()),'sha256':digest(spec.origin)}
    weights={}
    for name in ('pretrained/droid.pth','pretrained/raft-things.pth'):
        path=ROOT/name
        if not path.is_file(): raise RuntimeError(f'missing weight {path}')
        weights[name]={'path':str(path.resolve()),'sha256':digest(path)}
    return {'head':head,'files':{n:digest(ROOT/n) for n in paths},'python':PYTHON,'native':native,'weights':weights}


def input_seal():
    """Seal exactly the reader-associated RGB/depth files and their input lists."""
    from src.utils.datasets import get_dataset
    scenes={}
    for scene,count in SCENES.items():
        cfg=config_validation(scene,'baseline'); cfg['save_gt_poses']=False
        reader=get_dataset(cfg,device='cpu',rectify_depth=True)
        if len(reader)!=count: raise ValueError(f'{scene}: unexpected reader size')
        folder=Path(cfg['data']['input_folder'])
        paths=[folder/'rgb.txt',folder/'depth.txt',folder/'groundtruth.txt']
        paths.extend(Path(p) for p in reader.color_paths); paths.extend(Path(p) for p in reader.depth_paths)
        unique={str(p.resolve()):p.resolve() for p in paths}
        records={}
        for key,path in unique.items():
            stat=path.stat()
            records[key]={'size':stat.st_size,'mtime_ns':stat.st_mtime_ns,'sha256':digest(path)}
        scenes[scene]={'frame_count':count,'files':records}
    return scenes


def verify_input_stats(seal):
    for scene in seal.values():
        for name,record in scene['files'].items():
            stat=Path(name).stat()
            if stat.st_size!=record['size'] or stat.st_mtime_ns!=record['mtime_ns']:
                raise RuntimeError(f'input file changed after seal: {name}')


def verify_seal(seal):
    current=source_seal()
    if current!=seal: raise RuntimeError('source/config changed after matrix seal; refusing launch')


def finish_if_complete(done,total,seal,inputs,collect):
    if done!=total: return False
    verify_seal(seal); verify_input_stats(inputs)
    collect()
    verify_seal(seal); verify_input_stats(inputs)
    return True


def config_validation(scene,arm):
    from src import config
    cfg=config.load_config(str(CONFIGS/f'{scene}__{arm}.yaml'))
    f=cfg['mapping']['flow4d']; t=cfg['tracking']; exp=t['localization_experiments']
    flags={'bootstrap':arm in ('bootstrap','bootstrap_ba_weights'), 'ba_weights':arm in ('ba_weights','bootstrap_ba_weights'),
           'information_keyframes':arm=='information_keyframes'}
    expected={'geometric_pose_window':3 if arm=='geometry_window' else 0,'pose_window':0,'prebirth_pose_iterations':0,
      'init_iterations':1050,'iterations':50,'refine_iterations':4500,'sampling_seed':43,
      'temporal_model':'gmm','screen_radius_pruning':False,'refine_isotropic_weight':0.,'nonrigid_evidence':False,'refine_opacity_only':False}
    if cfg['scene']!=scene or cfg['max_frames']!=-1 or cfg['stride']!=1 or not t['causal_tracking'] or exp!=flags:
        raise ValueError(f'bad scene/flags {scene}/{arm}')
    if any(f.get(k)!=v for k,v in expected.items()): raise ValueError(f'bad mapping options {scene}/{arm}')
    return cfg


def verify_run(run,frame_count,refine_iterations):
    import numpy as np
    run=Path(run)
    try:
        ids=np.loadtxt(run/'traj/est_poses_full.txt',ndmin=2)
        gt=np.loadtxt(run/'gt_poses.txt',ndmin=2)
        manifest=json.loads((run/'flow4d/final_refine_manifest.json').read_text())
        metadata=json.loads((run/'causal_metadata.json').read_text())
        journal=[json.loads(s) for s in (run/'causal_trajectory.jsonl').read_text().splitlines()]
        return (ids.shape==(frame_count,8) and np.isfinite(ids).all() and sorted(ids[:,0].tolist())==list(range(frame_count))
                and gt.shape==(frame_count,8) and np.isfinite(gt).all() and len(journal)==frame_count
                and [x['frame_id'] for x in journal]==list(range(frame_count)) and metadata.get('status')=='complete'
                and manifest['status']=='complete' and manifest['iterations']==refine_iterations
                and (run/'cfg.yaml').is_file() and (run/'flow4d/flow4d_map.pt').is_file()
                and not (run/'tracking_child_error.txt').exists() and not (run/'mapping_child_error.txt').exists())
    except (OSError,ValueError,KeyError,TypeError): return False


def train_valid(attempt,scene):
    return verify_run(attempt/'run'/scene,SCENES[scene],4500)


def record_training_evidence(attempt,scene):
    path=attempt/'training_evidence.json'
    if path.exists(): return
    run=attempt/'run'/scene; model=run/'flow4d/flow4d_map.pt'
    checkpoint=load_checkpoint(model)
    state=checkpoint['state']; dyn=state['dygs'].bool(); total=int(dyn.numel()); dynamic=int(dyn.sum().item())
    if int(checkpoint['nframes'])!=SCENES[scene] or not checkpoint.get('refinement_completed'):
        raise ValueError('map horizon/refinement disagrees with requested run')
    nodes=[int(x) for x in checkpoint['kf_list']]
    if not nodes or len(set(nodes))!=len(nodes) or any(x<0 or x>=SCENES[scene] for x in nodes):
        raise ValueError('invalid map training frame IDs')
    manifest=json.loads((run/'flow4d/final_refine_manifest.json').read_text())
    write_json(path,{'checkpoint':str(model),'checkpoint_sha256':digest(model),
        'effective_config_sha256':digest(run/'cfg.yaml'),
        'source_trajectory_sha256':digest(run/'traj/est_poses_full.txt'),
        'causal_journal_sha256':digest(run/'causal_trajectory.jsonl'),
        'final_refine_manifest':manifest,'gaussians':{'total':total,'dynamic':dynamic,'static':total-dynamic},
        'training_frame_ids':nodes,'global_iteration':int(checkpoint['global_iteration']),
        'refinement_work':json.loads((run/'flow4d/refinement_work.json').read_text()) if (run/'flow4d/refinement_work.json').exists() else None,
        'worker_state':json.loads((attempt/'worker_state.json').read_text())})


def valid_stage(attempt,kind,scene):
    if kind=='train':
        if not train_valid(attempt,scene): return False
        try: record_training_evidence(attempt,scene); return True
        except (OSError,ValueError,KeyError,RuntimeError): return False
    if kind=='active':
        try:
            path=attempt/'output'; m=json.loads((path/'manifest.json').read_text())
            import numpy as np
            ids=np.loadtxt(path/'traj/est_poses_full.txt',ndmin=2)
            rows=[json.loads(x) for x in (path/'frame_audit.jsonl').read_text().splitlines()]
            return (m.get('status')=='complete' and m.get('frame_count')==SCENES[scene] and ids.shape==(SCENES[scene],8)
                    and np.isfinite(ids).all() and sorted(ids[:,0].tolist())==list(range(SCENES[scene]))
                    and len(rows)==SCENES[scene] and [r['frame_id'] for r in rows]==list(range(SCENES[scene]))
                    and m.get('trajectory_sha256')==digest(path/'traj/est_poses_full.txt')
                    and m.get('frame_audit_sha256')==digest(path/'frame_audit.jsonl'))
        except (OSError,ValueError): return False
    try: return metrics_complete(json.loads((attempt/'output/metrics.json').read_text()),SCENES[scene])
    except (OSError,ValueError): return False


def status_for(base,kind,scene):
    a=latest(base)
    return (None,'pending') if a is None else (a,attempt_status(a,lambda:valid_stage(a,kind,scene)))


def link_result(target,link):
    link.parent.mkdir(parents=True,exist_ok=True)
    if link.is_symlink():
        if link.resolve()!=target.resolve(): raise RuntimeError(f'conflicting completed output {link}')
    elif link.exists(): raise RuntimeError(f'refusing overwrite {link}')
    else: link.symlink_to(target.resolve(),target_is_directory=True)


def main():
    p=argparse.ArgumentParser(); p.add_argument('--run',action='store_true'); p.add_argument('--expected-head')
    p.add_argument('--root',type=Path,default=DEFAULT_ROOT); p.add_argument('--retry-failed',action='store_true')
    p.add_argument('--train-min-mib',type=int,default=18000); p.add_argument('--eval-min-mib',type=int,default=3000)
    p.add_argument('--poll-seconds',type=float,default=10); p.add_argument('--worker-json',type=Path,help=argparse.SUPPRESS)
    p.add_argument('--check-run',type=Path,help='verify an existing full or smoke scene directory without GPU')
    p.add_argument('--expected-frames',type=int); p.add_argument('--expected-refine',type=int)
    args=p.parse_args()
    if args.worker_json: sys.exit(worker(json.loads(args.worker_json.read_text())))
    if args.check_run:
        if args.expected_frames is None or args.expected_refine is None: p.error('--check-run needs --expected-frames and --expected-refine')
        valid=verify_run(args.check_run,args.expected_frames,args.expected_refine)
        print(json.dumps({'run':str(args.check_run),'valid':valid,'expected_frames':args.expected_frames,'expected_refine':args.expected_refine}))
        sys.exit(0 if valid else 1)
    for scene in SCENES:
        for arm in ARMS: config_validation(scene,arm)
    if not args.run:
        print(json.dumps({'mode':'dry-run','scenes':SCENES,'arms':ARMS,'seed':43,'gpus':GPUS,'root':str(args.root),
          'train_min_mib':args.train_min_mib,'eval_min_mib':args.eval_min_mib,'jobs':len(SCENES)*len(ARMS)},indent=2)); return
    if not args.expected_head: p.error('--run requires explicit sealed --expected-head')
    seal=source_seal()
    if seal['head']!=args.expected_head: p.error('HEAD differs from expected sealed commit')
    args.root.mkdir(parents=True,exist_ok=True)
    controller_lock=(args.root/'controller.lock').open('a+')
    try: fcntl.flock(controller_lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError: raise RuntimeError('another matrix controller holds the output lock')
    seal_path=args.root/'source_seal.json'
    if seal_path.exists():
        if json.loads(seal_path.read_text())!=seal: raise RuntimeError('existing matrix has different source seal')
    else: write_json(seal_path,seal)
    inputs=input_seal(); inputs_path=args.root/'input_seal.json'
    if inputs_path.exists():
        if json.loads(inputs_path.read_text())!=inputs: raise RuntimeError('reader inputs changed after previous seal')
    else: write_json(inputs_path,inputs)
    retried=set()
    while True:
        verify_seal(seal); verify_input_stats(inputs)
        owned={g:[] for g in GPUS}; last_start={g:0. for g in GPUS}; tasks=[]; done=0; total=0
        for scene in SCENES:
            baseline_base=args.root/'jobs'/scene/'baseline'/'train'
            baseline_attempt,baseline_status=status_for(baseline_base,'train',scene)
            for arm in ARMS:
                base=args.root/'jobs'/scene/arm
                train,ts=status_for(base/'train','train',scene)
                for kind in ('train','active','own_source','common_source'):
                    if kind=='active' and arm!='geometry_window': continue
                    total+=1
                    a,s=status_for(base/kind,kind,scene)
                    if s=='complete':
                        done+=1
                        if kind=='train': link_result(a,args.root/'evaluation'/scene/arm/'training')
                        if kind in ('own_source','common_source'): link_result(a/'output',args.root/'evaluation'/scene/arm/kind)
                    if s in ('running','orphaned'):
                        state_file=a/'worker_state.json'; launch_file=a/'launch.json'
                        info=json.loads((state_file if state_file.exists() else launch_file).read_text())
                        if info.get('gpu') in owned:
                            g=info['gpu']; owned[g].append('train' if kind=='train' else 'eval')
                            last_start[g]=max(last_start[g],info.get('started_unix',time.time()))
                    if s=='pending' or (args.retry_failed and str(base/kind) not in retried and s in ('failed','invalid','interrupted')):
                        if kind!='train' and ts!='complete': continue
                        if kind=='common_source' and baseline_status!='complete': continue
                        tasks.append((scene,arm,kind,base/kind,train,baseline_attempt))
                if ts=='complete':
                    out=args.root/'evaluation'/scene/arm/'trajectory.json'
                    if not out.exists():
                        active,active_status=status_for(base/'active','active',scene)
                        if arm!='geometry_window' or active_status=='complete':
                            from scripts.evaluate_localization_matrix import trajectory
                            trajectory(train/'run'/scene,out,active/'output' if arm=='geometry_window' else None)
        if done==total:
            from scripts.evaluate_localization_matrix import collect
            if finish_if_complete(done,total,seal,inputs,lambda:collect(args.root)):
                print('matrix complete'); return
        verified=False
        for scene,arm,kind,base,train,baseline in tasks:
            category='train' if kind=='train' else 'eval'; chosen=None
            for gpu in GPUS:
                try: available=gpu_free(gpu)
                except (OSError,ValueError,subprocess.SubprocessError): continue
                if time.time()-last_start[gpu] >= 60 and can_admit(gpu,category,owned[gpu],available,args.train_min_mib,args.eval_min_mib): chosen=gpu; break
            if chosen is None: continue
            if not verified: verify_seal(seal); verify_input_stats(inputs); verified=True
            # Output paths use the upcoming immutable attempt directory.
            old=latest(base); number=1 if old is None else int(old.name.split('-')[-1])+1
            attempt=base/f'attempt-{number:03d}'; out=attempt/'output'
            if kind=='train':
                cmd=[PYTHON,'run.py','--config',str(CONFIGS/f'{scene}__{arm}.yaml'),'--seed','43','--output',str(attempt/'run')]
            else:
                run=train/'run'/scene; checkpoint=run/'flow4d/flow4d_map.pt'
                if kind=='active':
                    cmd=[PYTHON,'scripts/refine_localization_full_trajectory.py','--checkpoint',str(checkpoint),'--source-run',str(run),'--output',str(out),'--device','cuda:0']
                else:
                    source=run
                    if kind=='common_source':
                        adapter=attempt/'adapter'
                        # start_job creates attempt, so let the worker construct adapter first.
                        cmd=[PYTHON,str(Path(__file__).resolve()),'--prepare-eval',str(run),str(baseline/'run'/scene),str(adapter),str(checkpoint),str(out)]
                    else: cmd=[PYTHON,'scripts/evaluate_full_sequence.py','--checkpoint',str(checkpoint),'--source-run',str(source),'--output',str(out),'--device','cuda:0']
            if latest(base) is not None: retried.add(str(base))
            start_job(base,{'command':cmd,'gpu':chosen,'gpu_uuid':gpu_uuid(chosen),'kind':category,'sample_seconds':5}); owned[chosen].append(category); last_start[chosen]=time.time()
        if not tasks and not any(owned.values()):
            raise RuntimeError('matrix blocked by failed/interrupted stages; inspect and use --retry-failed')
        time.sleep(args.poll_seconds)


if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='--prepare-eval':
        from scripts.evaluate_localization_matrix import make_adapter
        run,baseline,adapter,checkpoint,out=map(Path,sys.argv[2:])
        make_adapter(run,baseline,adapter)
        os.execv(PYTHON,[PYTHON,'scripts/evaluate_full_sequence.py','--checkpoint',str(checkpoint),'--source-run',str(adapter),'--output',str(out),'--device','cuda:0'])
    main()
