"""Run the two dynamic baselines sequentially on GPU 3, stopping on any failure."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid
import yaml

BASE = Path.home() / "code/baselines-reval"
DATA = Path.home() / "code/Flow-Droid-data/BONN"
AUDIT = json.loads((BASE / "flow4dgs/tum_association_audit.json").read_text())
QUEUE = BASE / "flow4dgs/recovery-raft-20261109/tum-queue"
ORDER = ["walking_xyz", "walking_static", "walking_rpy", "sitting_static", "sitting_xyz", "sitting_rpy"]
SEALS = {}

def code_root(method):
    return BASE / method / ("recovery-raft-20261109/code" if method == "flow4dgs" else "code")

def source_seal(code):
    files = sorted(p for p in code.rglob("*") if p.is_file() and ".git" not in p.parts
                   and "__pycache__" not in p.parts and p.suffix in
                   (".py", ".yaml", ".yml", ".pth", ".pt"))
    result = {}
    for path in files:
        h = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        result[str(path.relative_to(code))] = h.hexdigest()
    return result

def evaluator_seal():
    root = BASE / "evaluator"
    return {name: hashlib.sha256((root / name).read_bytes()).hexdigest()
            for name in ("evaluate.py", "metrics.py", "common_grid.py")}

def check_source(method):
    if source_seal(code_root(method)) != SEALS[method]:
        raise RuntimeError("baseline source or weights changed during queue: " + method)
    if evaluator_seal() != SEALS["evaluator"]:
        raise RuntimeError("shared evaluator changed during queue")

def merge(a, b):
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(a.get(k), dict):
            merge(a[k], v)
        else:
            a[k] = v
    return a

def read_yaml(p):
    with p.open() as f:
        return yaml.safe_load(f)

def gpu_guard():
    print(subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid,memory.used", "--format=csv,noheader"], text=True), flush=True)
    rows = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], text=True).splitlines()
    gpu = next(row.split(",")[1].strip() for row in rows if row.split(",")[0].strip() == "3")
    processes = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid,gpu_uuid,used_memory", "--format=csv,noheader"], text=True)
    print("GPU compute processes:\n" + processes, flush=True)
    if any(gpu in line for line in processes.splitlines()):
        raise RuntimeError("physical GPU3 already has a compute process; queue stopped")

def emit(path, phase, start_wall, start_mono, rc):
    now = time.time_ns(); mono = time.monotonic_ns()
    with path.open("a") as f:
        f.write(json.dumps({"stage":phase, "start_unix_ns":start_wall,"end_unix_ns":now,
                            "start_monotonic_ns":start_mono, "end_monotonic_ns":mono,
                            "duration_ns":mono-start_mono, "exit_code":rc})+"\n")

def launch(method, sequence):
    gpu_guard()
    name = "freiburg3_" + sequence
    expected = AUDIT[name]
    if not expected["all_equals_flowdroid"] or expected["existing_rgb_depth_pairs"] != expected["flowdroid_60hz"]:
        raise RuntimeError("input audit failed for " + name)
    if name == "freiburg3_walking_xyz" and not expected.get("sealed_match"):
        raise RuntimeError("walking_xyz sealed association mismatch")
    home = BASE / method
    code = code_root(method)
    check_source(method)
    source = DATA / ("rgbd_dataset_" + name)
    job = home / "runs" / (name + "-" + time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:8])
    job.mkdir(parents=True, exist_ok=False)
    ds = job / "input" / "tum" / ("rgbd_dataset_" + name)
    ds.mkdir(parents=True)
    for n in ("rgb", "depth", "rgb.txt", "depth.txt", "groundtruth.txt"):
        (ds / n).symlink_to(source / n)
    scene = code / "configs/rgbd/tum" / ("fr3_" + sequence + ".yaml")
    base = code / "configs/rgbd/tum" / ("config.yaml" if method == "flow4dgs" else "base_config.yaml")
    cfg = read_yaml(base)
    extra = read_yaml(scene); extra.pop("inherit_from", None)
    merge(cfg, extra)
    cfg["Dataset"]["dataset_path"] = str(ds)
    cfg["Results"]["save_dir"] = str(job / "output")
    cfg_path = job / "config.yaml"
    with cfg_path.open("x") as f: yaml.safe_dump(cfg, f, sort_keys=False)
    python = home / "env/bin/python"
    command = [str(python), "-u", "slam.py", "--config", str(cfg_path), "--eval", "--dynamic", "--interval", "50"]
    if method == "flow4dgs": command += ["--save_results", "1"]
    env = os.environ.copy(); env.update(CUDA_VISIBLE_DEVICES="3", WANDB_MODE="disabled", YOLO_CONFIG_DIR=str(job / "ultralytics"), REVAL_NO_VIS="1")
    with (job / "invocation.json").open("x") as f:
        json.dump({"method":method,"sequence":name,"command":command,"dataset":str(source),
                   "expected_frame_count":len(expected["rgb_depth_pose_times"]),
                   "input_selection":"all associated frames; matches Flow-Droid 60Hz for this sequence; native 32Hz thinning removed",
                   "grid":"640x480 native RGB/depth; no distortion for TUM; not Flow-Droid 512x384 crop",
                   "visualizations":"disabled", "cuda_visible_devices":"3",
                   "source_seal":str(QUEUE / ("source-" + method + ".json")),
                   "raft_shared_per_process":method == "flow4dgs",
                   "previous_failed_attempt":str(BASE / "flow4dgs/runs/freiburg3_walking_xyz-20261109-210708-7f1164ab") if method == "flow4dgs" and sequence == "walking_xyz" else None},f,indent=2)
    print("START", method, name, "job", job, flush=True)
    wall, mono = time.time_ns(), time.monotonic_ns()
    with (job / "train.log").open("x") as log:
        proc = subprocess.Popen(command, cwd=code, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        (job / "train.pid").write_text(str(proc.pid) + "\n")
        print("TRAIN_PID",proc.pid, flush=True)
        rc = proc.wait()
    emit(job / "subprocess_times.jsonl", "train_process_end_to_end_including_imports", wall, mono, rc)
    if rc != 0: raise RuntimeError("training exited " + str(rc) + "; preserved " + str(job))
    check_source(method)
    exports = list((job / "output").rglob("reval/manifest.json"))
    if len(exports) != 1: raise RuntimeError("expected exactly one complete export; preserved " + str(job))
    manifest_path = exports[0]; export = manifest_path.parent; run_dir = export.parent
    manifest = json.loads(manifest_path.read_text())
    frames = manifest["frames"]
    observed = [[str(f["rgb_timestamp"]),str(f["depth_timestamp"]),str(f["pose_timestamp"])] for f in frames]
    if observed != expected["rgb_depth_pose_times"] or len(frames) != manifest["frame_count"]:
        raise RuntimeError("export timestamps differ from accepted frame set; preserved " + str(job))
    stages = {json.loads(row)["stage"] for row in (run_dir / "phase_times.jsonl").read_text().splitlines()}
    required = {"preparation_excluding_imports","tracking_frontend_window","incremental_mapping_window", "final_refinement", "save_export_frame", "save_export_manifest", "pipeline_excluding_imports"}
    if not required.issubset(stages): raise RuntimeError("missing timing stages: " + str(required-stages))
    evaluate = [str(python), str(code / "utils/run_reval_evaluator.py"), "--export", str(export), "--output", str(job / "unified-metrics.json")]
    wall, mono = time.time_ns(), time.monotonic_ns()
    with (job / "evaluator.log").open("x") as log:
        rc = subprocess.run(evaluate, cwd=code, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
    emit(job / "subprocess_times.jsonl", "unified_evaluator_process_end_to_end_including_imports", wall, mono, rc)
    if rc != 0: raise RuntimeError("unified evaluator exited " + str(rc) + "; preserved " + str(job))
    result = json.loads((job / "unified-metrics.json").read_text())
    if result["frame_count"] != len(observed): raise RuntimeError("evaluator frame count mismatch")
    grid_cmd = [str(python), str(BASE / "evaluator/common_grid.py"), "--export", str(export), "--output", str(job / "common-grid-512.json")]
    wall, mono = time.time_ns(), time.monotonic_ns()
    with (job / "common-grid.log").open("x") as log:
        rc = subprocess.run(grid_cmd, cwd=code, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
    emit(job / "subprocess_times.jsonl", "common_grid_process_end_to_end_including_imports", wall, mono, rc)
    if rc != 0: raise RuntimeError("common-grid evaluator exited " + str(rc) + "; preserved " + str(job))
    grid = json.loads((job / "common-grid-512.json").read_text())
    if grid["frame_count"] != len(observed): raise RuntimeError("common-grid frame count mismatch")
    (job / "complete.json").write_text(json.dumps({"export":str(export), "phase_log":str(run_dir / "phase_times.jsonl"),
            "frame_count":len(observed), "metrics":result["metrics"], "grid":"native 640x480",
            "common_grid_metrics":grid["mean"], "common_grid_note":"native rendering post-resized, not a new lower-resolution render"}, indent=2)+"\n")
    print("COMPLETE", job, result["metrics"], flush=True)

if __name__ == "__main__":
    QUEUE.mkdir(parents=True, exist_ok=True)
    SEALS["evaluator"] = evaluator_seal()
    with (QUEUE / "source-evaluator.json").open("x") as f:
        json.dump(SEALS["evaluator"], f, indent=2)
    for method in ("flow4dgs", "4dgs"):
        SEALS[method] = source_seal(code_root(method))
        with (QUEUE / ("source-" + method + ".json")).open("x") as f:
            json.dump(SEALS[method], f, indent=2)
    # Remaining jobs are reachable only after every preceding job validates.
    for method in ("flow4dgs", "4dgs"):
        for sequence in ORDER:
            launch(method, sequence)
    print("QUEUE_COMPLETE", flush=True)
