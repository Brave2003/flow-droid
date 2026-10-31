import json
import os
import subprocess
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "Outputs/suite_full_queue_manifest.json"
ENV_NAME = "flow-droid"
GAP = 60.0


def command_for(gpu, config, output, log):
    physical = {"gpu1": "1", "gpu3": "3"}[gpu]
    return ["conda", "run", "--no-capture-output", "-n", ENV_NAME, "python", "run.py",
            "--config", str(config), "--seed", "43", "--max-frames", "-1", "--output", str(output)], physical


def alive(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().split()[2] != "Z"
    except FileNotFoundError:
        return False


def postprocess(gpu, scene, output, log):
    source = output / scene
    checkpoint = source / "flow4d/before_refine.pt"
    refine = source / "refine_4500_iso0"
    evaluate = refine / "evaluation"
    record = {"gpu": gpu, "scene": scene, "checkpoint": str(checkpoint),
              "refine_output": str(refine), "evaluation_output": str(evaluate)}
    if (refine / "refine_manifest.json").is_file() and (evaluate / "metrics.json").is_file():
        record["status"] = "complete_existing"
        return record
    if not checkpoint.is_file():
        record["status"] = "missing_checkpoint"
        return record
    refine_cmd = ["conda", "run", "--no-capture-output", "-n", ENV_NAME, "python",
                  "scripts/refine_flow4d.py", "--checkpoint", str(checkpoint),
                  "--source-run", str(source), "--output", str(refine), "--device", "cuda:0",
                  "--iterations", "4500", "--isotropic-weight", "0", "--view-limit", "0"]
    if scene == "bonn_person_tracking2":
        while True:
            if not alive(2180413):
                break
            time.sleep(10)
        record["refine_returncode"] = 0 if (refine / "refine_manifest.json").is_file() else None
    else:
        with log.open("a") as handle:
            handle.write("\nPOST_REFINE " + " ".join(refine_cmd) + "\n")
            result = subprocess.run(refine_cmd, cwd=ROOT, env={**os.environ, "CUDA_VISIBLE_DEVICES": {"gpu1": "1", "gpu3": "3"}[gpu]}, stdout=handle, stderr=subprocess.STDOUT)
        record["refine_returncode"] = result.returncode
    refined_checkpoint = refine / "flow4d/flow4d_map.pt"
    if record["refine_returncode"] != 0 or not refined_checkpoint.is_file():
        record["status"] = "refine_failed"
        return record
    evaluate_cmd = ["conda", "run", "--no-capture-output", "-n", ENV_NAME, "python",
                    "scripts/evaluate_full_sequence.py", "--checkpoint", str(refined_checkpoint),
                    "--source-run", str(source), "--output", str(evaluate), "--device", "cuda:0",
                    "--pose-source", "source"]
    with log.open("a") as handle:
        handle.write("\nEVALUATE " + " ".join(evaluate_cmd) + "\n")
        result = subprocess.run(evaluate_cmd, cwd=ROOT, env={**os.environ, "CUDA_VISIBLE_DEVICES": {"gpu1": "1", "gpu3": "3"}[gpu]}, stdout=handle, stderr=subprocess.STDOUT)
    record["evaluate_returncode"] = result.returncode
    record["status"] = "complete" if result.returncode == 0 else "evaluate_failed"
    return record


def main():
    manifest = json.loads(MANIFEST.read_text())
    by_slot = {"gpu1-A": ["bonn_balloon2", "bonn_placing_nonobstructing_box", "bonn_synchronous"],
               "gpu1-B": ["bonn_placing_nonobstructing_box2", "bonn_placing_nonobstructing_box3", "bonn_synchronous2"],
               "gpu3-A": ["freiburg3_walking_rpy", "freiburg3_walking_static", "freiburg3_walking_xyz"],
               "gpu3-B": ["freiburg3_sitting_static", "freiburg3_sitting_xyz"]}
    records = {item["scene"]: item for item in manifest["sequences"]}
    pids = {"gpu1-A": 2155401, "gpu1-B": 2158059, "gpu3-A": 2155403, "gpu3-B": 2158060}
    last_start = {key: time.time() for key in pids}
    status = ROOT / "Outputs/suite_full_queue_status.jsonl"
    status.parent.mkdir(parents=True, exist_ok=True)
    slots = dict(pids)
    main.current_output = {}
    while slots:
        for slot, pid in list(slots.items()):
            if not alive(pid):
                gpu = slot.split("-")[0]
                scene = records[slot.replace("-", "")]["scene"] if False else None
                queue = by_slot[slot]
                current = getattr(main, "current", {}).get(slot)
                if current:
                    item = records[current]
                    current_output = main.current_output.get(slot, ROOT / item["output"])
                    result = postprocess(gpu, current, current_output, current_output / f"{current}_queue.log")
                    with status.open("a") as handle:
                        handle.write(json.dumps({"event": "postprocess", **result}) + "\n")
                if queue and time.time() - last_start[slot] >= GAP:
                    scene = queue.pop(0)
                    if scene == "freiburg3_walking_rpy":
                        if alive(2158060):
                            queue.insert(0, scene)
                            time.sleep(10)
                            continue
                    item = records[scene]
                    config = ROOT / item["config"]
                    output = ROOT / "Outputs/suite_full_gpu3_retry" if scene == "freiburg3_walking_rpy" and not (ROOT / item["output"] / scene).exists() else ROOT / item["output"]
                    log = output / f"{scene}_queue.log"
                    command, physical = command_for(gpu, config, output, log)
                    with log.open("a") as handle:
                        handle.write("START " + " ".join(command) + "\n")
                        process = subprocess.Popen(command, cwd=ROOT, env={**os.environ, "CUDA_VISIBLE_DEVICES": physical}, stdout=handle, stderr=subprocess.STDOUT)
                    slots[slot] = process.pid
                    getattr(main, "current", {})[slot] = scene
                    main.current_output[slot] = output
                    last_start[slot] = time.time()
                    with status.open("a") as handle:
                        handle.write(json.dumps({"event": "start", "slot": slot, "scene": scene, "pid": process.pid, "time": time.time()}) + "\n")
                elif not queue:
                    del slots[slot]
        time.sleep(10)


if __name__ == "__main__":
    main.current = {"gpu1-A": "bonn_person_tracking", "gpu1-B": "bonn_person_tracking2", "gpu3-A": "freiburg3_walking_rpy", "gpu3-B": "freiburg3_sitting_rpy"}
    main()
