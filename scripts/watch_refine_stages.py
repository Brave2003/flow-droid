import json
import os
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STAGES = [
    ("gpu1", "bonn_person_tracking", 2184822),
    ("gpu1", "bonn_person_tracking2", 2180427),
]


def alive(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().split()[2] != "Z"
    except FileNotFoundError:
        return False


def main():
    status = ROOT / "Outputs/suite_full_queue_status.jsonl"
    pending = list(STAGES)
    while pending:
        for item in pending[:]:
            gpu, scene, pid = item
            source = ROOT / ("Outputs/suite_full_gpu1" if gpu == "gpu1" else "Outputs/suite_full_gpu3") / scene
            refine = source / "refine_4500_iso0"
            checkpoint = refine / "flow4d/flow4d_map.pt"
            metrics = refine / "evaluation/metrics.json"
            if alive(pid):
                continue
            if checkpoint.is_file() and not metrics.is_file():
                evaluation = refine / "evaluation"
                log = refine / "evaluation.log"
                cmd = ["conda", "run", "--no-capture-output", "-n", "flow-droid", "python",
                       "scripts/evaluate_full_sequence.py", "--checkpoint", str(checkpoint),
                       "--source-run", str(source), "--output", str(evaluation),
                       "--device", "cuda:0", "--pose-source", "source"]
                with log.open("a") as handle:
                    handle.write("EVALUATE " + " ".join(cmd) + "\n")
                    result = subprocess.run(cmd, cwd=ROOT,
                                            env={**os.environ, "CUDA_VISIBLE_DEVICES": "1"},
                                            stdout=handle, stderr=subprocess.STDOUT)
                record = {"event": "evaluate", "gpu": gpu, "scene": scene,
                          "returncode": result.returncode, "output": str(evaluation)}
            else:
                record = {"event": "stage_check", "gpu": gpu, "scene": scene,
                          "status": "complete_existing" if metrics.is_file() else "refine_missing"}
            with status.open("a") as handle:
                handle.write(json.dumps(record) + "\n")
            pending.remove(item)
        time.sleep(15)


if __name__ == "__main__":
    raise SystemExit('Historical watcher retired: run.py now performs automatic final_refine. See README_EXECUTION.md.')
