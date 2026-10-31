import copy
import json
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "Outputs/ablation_stride2_budget/bonn_balloon/cfg.yaml"
RESOLVED = ROOT / "configs/flow_droid/suite_full/resolved"
OUT_ROOTS = {"gpu1": "Outputs/suite_full_gpu1", "gpu3": "Outputs/suite_full_gpu3"}

SEQUENCES = [
    ("gpu1", "A", "bonn_person_tracking", "bonn_dynamic"),
    ("gpu1", "A", "bonn_balloon2", "bonn_dynamic"),
    ("gpu1", "A", "bonn_placing_nonobstructing_box", "bonn_dynamic"),
    ("gpu1", "A", "bonn_synchronous", "bonn_dynamic"),
    ("gpu1", "B", "bonn_person_tracking2", "bonn_dynamic"),
    ("gpu1", "B", "bonn_placing_nonobstructing_box2", "bonn_dynamic"),
    ("gpu1", "B", "bonn_placing_nonobstructing_box3", "bonn_dynamic"),
    ("gpu1", "B", "bonn_synchronous2", "bonn_dynamic"),
    ("gpu3", "A", "freiburg3_walking_rpy", "tumrgbd"),
    ("gpu3", "A", "freiburg3_walking_static", "tumrgbd"),
    ("gpu3", "A", "freiburg3_walking_xyz", "tumrgbd"),
    ("gpu3", "B", "freiburg3_sitting_rpy", "tumrgbd"),
    ("gpu3", "B", "freiburg3_sitting_static", "tumrgbd"),
    ("gpu3", "B", "freiburg3_sitting_xyz", "tumrgbd"),
]


def input_path(scene):
    prefix = "rgbd_dataset_" if scene.startswith("freiburg") else "rgbd_"
    return f"/mnt/data/dataset_archive/zhaoyong/BONN/{prefix}{scene}"


def make_config(source, scene, dataset, output):
    config = copy.deepcopy(source)
    config.pop("inherit_from", None)
    config["scene"] = scene
    config["dataset"] = dataset
    config["max_frames"] = -1
    config["device"] = "cuda:0"
    config["data"]["input_folder"] = input_path(scene)
    config["data"]["output"] = output
    if dataset == "tumrgbd":
        config["cam"] = {
            "distortion": [0.0, 0.0, 0.0, 0.0, 0.0],
            "H": 480, "W": 640, "fx": 535.4, "fy": 539.2,
            "cx": 320.1, "cy": 247.6, "H_edge": 8, "W_edge": 8,
            "H_out": 384, "W_out": 512, "png_depth_scale": 5000.0,
        }
    return config


def main():
    source = yaml.safe_load(SOURCE.read_text())
    RESOLVED.mkdir(parents=True, exist_ok=True)
    records = []
    for gpu, slot, scene, dataset in SEQUENCES:
        output = OUT_ROOTS[gpu]
        path = RESOLVED / f"{scene}.yaml"
        path.write_text(yaml.safe_dump(make_config(source, scene, dataset, output), sort_keys=False))
        records.append({"gpu": gpu, "slot": slot, "scene": scene, "dataset": dataset,
                        "config": str(path.relative_to(ROOT)), "output": output,
                        "input": input_path(scene), "seed": 43, "max_frames": -1,
                        "online_isotropic_weight": 1.0, "online_refine_iterations": 0,
                        "fixed_refine_iterations": 4500, "fixed_refine_isotropic_weight": 0.0})
    manifest = ROOT / "Outputs/suite_full_queue_manifest.json"
    manifest.write_text(json.dumps({"source_cfg": str(SOURCE.relative_to(ROOT)),
                                    "cuda_physical_gpus": {"gpu1": 1, "gpu3": 3},
                                    "max_tasks_per_gpu": 2, "same_gpu_start_gap_seconds": 60,
                                    "sequences": records}, indent=2) + "\n")
    print(manifest)
    for record in records:
        print(record["gpu"], record["slot"], record["scene"], record["config"])


if __name__ == "__main__":
    raise SystemExit('Historical generator retired: use the versioned suite_full configs. See README_EXECUTION.md.')
