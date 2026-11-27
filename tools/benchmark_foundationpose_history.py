#!/usr/bin/env python3
"""Warm-state WAPR-batch vs serial FoundationPose timing on one history frame.

Run in a FoundationPose CUDA image that also has WAPR mounted on PYTHONPATH.
Both estimators use the same archived RGB-D, masks, camera matrix, and mesh.
"""

import argparse
import json
import logging
import os
import statistics
import sys
import time
from pathlib import Path


def rotation_difference_deg(a, b):
    import numpy as np

    delta = np.asarray(a, dtype=np.float64)[:3, :3].T @ np.asarray(b, dtype=np.float64)[:3, :3]
    cosine = max(-1.0, min(1.0, (float(np.trace(delta)) - 1.0) / 2.0))
    import math
    return math.degrees(math.acos(cosine))


def timed(fn, torch, device):
    torch.cuda.synchronize(device)
    started = time.perf_counter()
    result = fn()
    torch.cuda.synchronize(device)
    return result, (time.perf_counter() - started) * 1000.0


def load_history_group(root, observation_id, object_id):
    import cv2
    import numpy as np

    root = Path(root).expanduser().resolve()
    rows = []
    for manifest_path in root.glob("records/**/manifest.json"):
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (manifest.get("observation_id") == observation_id and
                manifest.get("object_id") == object_id and
                manifest.get("status") == "complete"):
            rows.append((manifest, root / manifest["record_relpath"]))
    if not rows:
        raise ValueError("no complete records for requested observation/object")
    rows.sort(key=lambda row: str(row[0].get("instance_id", "")))
    first_dir = rows[0][1]
    bgr = cv2.imread(str(first_dir / "RGB.png"), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(first_dir / "RGB.png")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    depth = np.load(first_dir / "depth_m.npy", allow_pickle=False).astype(np.float32)
    # FoundationPose's crop projection multiplies K by trimesh's float64 vertices.
    K = np.loadtxt(first_dir / "cam_K.txt", dtype=np.float64).reshape(3, 3)
    instances = []
    for manifest, record_dir in rows:
        bgr_other = cv2.imread(str(record_dir / "RGB.png"), cv2.IMREAD_COLOR)
        if bgr_other is None:
            raise FileNotFoundError(record_dir / "RGB.png")
        depth_other = np.load(record_dir / "depth_m.npy", allow_pickle=False).astype(np.float32)
        K_other = np.loadtxt(record_dir / "cam_K.txt", dtype=np.float64).reshape(3, 3)
        if (not np.array_equal(rgb, cv2.cvtColor(bgr_other, cv2.COLOR_BGR2RGB)) or
                not np.array_equal(depth, depth_other) or not np.array_equal(K, K_other)):
            raise ValueError("history records do not share identical RGB-D and K")
        mask = cv2.imread(str(record_dir / "mask.png"), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(record_dir / "mask.png")
        result = json.loads((record_dir / "result.json").read_text(encoding="utf-8"))
        instances.append({"instance_id": manifest.get("instance_id"), "mask": mask,
                          "foundationpose_pose_4x4": result["T_camera_object"],
                          "foundationpose_score": result.get("score"),
                          "foundationpose_screening": result.get("screening", {}).get("status")})
    return rgb, depth, K, instances


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history-root", default="/data/pose_history")
    parser.add_argument("--observation-id", required=True)
    parser.add_argument("--object-id", required=True)
    parser.add_argument("--foundationpose-root", default="/opt/pose6d/reference")
    parser.add_argument("--mesh", type=Path, required=True,
                        help="same metric mesh for both estimators")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--backend", choices=("torch", "trt"), default="torch")
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--foundationpose-iterations", type=int, default=5)
    parser.add_argument("--json-output", type=Path, default=None)
    args = parser.parse_args()
    if args.warmups < 1 or args.repeats < 2:
        parser.error("use at least one warmup and two timed repeats")
    os.environ["WAPR_BACKEND"] = args.backend
    logging.disable(logging.CRITICAL)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    sys.path.insert(0, str(Path(args.foundationpose_root).expanduser().resolve()))

    import numpy as np
    import nvdiffrast.torch as dr
    import torch
    import trimesh
    from estimater import FoundationPose, PoseRefinePredictor, ScorePredictor
    from wapr import WAPREstimator
    from wapr.estimator import center_from_mesh

    device = torch.device(args.device)
    torch.cuda.set_device(device)
    rgb, depth_m, K, masks = load_history_group(
        args.history_root, args.observation_id, args.object_id)
    mesh_path = args.mesh.expanduser().resolve()
    mesh = trimesh.load(str(mesh_path), force="mesh", process=False)
    diameter_m = float(np.linalg.norm(mesh.extents))
    if diameter_m <= 0:
        raise ValueError("mesh has a non-positive diameter")

    # Construct models and GL resources outside the timed section.
    wapr = WAPREstimator(device=str(device))
    wapr_mesh = wapr.prepare_meshes([mesh])[0]
    wapr_instances = [{"mesh": wapr_mesh, "diameter_m": diameter_m,
                       "mask": item["mask"]} for item in masks]

    foundation = FoundationPose(
        model_pts=mesh.vertices, model_normals=mesh.vertex_normals, mesh=mesh,
        scorer=ScorePredictor(), refiner=PoseRefinePredictor(),
        glctx=dr.RasterizeCudaContext(device), debug=0,
        debug_dir="/tmp/foundationpose-wapr-comparison")
    # Shared RGB-D filtering and XYZ conversion happen once for the whole frame.
    torch.cuda.synchronize(device)
    prep_started = time.perf_counter()
    frame = foundation.prepare_frame(K, rgb, depth_m)
    torch.cuda.synchronize(device)
    foundation_frame_prep_ms = (time.perf_counter() - prep_started) * 1000.0

    def run_wapr():
        return wapr.estimate_many_categories_many_instances(
            rgb, depth_m, K, wapr_instances)

    def run_foundationpose():
        return [foundation.register_prepared(
            frame, item["mask"], instance_id=item["instance_id"],
            iteration=args.foundationpose_iterations, clear_cache=False)
            for item in masks]

    for _ in range(args.warmups):
        timed(run_wapr, torch, device)
        timed(run_foundationpose, torch, device)

    timings = {"wapr_batch_ms": [], "foundationpose_serial_ms": []}
    latest = {}
    for repeat in range(args.repeats):
        order = ("wapr", "foundationpose") if repeat % 2 == 0 else ("foundationpose", "wapr")
        for name in order:
            if name == "wapr":
                latest[name], elapsed = timed(run_wapr, torch, device)
                timings["wapr_batch_ms"].append(elapsed)
            else:
                latest[name], elapsed = timed(run_foundationpose, torch, device)
                timings["foundationpose_serial_ms"].append(elapsed)

    fp_results = latest["foundationpose"]
    wapr_results = latest["wapr"]
    comparisons = []
    for item, fp, wr in zip(masks, fp_results, wapr_results):
        fp_pose = np.asarray(fp.pose, dtype=np.float64)
        wapr_pose = np.asarray(wr["pose_4x4"], dtype=np.float64)
        comparisons.append({
            "instance_id": item["instance_id"],
            "foundationpose_score": fp.score,
            "wapr_score_6d": wr["score_6d"],
            "translation_difference_mm": float(np.linalg.norm(fp_pose[:3, 3] - wapr_pose[:3, 3]) * 1000.0),
            "rotation_difference_deg": rotation_difference_deg(fp_pose, wapr_pose),
        })

    wapr_ms = statistics.median(timings["wapr_batch_ms"])
    fp_ms = statistics.median(timings["foundationpose_serial_ms"])
    median_fp_samples = statistics.median(timings["foundationpose_serial_ms"])
    median_wapr_samples = statistics.median(timings["wapr_batch_ms"])
    per_instance_translation = [row["translation_difference_mm"] for row in comparisons]
    per_instance_rotation = [row["rotation_difference_deg"] for row in comparisons]
    payload = {
        "gpu": torch.cuda.get_device_name(device),
        "instances": len(masks), "mesh": str(mesh_path), "mesh_diameter_m": diameter_m,
        "foundationpose_iterations": args.foundationpose_iterations,
        "wapr_recipe": {"n_view": __import__("wapr.recipe", fromlist=["n_view"]).n_view,
                        "n_inplane": __import__("wapr.recipe", fromlist=["n_inplane"]).n_inplane,
                        "wapr_iters": __import__("wapr.recipe", fromlist=["wapr_iters"]).wapr_iters,
                        "sapr_iters": __import__("wapr.recipe", fromlist=["sapr_iters"]).sapr_iters,
                        "backend": args.backend},
        "warmups_per_method": args.warmups, "timed_repeats": args.repeats,
        "foundationpose_frame_prep_ms_once": foundation_frame_prep_ms,
        "foundationpose_per_frame_ms_including_prep": median_fp_samples + foundation_frame_prep_ms,
        "foundationpose_per_frame_ms_after_prep": median_fp_samples,
        "foundationpose_per_instance_ms": median_fp_samples / len(masks),
        "foundationpose_samples_ms": timings["foundationpose_serial_ms"],
        "wapr_per_frame_batch_ms": median_wapr_samples,
        "wapr_per_instance_amortized_ms": median_wapr_samples / len(masks),
        "wapr_samples_ms": timings["wapr_batch_ms"],
        "speedup_vs_foundationpose_including_prep": (median_fp_samples + foundation_frame_prep_ms) / median_wapr_samples,
        "speedup_vs_foundationpose_after_prep": median_fp_samples / median_wapr_samples,
        "pose_difference_summary": {
            "mean_translation_mm": float(np.mean(per_instance_translation)),
            "median_translation_mm": float(np.median(per_instance_translation)),
            "max_translation_mm": float(np.max(per_instance_translation)),
            "mean_rotation_deg": float(np.mean(per_instance_rotation)),
            "median_rotation_deg": float(np.median(per_instance_rotation)),
            "max_rotation_deg": float(np.max(per_instance_rotation)),
        },
        "pose_differences": comparisons,
    }
    rendered = json.dumps(payload, indent=2)
    if args.json_output is not None:
        output_path = args.json_output.expanduser().resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
