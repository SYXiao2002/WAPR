# SPDX-License-Identifier: LGPL-2.1-only
"""Run independent WAPR pose estimation on an RGB-D sequence with masks.

Each frame is estimated independently from its RGB, depth, mask, and camera
intrinsics. The OBJ coordinate frame is projected into each pose visualization.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path


EXAMPLES_DIR = Path(__file__).resolve().parent
RELEASE_DIR = EXAMPLES_DIR.parent
sys.path.insert(0, str(RELEASE_DIR))

DEFAULT_SEQUENCE = (
    RELEASE_DIR.parent
    / "FoundationPose"
    / "demo_data"
    / "2026-11-04-09-11-10_eu-plug"
)
DEFAULT_MESH = (
    RELEASE_DIR.parent
    / "FoundationPose"
    / "demo_data"
    / "eu-plug-mesh"
    / "mesh"
    / "TexturedMeshSimplified.obj"
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequence", type=Path, default=DEFAULT_SEQUENCE,
                        help="Folder containing rgb/, depth/, masks/, and cam_K.txt")
    parser.add_argument("--mesh", type=Path, default=DEFAULT_MESH,
                        help="Mesh path; vertex coordinates are assumed to be meters")
    parser.add_argument("--output", type=Path, default=None,
                        help="Output folder (default: WAPR cache outputs/18_eu_plug_demo)")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--backend", choices=("torch", "trt"), default="torch")
    parser.add_argument("--stride", type=int, default=1,
                        help="Estimate every Nth frame")
    parser.add_argument("--depth-scale", type=float, default=0.001,
                        help="Multiply stored depth values by this to get meters")
    parser.add_argument("--axis-length-mm", type=float, default=30.0)
    parser.add_argument("--video-fps", type=float, default=10.0)
    parser.add_argument("--warmup-calls", type=int, default=3)
    args = parser.parse_args()
    if args.stride < 1:
        parser.error("--stride must be at least 1")
    if args.depth_scale <= 0:
        parser.error("--depth-scale must be positive")
    if args.axis_length_mm <= 0 or args.video_fps <= 0:
        parser.error("--axis-length-mm and --video-fps must be positive")
    if args.warmup_calls < 1:
        parser.error("--warmup-calls must be at least 1")
    args.sequence = args.sequence.expanduser().resolve()
    args.mesh = args.mesh.expanduser().resolve()
    if args.output is not None:
        args.output = args.output.expanduser().resolve()
    return args


def frame_stems(sequence):
    rgb_dir = sequence / "rgb"
    depth_dir = sequence / "depth"
    mask_dir = sequence / "masks"
    if not rgb_dir.is_dir() or not depth_dir.is_dir() or not mask_dir.is_dir():
        raise FileNotFoundError("Expected rgb/, depth/, and masks/ under %s" % sequence)
    stems = sorted(
        path.stem for path in rgb_dir.iterdir()
        if path.suffix.lower() in (".png", ".jpg", ".jpeg")
    )
    stems = [stem for stem in stems
             if (depth_dir / (stem + ".png")).is_file()
             and (mask_dir / (stem + ".png")).is_file()]
    if not stems:
        raise FileNotFoundError("No matching RGB, depth, and mask frames in %s" % sequence)
    return stems


def read_frame(sequence, stem, depth_scale, cv2, np):
    bgr = cv2.imread(str(sequence / "rgb" / (stem + ".png")), cv2.IMREAD_COLOR)
    if bgr is None:
        for suffix in (".jpg", ".jpeg"):
            candidate = sequence / "rgb" / (stem + suffix)
            if candidate.is_file():
                bgr = cv2.imread(str(candidate), cv2.IMREAD_COLOR)
                break
    depth_raw = cv2.imread(str(sequence / "depth" / (stem + ".png")), cv2.IMREAD_UNCHANGED)
    mask = cv2.imread(str(sequence / "masks" / (stem + ".png")), cv2.IMREAD_GRAYSCALE)
    if bgr is None or depth_raw is None or mask is None:
        raise FileNotFoundError("Could not read RGB-D-mask frame %s" % stem)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if depth_raw.ndim == 3:
        depth_raw = depth_raw[..., 0]
    depth_m = depth_raw.astype(np.float32) * float(depth_scale)
    if rgb.shape[:2] != depth_m.shape or rgb.shape[:2] != mask.shape:
        raise ValueError("RGB-D-mask size mismatch in frame %s" % stem)
    return rgb, depth_m, mask


def project(point_cam, K):
    pixel = K @ point_cam
    return int(round(pixel[0] / pixel[2])), int(round(pixel[1] / pixel[2]))


def draw_obj_axes(image, pose, model_center, K, axis_length_m, cv2):
    import numpy as np

    rotation = np.asarray(pose[:3, :3], dtype=np.float64)
    translation = np.asarray(pose[:3, 3], dtype=np.float64)
    origin_cam = rotation @ (-model_center) + translation
    if origin_cam[2] <= 0:
        raise ValueError("Original OBJ origin is behind the camera")
    origin_px = project(origin_cam, K)
    axes = (
        ("X", np.array([1.0, 0.0, 0.0]), (0, 0, 255)),
        ("Y", np.array([0.0, 1.0, 0.0]), (0, 255, 0)),
        ("Z", np.array([0.0, 0.0, 1.0]), (255, 0, 0)),
    )
    for label, direction, color in axes:
        endpoint_cam = origin_cam + rotation @ (axis_length_m * direction)
        if endpoint_cam[2] <= 0:
            continue
        endpoint_px = project(endpoint_cam, K)
        cv2.arrowedLine(image, origin_px, endpoint_px, color, 2, cv2.LINE_AA, tipLength=0.22)
        cv2.putText(image, label, (endpoint_px[0] + 3, endpoint_px[1] - 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    cv2.circle(image, origin_px, 3, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.putText(image, "OBJ origin", (origin_px[0] + 5, origin_px[1] + 13),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)


def main():
    args = parse_args()
    os.environ["WAPR_BACKEND"] = args.backend

    import cv2
    import numpy as np
    import torch
    import trimesh

    from wapr import WAPREstimator, recipe
    from wapr.estimator import center_from_mesh
    from wapr.resources import outputs_dir
    from wapr.view import visualize_6d_pose

    if not args.sequence.is_dir():
        raise FileNotFoundError(args.sequence)
    if not args.mesh.is_file():
        raise FileNotFoundError(args.mesh)
    if args.output is None:
        args.output = Path(outputs_dir(__file__))
    args.output.mkdir(parents=True, exist_ok=True)
    recipe.visualize_path = str(args.output)

    stems = frame_stems(args.sequence)[::args.stride]
    K_path = args.sequence / "cam_K.txt"
    K = np.loadtxt(str(K_path), dtype=np.float32).reshape(3, 3)
    raw_mesh = trimesh.load(str(args.mesh), force="mesh", process=False)
    if not isinstance(raw_mesh, trimesh.Trimesh):
        raise TypeError("Expected one mesh at %s" % args.mesh)
    raw_mesh.metadata["name"] = args.mesh.stem
    diameter_m = float(np.linalg.norm(raw_mesh.extents))
    if diameter_m <= 0:
        raise ValueError("Mesh has zero extent")

    estimator = WAPREstimator(device=args.device)
    pose_mesh = estimator.prepare_meshes([raw_mesh])[0]
    model_center = np.asarray(center_from_mesh(pose_mesh), dtype=np.float64)
    rgb0, depth0, mask0 = read_frame(args.sequence, stems[0], args.depth_scale, cv2, np)
    warmup_instances = [{"mesh": pose_mesh, "diameter_m": diameter_m, "mask": mask0}]
    warmup_seconds = estimator.warmup_pose(
        rgb0, depth0, K, warmup_instances, calls=args.warmup_calls,
    )

    rows = []
    frame_paths = []
    inference_seconds = []
    wall_started = time.perf_counter()
    axis_length_m = args.axis_length_mm / 1000.0
    for index, stem in enumerate(stems):
        rgb, depth_m, mask = (rgb0, depth0, mask0) if index == 0 else read_frame(
            args.sequence, stem, args.depth_scale, cv2, np,
        )
        torch.cuda.synchronize(estimator.device)
        infer_started = time.perf_counter()
        result = estimator.estimate_one_category_one_instance(
            rgb, depth_m, K, pose_mesh, diameter_m, mask=mask,
        )
        torch.cuda.synchronize(estimator.device)
        infer_seconds = time.perf_counter() - infer_started
        inference_seconds.append(infer_seconds)
        pose = np.asarray(result["pose_4x4"], dtype=np.float32)
        image_name = "frame_%04d.jpg" % index
        image_path = visualize_6d_pose(
            rgb,
            [{"name": args.mesh.stem, "pose_4x4": pose,
              "score_6d": float(result["score_6d"]), "mesh": raw_mesh}],
            K,
            filename=image_name,
        )
        if image_path is None:
            raise RuntimeError("Pose visualization is disabled")
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise OSError("Could not read pose visualization %s" % image_path)
        draw_obj_axes(image, pose, model_center, K, axis_length_m, cv2)
        if not cv2.imwrite(str(image_path), image):
            raise OSError("Could not write pose visualization %s" % image_path)
        frame_paths.append(Path(image_path))
        rows.append({
            "frame": stem,
            "score_6d": float(result["score_6d"]),
            "t_m": pose[:3, 3].tolist(),
            "pose_4x4": pose.tolist(),
            "mask_px": int(np.count_nonzero(mask)),
            "inference_seconds": infer_seconds,
        })
        print("FRAME", index + 1, "/", len(stems), stem,
              "score_6d", round(float(result["score_6d"]), 4),
              "inference_ms", round(infer_seconds * 1000.0, 1), flush=True)

    video_path = args.output / "eu_plug_demo.mp4"
    height, width = cv2.imread(str(frame_paths[0]), cv2.IMREAD_COLOR).shape[:2]
    writer = cv2.VideoWriter(
        str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), args.video_fps, (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError("Could not create video %s" % video_path)
    try:
        for frame_path in frame_paths:
            frame = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
            if frame is None:
                raise FileNotFoundError(frame_path)
            writer.write(frame)
    finally:
        writer.release()

    wall_seconds = time.perf_counter() - wall_started
    mean_infer = float(np.mean(inference_seconds))
    pose_data = {
        "sequence": str(args.sequence),
        "mesh": str(args.mesh),
        "method": "independent WAPR estimation per frame with supplied binary mask",
        "device": args.device,
        "backend": args.backend,
        "depth_scale_to_meters": args.depth_scale,
        "diameter_m": diameter_m,
        "obj_model_center_m": model_center.tolist(),
        "axis_length_mm": args.axis_length_mm,
        "warmup_calls": args.warmup_calls,
        "warmup_seconds": warmup_seconds,
        "mean_inference_seconds": mean_infer,
        "median_inference_seconds": float(np.median(inference_seconds)),
        "min_inference_seconds": float(np.min(inference_seconds)),
        "max_inference_seconds": float(np.max(inference_seconds)),
        "sequence_loop_seconds_including_visualization": wall_seconds,
        "frames": rows,
    }
    poses_path = args.output / "poses.json"
    with poses_path.open("w", encoding="utf-8") as stream:
        json.dump(pose_data, stream, indent=2)
    print("SUMMARY", json.dumps({
        "frames": len(rows),
        "mean_inference_ms": round(mean_infer * 1000.0, 2),
        "median_inference_ms": round(float(np.median(inference_seconds)) * 1000.0, 2),
        "fps_from_mean_inference": round(1.0 / mean_infer, 2),
        "sequence_loop_seconds_including_visualization": round(wall_seconds, 3),
        "video": str(video_path),
        "poses": str(poses_path),
        "output_dir": str(args.output),
    }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
