# SPDX-License-Identifier: LGPL-2.1-only
"""Run YOLO + MobileSAM detections through WAPR as per-frame instance batches.

YOLO and MobileSAM use the trained models and inference behavior from
chaung_wei_2_jiao_fu. WAPR estimates all detected instances in one RGB-D frame
as a batch; detections are independent between frames.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path


EXAMPLES_DIR = Path(__file__).resolve().parent
RELEASE_DIR = EXAMPLES_DIR.parent
PROJECT_ROOT = RELEASE_DIR.parent / "chaung_wei_2_jiao_fu"
FOUNDATION_DATA = RELEASE_DIR.parent / "FoundationPose" / "demo_data" / "eu-plug"
DEFAULT_SEQUENCE = FOUNDATION_DATA / "scene_eu-plug" / "multi_inbox01_eu-plug"
DEFAULT_MESH = FOUNDATION_DATA / "mesh_eu-plug" / "TexturedMeshSimplified.obj"
DEFAULT_DETECTOR_PYTHON = PROJECT_ROOT / ".venv" / "bin" / "python"
DEFAULT_YOLO_WEIGHTS = PROJECT_ROOT / "backend" / "models" / "yolov8n.pt"
DEFAULT_SAM_WEIGHTS = PROJECT_ROOT / "backend" / "models" / "mobile_sam.pt"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequence", type=Path, default=DEFAULT_SEQUENCE,
                        help="Folder containing rgb/, depth/, and cam_K.txt")
    parser.add_argument("--mesh", type=Path, default=DEFAULT_MESH,
                        help="Object mesh in meters")
    parser.add_argument("--output", type=Path,
                        default=RELEASE_DIR / "results" / "yolo_multi_inbox01_eu-plug")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--backend", choices=("torch", "trt"), default="torch")
    parser.add_argument("--detector-python", type=Path, default=DEFAULT_DETECTOR_PYTHON,
                        help="Python environment with the project's ultralytics and mobile-sam")
    parser.add_argument("--yolo-weights", type=Path, default=DEFAULT_YOLO_WEIGHTS)
    parser.add_argument("--sam-weights", type=Path, default=DEFAULT_SAM_WEIGHTS)
    parser.add_argument("--target-class", default="eu")
    parser.add_argument("--confidence", type=float, default=0.5,
                        help="YOLO confidence threshold; 0.5 matches the project's default")
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--limit-frames", type=int, default=0,
                        help="Optional frame limit for a smoke test")
    parser.add_argument("--axis-length-mm", type=float, default=12.0)
    parser.add_argument("--video-fps", type=float, default=10.0)
    parser.add_argument("--warmup-calls", type=int, default=3)
    parser.add_argument("--detector-worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.stride < 1 or args.limit_frames < 0:
        parser.error("--stride must be positive and --limit-frames nonnegative")
    if not 0.0 < args.confidence < 1.0:
        parser.error("--confidence must be between 0 and 1")
    if args.axis_length_mm <= 0 or args.video_fps <= 0 or args.warmup_calls < 1:
        parser.error("axis length, video FPS, and warmup calls must be positive")
    for name in ("sequence", "mesh", "output", "yolo_weights", "sam_weights"):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    args.detector_python = args.detector_python.expanduser().absolute()
    return args


def frame_stems(sequence):
    rgb_dir = sequence / "rgb"
    depth_dir = sequence / "depth"
    if not rgb_dir.is_dir() or not depth_dir.is_dir():
        raise FileNotFoundError("Expected rgb/ and depth/ under %s" % sequence)
    stems = sorted(
        path.stem for path in rgb_dir.iterdir()
        if path.suffix.lower() in (".png", ".jpg", ".jpeg")
    )
    stems = [stem for stem in stems if (depth_dir / (stem + ".png")).is_file()]
    if not stems:
        raise FileNotFoundError("No paired RGB-D frames in %s" % sequence)
    return stems


def detector_stage(args):
    import cv2
    import numpy as np
    import torch
    import yaml
    from mobile_sam import SamPredictor, sam_model_registry
    from ultralytics import YOLO

    if not args.detector_python.is_file():
        raise FileNotFoundError("Detector Python not found: %s" % args.detector_python)
    for path in (args.yolo_weights, args.sam_weights):
        if not path.is_file():
            raise FileNotFoundError("Model weight not found: %s" % path)
    config_path = PROJECT_ROOT / "backend" / "config" / "class_mapping.yaml"
    with config_path.open(encoding="utf-8") as stream:
        aliases = (yaml.safe_load(stream) or {}).get("class_name_aliases", {})
    target_names = set(str(value).lower() for value in aliases.get(
        args.target_class.lower(), [args.target_class],
    ))

    model_started = time.perf_counter()
    yolo = YOLO(str(args.yolo_weights))
    model_device = "cuda:0" if torch.cuda.is_available() else "cpu"
    sam = sam_model_registry["vit_t"](checkpoint=str(args.sam_weights)).to(device=model_device)
    sam.eval()
    predictor = SamPredictor(sam)
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    model_load_seconds = time.perf_counter() - model_started

    stems = frame_stems(args.sequence)[::args.stride]
    if args.limit_frames:
        stems = stems[:args.limit_frames]
    output = args.output / "detector"
    output.mkdir(parents=True, exist_ok=True)
    frame_stats = []
    for frame_index, stem in enumerate(stems):
        image_path = args.sequence / "rgb" / (stem + ".png")
        if not image_path.is_file():
            image_path = next(
                (args.sequence / "rgb" / (stem + suffix) for suffix in (".jpg", ".jpeg")
                 if (args.sequence / "rgb" / (stem + suffix)).is_file()),
                image_path,
            )
        bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(image_path)
        height, width = bgr.shape[:2]

        torch.cuda.synchronize() if torch.cuda.is_available() else None
        started = time.perf_counter()
        result = yolo(bgr, conf=args.confidence, verbose=False, device=model_device)[0]
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        yolo_seconds = time.perf_counter() - started

        class_names = yolo.names
        candidates = []
        if result.boxes is not None:
            boxes = result.boxes.xyxy.detach().cpu().numpy()
            scores = result.boxes.conf.detach().cpu().numpy()
            class_ids = result.boxes.cls.detach().cpu().numpy().astype(int)
            for box, confidence, class_id in zip(boxes, scores, class_ids):
                class_name = str(class_names[class_id]).lower()
                if not any(name in class_name or class_name in name for name in target_names):
                    continue
                x1, y1, x2, y2 = np.rint(box).astype(int).tolist()
                x1, x2 = max(0, min(width - 1, x1)), max(0, min(width, x2))
                y1, y2 = max(0, min(height - 1, y1)), max(0, min(height, y2))
                if x2 <= x1 or y2 <= y1:
                    continue
                candidates.append({
                    "bbox_xyxy": [x1, y1, x2, y2],
                    "confidence": float(confidence),
                    "class": str(class_names[class_id]),
                    "center_xy": [(x1 + x2) // 2, (y1 + y2) // 2],
                })
        candidates.sort(key=lambda row: (
            row["bbox_xyxy"][1], row["bbox_xyxy"][0], -row["confidence"],
        ))

        segmentation_started = time.perf_counter()
        if candidates:
            predictor.set_image(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        masks = []
        kept_candidates = []
        for detection in candidates:
            box = np.asarray(detection["bbox_xyxy"], dtype=np.float32)
            point = np.asarray([detection["center_xy"]], dtype=np.float32)
            with torch.no_grad():
                predicted, _scores, _logits = predictor.predict(
                    point_coords=point,
                    point_labels=np.asarray([1], dtype=np.int32),
                    box=box,
                    multimask_output=False,
                )
            mask = np.asarray(predicted[0], dtype=np.uint8)
            if mask.shape != (height, width) or not np.any(mask):
                continue
            detection["mask_pixels"] = int(np.count_nonzero(mask))
            masks.append(mask * 255)
            kept_candidates.append(detection)
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        segmentation_seconds = time.perf_counter() - segmentation_started

        metadata = json.dumps(kept_candidates, ensure_ascii=False)
        np.savez_compressed(
            output / (stem + ".npz"),
            masks=np.stack(masks, axis=0) if masks else np.zeros((0, height, width), dtype=np.uint8),
            detections=np.asarray(metadata),
        )
        frame_stats.append({
            "frame": stem,
            "yolo_seconds": yolo_seconds,
            "mobile_sam_seconds": segmentation_seconds,
            "detection_count": len(masks),
        })
        print("DETECTIONS", frame_index + 1, "/", len(stems), stem,
              "count", len(masks),
              "yolo_ms", round(yolo_seconds * 1000.0, 1),
              "mobile_sam_ms", round(segmentation_seconds * 1000.0, 1),
              flush=True)

    summary = {
        "model_load_seconds": model_load_seconds,
        "model_device": model_device,
        "detector_python": str(args.detector_python),
        "yolo_weights": str(args.yolo_weights),
        "mobile_sam_weights": str(args.sam_weights),
        "target_class": args.target_class,
        "target_names": sorted(target_names),
        "confidence_threshold": args.confidence,
        "frames": frame_stats,
    }
    with (output / "summary.json").open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, ensure_ascii=False)


def read_rgbd(sequence, stem, cv2, np):
    rgb_path = sequence / "rgb" / (stem + ".png")
    if not rgb_path.is_file():
        rgb_path = next(
            (sequence / "rgb" / (stem + suffix) for suffix in (".jpg", ".jpeg")
             if (sequence / "rgb" / (stem + suffix)).is_file()),
            rgb_path,
        )
    bgr = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
    depth_raw = cv2.imread(str(sequence / "depth" / (stem + ".png")), cv2.IMREAD_UNCHANGED)
    if bgr is None or depth_raw is None:
        raise FileNotFoundError("Could not read RGB-D frame %s" % stem)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if depth_raw.ndim == 3:
        depth_raw = depth_raw[..., 0]
    depth_m = depth_raw.astype(np.float32) / 1000.0
    if rgb.shape[:2] != depth_m.shape:
        raise ValueError("RGB-depth size mismatch in frame %s" % stem)
    return rgb, depth_m


def project(point_cam, K):
    pixel = K @ point_cam
    return int(round(pixel[0] / pixel[2])), int(round(pixel[1] / pixel[2]))


def draw_obj_axes(image, pose, K, axis_length_m, cv2, np):
    rotation = np.asarray(pose[:3, :3], dtype=np.float64)
    origin_cam = np.asarray(pose[:3, 3], dtype=np.float64)
    if origin_cam[2] <= 0:
        return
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
        cv2.putText(image, label, (endpoint_px[0] + 2, endpoint_px[1] - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    cv2.circle(image, origin_px, 3, (255, 255, 255), -1, cv2.LINE_AA)


def decorate_rgb(rgb, detections, masks, cv2, np):
    image = np.array(rgb, copy=True)
    colors = (
        (0, 220, 255), (255, 190, 0), (120, 255, 80), (255, 100, 180),
        (100, 230, 230), (220, 150, 255), (255, 255, 100), (120, 170, 255),
    )
    for index, (detection, mask) in enumerate(zip(detections, masks)):
        color = colors[index % len(colors)]
        visible = np.asarray(mask) > 0
        image[visible] = (
            image[visible].astype(np.float32) * 0.62
            + np.asarray(color, dtype=np.float32) * 0.38
        ).astype(np.uint8)
        x1, y1, x2, y2 = detection["bbox_xyxy"]
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 1, cv2.LINE_AA)
        cv2.putText(image, "Y%02d %.2f" % (index + 1, detection["confidence"]),
                    (x1, max(14, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    color, 1, cv2.LINE_AA)
    return image


def run_wapr(args):
    os.environ["WAPR_BACKEND"] = args.backend
    sys.path.insert(0, str(RELEASE_DIR))
    import cv2
    import numpy as np
    import torch
    import trimesh

    from wapr import WAPREstimator, recipe
    from wapr.estimator import center_from_mesh
    from wapr.view import visualize_6d_pose

    if not args.sequence.is_dir():
        raise FileNotFoundError(args.sequence)
    if not args.mesh.is_file():
        raise FileNotFoundError(args.mesh)
    if (args.output / "poses.json").exists():
        raise FileExistsError("Refusing to replace existing %s" % (args.output / "poses.json"))
    if not args.detector_python.is_file():
        raise FileNotFoundError("Detector Python not found: %s" % args.detector_python)
    for path in (args.yolo_weights, args.sam_weights):
        if not path.is_file():
            raise FileNotFoundError("Model weight not found: %s" % path)

    args.output.mkdir(parents=True, exist_ok=True)
    stems = frame_stems(args.sequence)[::args.stride]
    if args.limit_frames:
        stems = stems[:args.limit_frames]
    detector_output = args.output / "detector"
    command = [
        str(args.detector_python), str(Path(__file__).resolve()),
        "--detector-worker",
        "--sequence", str(args.sequence),
        "--mesh", str(args.mesh),
        "--output", str(args.output),
        "--detector-python", str(args.detector_python),
        "--yolo-weights", str(args.yolo_weights),
        "--sam-weights", str(args.sam_weights),
        "--target-class", args.target_class,
        "--confidence", str(args.confidence),
        "--stride", str(args.stride),
    ]
    if args.limit_frames:
        command.extend(["--limit-frames", str(args.limit_frames)])
    print("DETECTOR_COMMAND", " ".join(command), flush=True)
    subprocess.run(command, cwd=str(RELEASE_DIR), check=True)

    if not (detector_output / "summary.json").is_file():
        raise FileNotFoundError(detector_output / "summary.json")
    detector_summary = json.loads((detector_output / "summary.json").read_text(encoding="utf-8"))
    detector_by_stem = {row["frame"]: row for row in detector_summary["frames"]}

    raw_mesh = trimesh.load(str(args.mesh), force="mesh", process=False)
    if not isinstance(raw_mesh, trimesh.Trimesh):
        raise TypeError("Expected one mesh at %s" % args.mesh)
    raw_mesh.metadata["name"] = "eu-plug"
    diameter_m = float(np.linalg.norm(raw_mesh.extents))
    if diameter_m <= 0:
        raise ValueError("Mesh has zero extent")
    K = np.loadtxt(str(args.sequence / "cam_K.txt"), dtype=np.float32).reshape(3, 3)

    estimator = WAPREstimator(device=args.device)
    pose_mesh = estimator.prepare_meshes([raw_mesh])[0]
    mesh_center = np.asarray(center_from_mesh(pose_mesh), dtype=np.float64)
    wapr_model_load_seconds = estimator.model_setup_seconds
    mesh_setup_seconds = estimator.last_mesh_setup_seconds
    print("WAPR_READY", {
        "model_load_seconds": wapr_model_load_seconds,
        "mesh_setup_seconds": mesh_setup_seconds,
        "mesh_diameter_m": diameter_m,
    }, flush=True)

    warmup_frame = None
    warmup_instances = None
    for stem in stems:
        with np.load(detector_output / (stem + ".npz"), allow_pickle=False) as data:
            masks = data["masks"]
            if len(masks) == 0:
                continue
            detections = json.loads(str(data["detections"].item()))
        rgb, depth_m = read_rgbd(args.sequence, stem, cv2, np)
        instances = [
            {"mesh": pose_mesh, "diameter_m": diameter_m, "mask": mask}
            for mask in masks
            if np.count_nonzero((mask > 0) & np.isfinite(depth_m) & (depth_m > 0)) > 0
        ]
        if instances:
            warmup_frame = (rgb, depth_m, detections[:len(instances)])
            warmup_instances = instances
            break
    warmup_seconds = 0.0
    if warmup_instances:
        warmup_seconds = estimator.warmup_pose(
            warmup_frame[0], warmup_frame[1], K, warmup_instances,
            calls=args.warmup_calls,
        )
    print("WAPR_WARMUP_SECONDS", warmup_seconds, flush=True)

    recipe.visualize_path = str(args.output)
    rows = []
    inference_seconds = []
    loop_started = time.perf_counter()
    axis_length_m = args.axis_length_mm / 1000.0
    for frame_index, stem in enumerate(stems):
        frame_started = time.perf_counter()
        rgb, depth_m = read_rgbd(args.sequence, stem, cv2, np)
        with np.load(detector_output / (stem + ".npz"), allow_pickle=False) as data:
            masks = data["masks"].copy()
            detections = json.loads(str(data["detections"].item()))
        if len(masks) != len(detections):
            raise ValueError("Detection and mask count mismatch in %s" % stem)

        valid_indices = [
            index for index, mask in enumerate(masks)
            if np.count_nonzero((mask > 0) & np.isfinite(depth_m) & (depth_m > 0)) > 0
        ]
        kept_masks = [masks[index] for index in valid_indices]
        kept_detections = [detections[index] for index in valid_indices]
        instances = [
            {"mesh": pose_mesh, "diameter_m": diameter_m, "mask": mask}
            for mask in kept_masks
        ]
        outputs = []
        batch_seconds = 0.0
        if instances:
            torch.cuda.synchronize(estimator.device)
            batch_started = time.perf_counter()
            outputs = estimator.estimate_many_categories_many_instances(
                rgb, depth_m, K, instances,
            )
            torch.cuda.synchronize(estimator.device)
            batch_seconds = time.perf_counter() - batch_started
            inference_seconds.append(batch_seconds)
        if len(outputs) != len(kept_detections):
            raise RuntimeError("WAPR result count mismatch in %s" % stem)

        pose_rows = []
        frame_objects = []
        for index, (detection, mask, result) in enumerate(zip(kept_detections, kept_masks, outputs)):
            pose = np.asarray(result["pose_4x4"], dtype=np.float32)
            detection_name = "eu-%02d YOLO %.2f" % (index + 1, detection["confidence"])
            pose_rows.append({
                "name": detection_name,
                "pose_4x4": pose,
                "score_6d": float(result["score_6d"]),
                "bbox_xywh": [
                    detection["bbox_xyxy"][0],
                    detection["bbox_xyxy"][1],
                    detection["bbox_xyxy"][2] - detection["bbox_xyxy"][0],
                    detection["bbox_xyxy"][3] - detection["bbox_xyxy"][1],
                ],
                "mesh": raw_mesh,
            })
            frame_objects.append({
                "instance": index + 1,
                "class": detection["class"],
                "yolo_confidence": detection["confidence"],
                "bbox_xyxy": detection["bbox_xyxy"],
                "mask_pixels": int(np.count_nonzero(mask)),
                "valid_depth_pixels": int(np.count_nonzero(
                    (mask > 0) & np.isfinite(depth_m) & (depth_m > 0),
                )),
                "score_6d": float(result["score_6d"]),
                "t_m": pose[:3, 3].tolist(),
                "pose_4x4": pose.tolist(),
            })

        display_rgb = decorate_rgb(rgb, kept_detections, kept_masks, cv2, np)
        frame_path = visualize_6d_pose(
            display_rgb, pose_rows, K,
            filename="frame_%04d.jpg" % frame_index,
        )
        if frame_path is None:
            raise RuntimeError("Pose visualization is disabled")
        image = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
        for object_row in frame_objects:
            draw_obj_axes(image, np.asarray(object_row["pose_4x4"]), K, axis_length_m, cv2, np)
        if not cv2.imwrite(str(frame_path), image):
            raise OSError("Could not write %s" % frame_path)

        detector_timing = detector_by_stem[stem]
        row = {
            "frame": stem,
            "detections": frame_objects,
            "detection_count": len(frame_objects),
            "yolo_seconds": detector_timing["yolo_seconds"],
            "mobile_sam_seconds": detector_timing["mobile_sam_seconds"],
            "wapr_batch_seconds": batch_seconds,
            "frame_loop_seconds_including_visualization": time.perf_counter() - frame_started,
        }
        rows.append(row)
        print("FRAME", frame_index + 1, "/", len(stems), stem,
              "objects", len(frame_objects),
              "wapr_batch_ms", round(batch_seconds * 1000.0, 1),
              "score_6d", [round(row["score_6d"], 3) for row in frame_objects],
              flush=True)

    video_path = args.output / "eu_plug_multi.mp4"
    first_image = cv2.imread(str(args.output / "frame_0000.jpg"), cv2.IMREAD_COLOR)
    if first_image is None:
        raise FileNotFoundError(args.output / "frame_0000.jpg")
    height, width = first_image.shape[:2]
    writer = cv2.VideoWriter(
        str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), args.video_fps, (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError("Could not create video %s" % video_path)
    try:
        for frame_index in range(len(stems)):
            image = cv2.imread(str(args.output / ("frame_%04d.jpg" % frame_index)), cv2.IMREAD_COLOR)
            if image is None:
                raise FileNotFoundError("Missing rendered frame %d" % frame_index)
            writer.write(image)
    finally:
        writer.release()

    total_loop_seconds = time.perf_counter() - loop_started
    all_rows = [obj for frame in rows for obj in frame["detections"]]
    pose_data = {
        "sequence": str(args.sequence),
        "mesh": str(args.mesh),
        "method": "YOLO + MobileSAM per frame; WAPR batch estimation for all detected instances in each frame",
        "tracking": False,
        "device": args.device,
        "backend": args.backend,
        "target_class": args.target_class,
        "confidence_threshold": args.confidence,
        "depth_unit_conversion": "uint16 millimeters to meters",
        "diameter_m": diameter_m,
        "obj_model_center_m": mesh_center.tolist(),
        "axis_length_mm": args.axis_length_mm,
        "detector": detector_summary,
        "wapr_model_load_seconds": wapr_model_load_seconds,
        "mesh_setup_seconds": mesh_setup_seconds,
        "warmup_calls": args.warmup_calls,
        "warmup_seconds": warmup_seconds,
        "mean_wapr_batch_seconds_per_frame": (
            float(np.mean(inference_seconds)) if inference_seconds else 0.0
        ),
        "median_wapr_batch_seconds_per_frame": (
            float(np.median(inference_seconds)) if inference_seconds else 0.0
        ),
        "sequence_loop_seconds_including_visualization": total_loop_seconds,
        "mean_wapr_per_object_seconds": (
            float(sum(inference_seconds) / len(all_rows)) if all_rows else 0.0
        ),
        "frames": rows,
    }
    poses_path = args.output / "poses.json"
    with poses_path.open("w", encoding="utf-8") as stream:
        json.dump(pose_data, stream, indent=2, ensure_ascii=False)
    print("SUMMARY", json.dumps({
        "frames": len(rows),
        "total_instances": len(all_rows),
        "mean_instances_per_frame": (
            round(len(all_rows) / len(rows), 2) if rows else 0.0
        ),
        "mean_yolo_ms": round(
            1000.0 * np.mean([row["yolo_seconds"] for row in rows]), 2,
        ) if rows else 0.0,
        "mean_mobile_sam_ms": round(
            1000.0 * np.mean([row["mobile_sam_seconds"] for row in rows]), 2,
        ) if rows else 0.0,
        "mean_wapr_batch_ms": round(
            1000.0 * pose_data["mean_wapr_batch_seconds_per_frame"], 2,
        ),
        "mean_wapr_per_object_ms": round(
            1000.0 * pose_data["mean_wapr_per_object_seconds"], 2,
        ),
        "video": str(video_path),
        "poses": str(poses_path),
    }, ensure_ascii=False), flush=True)


def main():
    args = parse_args()
    if args.detector_worker:
        detector_stage(args)
    else:
        run_wapr(args)


if __name__ == "__main__":
    main()
