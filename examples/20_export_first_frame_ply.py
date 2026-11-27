# SPDX-License-Identifier: LGPL-2.1-only
"""Export one RGB-D frame and all estimated object poses as MeshLab PLY files.

The output also follows FoundationPose's debug layout: scene_complete.ply and
ob_in_cam/*.txt. All geometry is in the camera frame and measured in meters.
"""

import argparse
import json
from pathlib import Path


EXAMPLES_DIR = Path(__file__).resolve().parent
RELEASE_DIR = EXAMPLES_DIR.parent
FOUNDATION_DATA = RELEASE_DIR.parent / "FoundationPose" / "demo_data" / "eu-plug"
DEFAULT_SEQUENCE = FOUNDATION_DATA / "scene_eu-plug" / "multi_inbox01_eu-plug"
DEFAULT_MESH = FOUNDATION_DATA / "mesh_eu-plug" / "TexturedMeshSimplified.obj"
DEFAULT_RESULT = RELEASE_DIR / "results" / "yolo_multi_inbox01_eu-plug"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequence", type=Path, default=DEFAULT_SEQUENCE)
    parser.add_argument("--result-dir", type=Path, default=DEFAULT_RESULT,
                        help="Existing WAPR YOLO multi-object result directory")
    parser.add_argument("--mesh-file", type=Path, default=DEFAULT_MESH)
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="Defaults to <result-dir>/first_frame_3d")
    parser.add_argument("--crop-padding", type=float, default=0.05,
                        help="Camera cloud padding around the union of posed mesh bounds, meters")
    parser.add_argument("--axis-size", type=float, default=0.02,
                        help="Object coordinate axis length, meters")
    parser.add_argument("--max-cloud-points", type=int, default=0,
                        help="Optional deterministic cap; 0 keeps every valid depth point")
    args = parser.parse_args()
    if args.crop_padding < 0 or args.axis_size <= 0 or args.max_cloud_points < 0:
        parser.error("crop padding and max points must be nonnegative; axis size must be positive")
    args.sequence = args.sequence.expanduser().resolve()
    args.result_dir = args.result_dir.expanduser().resolve()
    args.mesh_file = args.mesh_file.expanduser().resolve()
    if args.output_dir is not None:
        args.output_dir = args.output_dir.expanduser().resolve()
    else:
        args.output_dir = args.result_dir / "first_frame_3d"
    return args


def make_axis(origin, direction, length, color, trimesh):
    end = origin + direction * float(length)
    axis = trimesh.creation.cylinder(
        radius=max(float(length) * 0.025, 0.0003),
        segment=np.stack([origin, end], axis=0),
        sections=8,
    )
    axis.visual = trimesh.visual.ColorVisuals(
        mesh=axis,
        vertex_colors=np.tile(np.asarray([*color, 255], dtype=np.uint8), (len(axis.vertices), 1)),
    )
    return axis


def main():
    args = parse_args()
    import cv2
    import numpy as np
    import trimesh

    poses_path = args.result_dir / "poses.json"
    if not poses_path.is_file():
        raise FileNotFoundError("WAPR results not found: %s" % poses_path)
    if not args.mesh_file.is_file():
        raise FileNotFoundError(args.mesh_file)
    if not args.sequence.is_dir():
        raise FileNotFoundError(args.sequence)

    result = json.loads(poses_path.read_text(encoding="utf-8"))
    if result.get("sequence") != str(args.sequence):
        raise ValueError("Result sequence does not match --sequence")
    if result.get("mesh") != str(args.mesh_file):
        raise ValueError("Result mesh does not match --mesh-file")
    if not result.get("frames"):
        raise ValueError("WAPR result has no frames")
    first = result["frames"][0]
    stem = first["frame"]
    if not first["detections"]:
        raise ValueError("The first frame contains no WAPR detections")

    rgb_path = args.sequence / "rgb" / (stem + ".png")
    if not rgb_path.is_file():
        rgb_path = next(
            (args.sequence / "rgb" / (stem + suffix) for suffix in (".jpg", ".jpeg")
             if (args.sequence / "rgb" / (stem + suffix)).is_file()),
            rgb_path,
        )
    bgr = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
    depth_raw = cv2.imread(
        str(args.sequence / "depth" / (stem + ".png")), cv2.IMREAD_UNCHANGED,
    )
    if bgr is None or depth_raw is None:
        raise FileNotFoundError("Could not read first RGB-D frame %s" % stem)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if depth_raw.ndim == 3:
        depth_raw = depth_raw[..., 0]
    depth_m = depth_raw.astype(np.float32) / 1000.0
    height, width = depth_m.shape
    if rgb.shape[:2] != (height, width):
        raise ValueError("RGB-depth size mismatch")
    K = np.loadtxt(str(args.sequence / "cam_K.txt"), dtype=np.float64).reshape(3, 3)

    detector_path = args.result_dir / "detector" / (stem + ".npz")
    with np.load(detector_path, allow_pickle=False) as archive:
        masks = archive["masks"].copy()
    if len(masks) != len(first["detections"]):
        raise ValueError("First frame mask count does not match saved poses")

    rows = first["detections"]
    mesh_source = trimesh.load(str(args.mesh_file), force="mesh", process=False)
    if not isinstance(mesh_source, trimesh.Trimesh):
        raise TypeError("Expected one mesh")

    u, v = np.meshgrid(
        np.arange(width, dtype=np.float32),
        np.arange(height, dtype=np.float32),
    )
    z = depth_m
    valid = np.isfinite(z) & (z > 0)
    points = np.stack((
        (u[valid] - K[0, 2]) * z[valid] / K[0, 0],
        (v[valid] - K[1, 2]) * z[valid] / K[1, 1],
        z[valid],
    ), axis=1).astype(np.float32)
    colors = rgb[valid].astype(np.uint8)
    if args.max_cloud_points and len(points) > args.max_cloud_points:
        indices = np.linspace(0, len(points) - 1, args.max_cloud_points, dtype=np.int64)
        points = points[indices]
        colors = colors[indices]

    posed_meshes = []
    axis_meshes = []
    all_vertices = []
    palette = (
        (240, 80, 70), (40, 160, 250), (70, 210, 100), (220, 100, 220),
        (245, 190, 55), (70, 210, 220), (170, 120, 80), (150, 170, 245),
        (245, 115, 155), (130, 210, 80), (255, 145, 65),
    )
    axis_colors = (
        (255, 40, 40),
        (40, 230, 60),
        (50, 100, 255),
    )
    directions = np.eye(3, dtype=np.float64)
    manifest_rows = []
    for index, row in enumerate(rows):
        pose = np.asarray(row["pose_4x4"], dtype=np.float64).reshape(4, 4)
        if not np.isfinite(pose).all():
            raise ValueError("Non-finite pose in first frame")
        posed = mesh_source.copy()
        posed.apply_transform(pose)
        color = palette[index % len(palette)]
        posed.visual = trimesh.visual.ColorVisuals(
            mesh=posed,
            vertex_colors=np.tile(np.asarray([*color, 255], dtype=np.uint8), (len(posed.vertices), 1)),
        )
        posed_meshes.append(posed)
        all_vertices.append(np.asarray(posed.vertices, dtype=np.float64))
        origin = pose[:3, 3]
        rotation = pose[:3, :3]
        for direction, axis_color in zip(directions, axis_colors):
            axis_meshes.append(make_axis(
                origin,
                rotation @ direction,
                args.axis_size,
                axis_color,
                trimesh,
            ))
        manifest_rows.append({
            "instance": index + 1,
            "class": row["class"],
            "yolo_confidence": row["yolo_confidence"],
            "score_6d": row["score_6d"],
            "t_m": row["t_m"],
            "bbox_xyxy": row["bbox_xyxy"],
            "pose_file": "ob_in_cam/%02d.txt" % (index + 1),
            "posed_mesh_file": "posed_instance_%02d.ply" % (index + 1),
            "mesh_color_rgb": list(color),
        })

    all_vertices = np.concatenate(all_vertices, axis=0)
    crop_min = all_vertices.min(axis=0) - float(args.crop_padding)
    crop_max = all_vertices.max(axis=0) + float(args.crop_padding)
    in_crop = np.all((points >= crop_min) & (points <= crop_max), axis=1)
    crop_points = points[in_crop]
    crop_colors = colors[in_crop]
    if len(crop_points) == 0:
        raise ValueError("The crop is empty; increase --crop-padding")

    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    pose_dir = output / "ob_in_cam"
    pose_dir.mkdir(exist_ok=True)
    cloud = trimesh.points.PointCloud(vertices=points, colors=colors)
    crop_cloud = trimesh.points.PointCloud(vertices=crop_points, colors=crop_colors)
    cloud.export(output / "scene_complete.ply")
    crop_cloud.export(output / "scene_crop.ply")

    for index, (row, posed) in enumerate(zip(rows, posed_meshes), start=1):
        pose = np.asarray(row["pose_4x4"], dtype=np.float64).reshape(4, 4)
        np.savetxt(pose_dir / ("%02d.txt" % index), pose, fmt="%.9f")
        posed.export(output / ("posed_instance_%02d.ply" % index))

    posed_only = trimesh.util.concatenate(posed_meshes + axis_meshes)
    posed_only.export(output / "predicted_instances_and_axes.ply")
    crop_points_mesh = trimesh.Trimesh(
        vertices=crop_points,
        faces=np.empty((0, 3), dtype=np.int64),
        vertex_colors=np.column_stack([crop_colors, np.full(len(crop_colors), 255, dtype=np.uint8)]),
        process=False,
    )
    combined = trimesh.util.concatenate([crop_points_mesh, posed_only])
    combined_path = output / "first_frame_combined.ply"
    combined.export(combined_path)

    with (output / "manifest.json").open("w", encoding="utf-8") as stream:
        json.dump({
            "frame": stem,
            "units": "meters",
            "coordinate_frame": "OpenCV camera frame, x right, y down, z forward",
            "camera_intrinsics": K.tolist(),
            "scene_points": len(points),
            "cropped_scene_points": len(crop_points),
            "crop_padding_m": args.crop_padding,
            "axis_size_m": args.axis_size,
            "instances": manifest_rows,
            "meshlab_file": combined_path.name,
        }, stream, indent=2, ensure_ascii=False)

    print("FIRST_FRAME_PLY", json.dumps({
        "frame": stem,
        "instances": len(rows),
        "scene_points": len(points),
        "cropped_scene_points": len(crop_points),
        "output_dir": str(output),
        "meshlab": str(combined_path),
        "foundationpose_debug_dir": str(output),
    }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    import numpy as np

    main()
