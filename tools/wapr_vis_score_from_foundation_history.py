#!/usr/bin/env python3
"""Render WAPR's candidate-score diagnostic for FoundationPose history input.

This is the WAPR equivalent of FoundationPose's ``vis_score.png``.  It keeps
WAPR's final candidate group after WAPR/SAPR, renders the WBPS crop pairs, and
orders each row by WBPS ``within_group``.  WAPR's score is a group-level
``score_6d``; the per-candidate value shown in the image is ``within_group``.
"""

import argparse
import glob
import html
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np


def load_history(root, observation_id, object_id):
    root = Path(root).expanduser().resolve()
    rows = []
    for manifest_path in glob.glob(str(root / "records" / "**" / "manifest.json"), recursive=True):
        manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        if (manifest.get("observation_id") == observation_id and
                manifest.get("object_id") == object_id and
                manifest.get("status") == "complete"):
            record_dir = root / manifest["record_relpath"]
            rows.append((manifest, record_dir))
    if not rows:
        raise ValueError("no complete records for the requested observation/object")
    rows.sort(key=lambda item: str(item[0].get("instance_id", "")))
    first = rows[0][1]
    rgb_bgr = cv2.imread(str(first / "RGB.png"), cv2.IMREAD_COLOR)
    if rgb_bgr is None:
        raise FileNotFoundError(first / "RGB.png")
    rgb = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB)
    depth = np.load(first / "depth_m.npy", allow_pickle=False).astype(np.float32)
    K = np.loadtxt(first / "cam_K.txt", dtype=np.float32).reshape(3, 3)
    instances = []
    for manifest, record_dir in rows:
        other_bgr = cv2.imread(str(record_dir / "RGB.png"), cv2.IMREAD_COLOR)
        if other_bgr is None:
            raise FileNotFoundError(record_dir / "RGB.png")
        other_rgb = cv2.cvtColor(other_bgr, cv2.COLOR_BGR2RGB)
        other_depth = np.load(record_dir / "depth_m.npy", allow_pickle=False)
        other_K = np.loadtxt(record_dir / "cam_K.txt", dtype=np.float32).reshape(3, 3)
        if not np.array_equal(rgb, other_rgb) or not np.array_equal(depth, other_depth) or not np.array_equal(K, other_K):
            raise ValueError("records do not share identical RGB-D and K")
        mask = cv2.imread(str(record_dir / "mask.png"), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(record_dir / "mask.png")
        result = json.loads((record_dir / "result.json").read_text(encoding="utf-8"))
        instances.append({
            "instance_id": manifest.get("instance_id"), "mask": mask,
            "foundationpose_pose_4x4": result["T_camera_object"],
            "foundationpose_score": result.get("score"),
            "foundationpose_screening": result.get("screening", {}).get("status"),
        })
    model_asset_id = rows[0][0].get("model_asset_id")
    mesh_path = root / "models" / str(model_asset_id) / "model.obj"
    if not mesh_path.is_file():
        raise FileNotFoundError(mesh_path)
    return rgb, depth, K, mesh_path, instances


def depth_panel(z, height=100):
    z = np.asarray(z, dtype=np.float32)
    finite = np.isfinite(z)
    if finite.any():
        lo, hi = np.percentile(z[finite], [2, 98])
        if hi <= lo:
            hi = lo + 1.0
        image = np.clip((z - lo) / (hi - lo), 0.0, 1.0)
    else:
        image = np.zeros_like(z)
    image = (image * 255.0).astype(np.uint8)
    image = cv2.applyColorMap(image, cv2.COLORMAP_TURBO)
    return cv2.resize(image, (160, height), interpolation=cv2.INTER_NEAREST)


def rgb_panel(rgb, height=100):
    rgb = np.clip(np.asarray(rgb) * 255.0, 0, 255).astype(np.uint8)
    rgb = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    return cv2.resize(rgb, (160, height), interpolation=cv2.INTER_LINEAR)


def make_montage(score_a, score_b, within, between, output_path):
    order = np.argsort(-np.asarray(within, dtype=np.float32), kind="stable")
    rows = []
    for candidate_id in order:
        row = np.concatenate([
            rgb_panel(score_a[candidate_id, :3].transpose(1, 2, 0)),
            depth_panel(score_a[candidate_id, 5]),
            rgb_panel(score_b[candidate_id, :3].transpose(1, 2, 0)),
            depth_panel(score_b[candidate_id, 5]),
        ], axis=1)
        cv2.putText(row, "id=%d within=%.3f between=%.3f" % (
            int(candidate_id), float(within[candidate_id]), float(between[candidate_id])),
            (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 0), 1, cv2.LINE_AA)
        rows.extend([row, np.full((5, row.shape[1], 3), 255, dtype=np.uint8)])
    if not rows:
        raise ValueError("WAPR returned no candidates")
    image = np.concatenate(rows[:-1], axis=0)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), image)
    return order


def rotation_difference_deg(a, b):
    delta = np.asarray(a, dtype=np.float64)[:3, :3].T @ np.asarray(b, dtype=np.float64)[:3, :3]
    cosine = np.clip((np.trace(delta) - 1.0) / 2.0, -1.0, 1.0)
    return float(np.degrees(np.arccos(cosine)))


def write_gallery(output_dir, records, observation_id, object_id):
    cards = []
    for row in records:
        instance_id = str(row["instance_id"])
        image = html.escape(row["vis_score"])
        if row.get("pose_comparison_valid"):
            pose_metrics = (
                "<span>Δt: %.1f mm</span><span>ΔR: %.1f°</span>"
                % (row["translation_difference_mm"], row["rotation_difference_deg"])
            )
        else:
            pose_metrics = "<span>pose Δ: not compared (mesh/frame differs)</span>"
        cards.append(f"""<article class="card">
  <h2>{html.escape(instance_id)}</h2>
  <div class="metrics"><span>WAPR group score: {row['score_6d']:.4f}</span>
    <span>FP raw score: {row['foundationpose_score']:.4f}</span>
    {pose_metrics}
    <span>FP screening: {html.escape(str(row['foundationpose_screening']))}</span></div>
  <a href="{image}"><img loading="lazy" src="{image}" alt="{html.escape(instance_id)} WBPS candidates"></a>
  <p>Rows are sorted by WBPS within_group. Candidate 0 is the WAPR-selected pose.
  The two algorithms' score scales are different and are shown only as context.</p>
</article>""")
    page = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>WAPR vs FoundationPose candidate review</title>
<style>
body{font:15px system-ui,sans-serif;margin:24px;background:#15171b;color:#eee}header{max-width:1200px;margin:auto}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(650px,1fr));gap:20px;max-width:1800px;margin:20px auto}
.card{background:#22262d;padding:16px;border-radius:10px;overflow:hidden}.card h2{margin:0 0 8px}
.metrics{display:flex;gap:8px;flex-wrap:wrap}.metrics span{background:#343a44;padding:5px 8px;border-radius:5px}
img{width:100%;height:auto;margin-top:10px}p{color:#c5cbd4;line-height:1.4}
</style><header><h1>WAPR WBPS candidate review</h1>
<p>Observation: OBSERVATION · object: OBJECT · instances: COUNT</p>
<p>Each image shows rendered RGB/depth and observed RGB/depth for every final WAPR candidate.
The overlay text gives candidate ID, within_group and between_group. Highest within_group is selected.</p>
<p>WAPR's group score and FoundationPose's scorer logit are different quantities. Δt/ΔR compare the returned object-to-camera poses in the shared original mesh frame.</p></header>
<main class="grid">CARDS</main></html>"""
    page = page.replace("OBSERVATION", html.escape(str(observation_id)))
    page = page.replace("object: OBJECT", "object: " + html.escape(str(object_id)))
    page = page.replace("COUNT", str(len(records))).replace("CARDS", "\n".join(cards))
    (output_dir / "index.html").write_text(page, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--history-root", default="/home/yixiaoshen/Repo/FoundationPose/data/pose_history")
    parser.add_argument("--observation-id", required=True)
    parser.add_argument("--object-id", required=True)
    parser.add_argument("--mesh", type=Path, default=None,
                        help="Optional WAPR mesh override; vertices must be in meters")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--backend", choices=("torch", "trt"), default="torch")
    parser.add_argument("--max-instances", type=int, default=0)
    args = parser.parse_args()
    os.environ["WAPR_BACKEND"] = args.backend
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

    import torch
    import trimesh
    from wapr import WAPREstimator, recipe
    from wapr.estimator import (
        center_from_mesh, depth2xyzmap_batch, guess_translations,
        make_view_rots,
    )
    from wapr.ogl import make_crop_pair

    rgb, depth, K, history_mesh_path, instances = load_history(
        args.history_root, args.observation_id, args.object_id)
    if args.max_instances > 0:
        instances = instances[:args.max_instances]
    mesh_path = args.mesh.expanduser().resolve() if args.mesh else history_mesh_path
    if not mesh_path.is_file():
        raise FileNotFoundError(mesh_path)
    pose_comparison_valid = mesh_path.resolve() == history_mesh_path.resolve()
    mesh = trimesh.load(str(mesh_path), force="mesh", process=False)
    diameter_m = float(np.linalg.norm(mesh.extents))
    est = WAPREstimator(device=args.device)
    pose_mesh = est.prepare_meshes([mesh])[0]
    mesh_id = est.renderer.cached_mesh_id(pose_mesh)
    center = center_from_mesh(pose_mesh)
    view_count, inplane_count = recipe.n_view, recipe.n_inplane
    rots = make_view_rots(view_count, inplane_count)
    group = int(rots.shape[0])
    est._require_engine_group(view_count, inplane_count)

    rgb_pose = torch.as_tensor(rgb, device=est.device, dtype=torch.float32)
    depth_pose = torch.as_tensor(depth, device=est.device, dtype=torch.float32)
    camera_pose = torch.as_tensor(K, device=est.device, dtype=torch.float32)[None]
    observed_xyz = depth2xyzmap_batch(depth_pose[None], camera_pose).permute(0, 3, 1, 2)
    output_dir = args.output.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    all_meta = []

    for index, instance in enumerate(instances):
        mask = np.asarray(instance["mask"])
        translation = guess_translations(depth, [mask], K, device=est.device)[0]
        poses_np = np.zeros((group, 4, 4), dtype=np.float32)
        poses_np[:, 3, 3] = 1.0
        poses_np[:, :3, :3] = rots
        poses_np[:, :3, 3] = translation
        poses = torch.as_tensor(poses_np, device=est.device)
        mask_pose = torch.as_tensor(mask, device=est.device, dtype=torch.float32).repeat(group, 1, 1)
        mesh_rows = [pose_mesh] * group
        mesh_ids = [mesh_id] * group
        center_rows = np.repeat(np.asarray(center, dtype=np.float32)[None], group, axis=0)
        diameters = np.full(group, diameter_m, dtype=np.float32)

        poses = est._refine(
            est.nets["wapr_w_mask"], poses, rgb_pose, depth_pose, mask_pose, K,
            pose_mesh, center_rows, diameters, iters=recipe.wapr_iters,
            max_rot=recipe.wapr_max_rot_rad, crop_ratio=recipe.refine_crop_ratio,
            use_mask=True, meshes=mesh_rows, group_size=group,
            observed_xyz=observed_xyz, mesh_ids=mesh_ids)
        poses = est._refine(
            est.nets["sapr"], poses, rgb_pose, depth_pose, mask_pose, K,
            pose_mesh, center_rows, diameters, iters=recipe.sapr_iters,
            max_rot=recipe.sapr_max_rot_rad, crop_ratio=recipe.refine_crop_ratio,
            use_mask=False, meshes=mesh_rows, group_size=group,
            observed_xyz=observed_xyz, mesh_ids=mesh_ids)
        # The helper is module-level in wapr.estimator; use the same conversion
        # as _wbps without duplicating any geometry operation.
        from wapr.estimator import poses_original_to_centered
        centered_poses = poses_original_to_centered(poses, center_rows)
        score_a, score_b, _, _ = make_crop_pair(
            rgb_pose, depth_pose, mask_pose, centered_poses, K, pose_mesh, diameters,
            crop_ratio=recipe.wbps_crop_ratio, use_mask=False, device=est.device,
            meshes=mesh_rows, observed_xyz=observed_xyz, mesh_ids=mesh_ids)
        with torch.no_grad():
            score_output = est.nets["wbps"](score_a, score_b, L=group)
        within = score_output["within_group"].reshape(group).detach().float().cpu().numpy()
        between = score_output["between_group"].reshape(group).detach().float().cpu().numpy()
        montage = output_dir / ("instance_%s_vis_score.png" % instance["instance_id"])
        order = make_montage(score_a.detach().cpu().numpy(), score_b.detach().cpu().numpy(), within, between, montage)
        best = int(order[0])
        selected = poses[best].detach().float().cpu().numpy()
        np.savetxt(output_dir / ("instance_%s_pose.txt" % instance["instance_id"]), selected, fmt="%.9f")
        translation_difference_mm = None
        rotation_difference = None
        if pose_comparison_valid:
            fp_pose = np.asarray(instance["foundationpose_pose_4x4"], dtype=np.float32)
            translation_difference_mm = float(np.linalg.norm(selected[:3, 3] - fp_pose[:3, 3]) * 1000.0)
            rotation_difference = rotation_difference_deg(fp_pose, selected)
        all_meta.append({
            "instance_id": instance["instance_id"], "candidate_count": group,
            "best_candidate_id": best, "within_group": within.tolist(),
            "between_group": between.tolist(),
            "score_6d": float((100.0 - float(np.max(between))) / 200.0),
            "foundationpose_score": float(instance["foundationpose_score"]),
            "foundationpose_screening": instance["foundationpose_screening"],
            "pose_comparison_valid": pose_comparison_valid,
            "translation_difference_mm": translation_difference_mm,
            "rotation_difference_deg": rotation_difference,
            "vis_score": montage.name,
        })
        print("WAPR_VIS_SCORE", instance["instance_id"], montage, "best", best, flush=True)

    (output_dir / "manifest.json").write_text(json.dumps({
        "source": "FoundationPose history", "observation_id": args.observation_id,
        "object_id": args.object_id, "mesh": str(mesh_path),
        "history_mesh": str(history_mesh_path), "pose_comparison_valid": pose_comparison_valid,
        "diameter_m": diameter_m,
        "candidate_count": group, "backend": args.backend, "instances": all_meta,
        "note": "Rows are sorted by WBPS within_group; score_6d is group-level. Pose deltas are omitted when the WAPR mesh path differs from the archived FoundationPose mesh.",
    }, indent=2), encoding="utf-8")
    write_gallery(output_dir, all_meta, args.observation_id, args.object_id)


if __name__ == "__main__":
    main()
