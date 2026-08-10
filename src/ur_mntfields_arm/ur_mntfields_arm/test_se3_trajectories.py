"""Test a trained SE(3) field on fixed UR5 goals without ROS or simulation."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
import numpy as np
import torch

from ur_mntfields_arm.collision_checker import (
    UR5PointCloudCollisionChecker,
    wrist_camera_collision_spheres,
)
from ur_mntfields_arm.se3_field_model import SE3FieldModel
from ur_mntfields_arm.se3_rollout import plan_se3_route_candidates
from ur_mntfields_arm.ur5_kinematics import UR5Kinematics
from ur_mntfields_arm.view_workspace_multi_goal_trajectories_3d import (
    DEFAULT_START_Q,
)
from ur_mntfields_arm.view_workspace_field_trajectories_3d import (
    _draw_box,
    _equal_axes,
    _load_scene,
)
from ur_mntfields_arm.voxel_map import SparseVoxelMap


OBSTACLE_FIVE_GOALS_Q = np.asarray(
    [
        [-0.589500, -0.990922, 0.749026, -2.856383, -1.569975, -0.000002],
        [-0.389500, -1.128930, 0.130418, -2.333465, -1.569975, -0.000002],
        [-0.972392, -0.657286, 1.422468, -3.499087, -0.611671, -0.000002],
        [-0.000004, -0.818845, 1.678073, -3.989932, -1.570000, -0.000002],
        [0.130310, -1.039200, 0.766564, -2.747454, -1.570000, -0.000002],
    ],
    dtype=np.float64,
)


def build_parser() -> argparse.ArgumentParser:
    """Define offline trajectory-test arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("offline_testing/se3_workspace_objects/model/se3_field_final.pt"),
    )
    parser.add_argument(
        "--voxel-map",
        type=Path,
        default=Path("online_runs/workspace_objects_v1_001/model/voxel_map_final.npz"),
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path("offline_testing/se3_workspace_objects/trajectory_test"),
    )
    parser.add_argument(
        "--scene-config", type=Path,
        default=Path("src/ur_mntfields_arm_sim/config/sim_scene.yaml"),
    )
    parser.add_argument("--world-from-base-xyz", type=float, nargs=3, default=[0.15, 0.35, 0.50])
    parser.add_argument("--max-occupied-points", type=int, default=12000)
    parser.add_argument("--occupied-point-size", type=float, default=3.0)
    parser.add_argument("--occupied-alpha", type=float, default=0.28)
    parser.add_argument("--orientation-axis-length-m", type=float, default=0.04)
    parser.add_argument("--orientation-axis-count", type=int, default=8)
    parser.add_argument("--hide-orientation-axes", action="store_true")
    parser.add_argument("--no-individual-plots", action="store_true")
    parser.add_argument("--show-combined", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--route-mode", choices=("sequence", "independent"), default="sequence")
    parser.add_argument("--goals-npz", type=Path, default=None)
    parser.add_argument("--max-steps", type=int, default=160)
    parser.add_argument("--translation-step-m", type=float, default=0.015)
    parser.add_argument("--rotation-step-deg", type=float, default=3.0)
    parser.add_argument("--rollout-candidates", type=int, default=24)
    parser.add_argument("--rollout-direction-noise", type=float, default=0.70)
    parser.add_argument("--rollout-seed", type=int, default=41)
    parser.add_argument("--required-clearance-m", type=float, default=0.005)
    parser.add_argument(
        "--exhaustive-rollouts", action="store_true",
        help="Evaluate all requested rollouts instead of stopping at the first safe lift.",
    )
    parser.add_argument("--ik-backend", choices=("beam", "differential"), default="beam")
    parser.add_argument("--no-show", action="store_true")
    return parser


def load_field(checkpoint: Path, device: str) -> SE3FieldModel:
    """Construct and restore an SE(3) field from one checkpoint."""
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    bounds = np.asarray(payload["position_bounds"], dtype=np.float32)
    field = SE3FieldModel(checkpoint.parent, bounds, device=device)
    field.load_checkpoint(checkpoint)
    return field


def collision_diagnostics(checker, q: np.ndarray) -> dict[str, object]:
    """Separate environment clearance from the closest self-collision pair."""
    centers, radii = checker.robot_spheres(np.asarray(q, dtype=np.float64))
    if checker.kdtree is not None and len(centers):
        distances, _indices = checker.kdtree.query(centers, k=1)
        environment_clearance = float(np.min(distances - radii))
    else:
        environment_clearance = float("inf")
    counts = [len(spheres) for spheres in checker.link_spheres_local]
    link_ids = np.concatenate([
        np.full(count, link, dtype=np.int64) for link, count in enumerate(counts)
    ])
    best_clearance = float("inf")
    best_pair = (-1, -1)
    for first in range(len(centers)):
        for second in range(first + 1, len(centers)):
            if abs(int(link_ids[first]) - int(link_ids[second])) <= 1:
                continue
            clearance = float(
                np.linalg.norm(centers[first] - centers[second])
                - radii[first] - radii[second]
            )
            if clearance < best_clearance:
                best_clearance = clearance
                best_pair = (first, second)
    link_names = ("shoulder", "upper_arm", "forearm", "wrist_1", "wrist_2", "wrist_3")
    first, second = best_pair
    return {
        "environment_clearance_m": environment_clearance,
        "self_clearance_m": best_clearance,
        "calibrated_self_clearance_m": float(
            checker.self_collision_clearance_batch(np.asarray(q, dtype=np.float64))[0]
        ),
        "self_link_pair": [
            link_names[int(link_ids[first])], link_names[int(link_ids[second])]
        ] if first >= 0 else [],
        "self_sphere_indices": [first, second],
        "sphere_centers": centers,
        "sphere_radii": radii,
    }


def evaluate_routes(
    args: argparse.Namespace,
) -> tuple[list[dict[str, object]], np.ndarray, list[dict[str, object]]]:
    """Roll out, lift, and collision-check the fixed six-goal route set."""
    field = load_field(args.checkpoint, args.device)
    kinematics = UR5Kinematics()
    voxel_map = SparseVoxelMap.load(args.voxel_map)
    camera_in_tool, scene_boxes, support_boxes, boxes_frame = _load_scene(args.scene_config)
    if boxes_frame == "world":
        offset = np.asarray(args.world_from_base_xyz, dtype=np.float64)
        scene_boxes[:, :3] -= offset
        support_boxes[:, :3] -= offset
    collision_boxes = np.vstack((scene_boxes, support_boxes))
    checker = UR5PointCloudCollisionChecker(
        kinematics,
        voxel_map.occupied_points(),
        box_obstacles=collision_boxes,
        support_box_count=len(support_boxes),
        attached_spheres_local=wrist_camera_collision_spheres(camera_in_tool),
    )
    goals = (
        np.asarray(np.load(args.goals_npz)["goals_q"], dtype=np.float64).reshape(-1, 6)
        if args.goals_npz is not None else OBSTACLE_FIVE_GOALS_Q.copy()
    )
    sources = (
        np.vstack((DEFAULT_START_Q, goals[:-1]))
        if args.route_mode == "sequence"
        else np.broadcast_to(DEFAULT_START_Q, goals.shape).copy()
    )
    results: list[dict[str, object]] = []
    pose_routes: list[np.ndarray] = []
    route_diagnostics: list[dict[str, object]] = []
    for index, (start_q, goal_q) in enumerate(zip(sources, goals), start=1):
        plan = plan_se3_route_candidates(
            field,
            kinematics.fk(start_q),
            kinematics.fk(goal_q),
            start_q,
            kinematics,
            checker,
            candidate_count=args.rollout_candidates,
            direction_noise=args.rollout_direction_noise,
            random_seed=args.rollout_seed + 1000 * index,
            ik_backend=args.ik_backend,
            stop_on_first_safe=not args.exhaustive_rollouts,
            clearance_margin_m=args.required_clearance_m,
            translation_step_m=args.translation_step_m,
            rotation_step_rad=np.deg2rad(args.rotation_step_deg),
            max_steps=args.max_steps,
        )
        rollout = plan.rollout
        pose_routes.append(rollout.poses)
        joint_path, failed_ik, ik_trace = plan.joint_path, plan.failed_waypoint, plan.ik_trace
        clearance = np.zeros((0,), dtype=np.float32)
        if len(joint_path):
            clearance = checker.clearance_batch(joint_path)
        max_joint_step = (
            float(np.max(np.abs(np.diff(joint_path, axis=0)))) if len(joint_path) > 1 else 0.0
        )
        rejected_q = ik_trace.get("rejected_q")
        last_details = collision_diagnostics(checker, joint_path[-1]) if len(joint_path) else None
        rejected_details = (
            collision_diagnostics(checker, np.asarray(rejected_q))
            if rejected_q is not None else None
        )
        route_diagnostics.append({
            "joint_path": joint_path,
            "rejected_q": rejected_q,
            "last_details": last_details,
            "rejected_details": rejected_details,
        })
        results.append(
            {
                "goal": index,
                "rollout_reached": rollout.reached,
                "rollout_steps": rollout.steps,
                "pose_waypoints": len(rollout.poses),
                "final_position_error_m": rollout.final_position_error_m,
                "final_rotation_error_deg": float(np.rad2deg(rollout.final_rotation_error_rad)),
                "rollout_failure": rollout.failure_reason,
                "selected_rollout_candidate": plan.candidate_index,
                "rollout_candidates_tested": plan.candidates_tested,
                "safe_rollout_candidates": plan.safe_candidates,
                "ik_success": failed_ik < 0,
                "ik_failed_waypoint": failed_ik,
                "ik_failure_reason": str(ik_trace["failure_reason"]),
                "ik_candidates_generated": int(ik_trace["ik_candidates_generated"]),
                "collision_pruned_branches": int(ik_trace["collision_pruned_branches"]),
                "surviving_ik_branches": int(ik_trace["surviving_branches"]),
                "joint_waypoints": len(joint_path),
                "max_joint_step_rad": max_joint_step,
                "minimum_clearance_m": float(np.min(clearance)) if len(clearance) else None,
                "collision_free": bool(
                    failed_ik < 0
                    and len(clearance)
                    and np.all(clearance >= args.required_clearance_m)
                ),
                "rejection_pose_waypoint": failed_ik,
                "last_environment_clearance_m": (
                    float(last_details["environment_clearance_m"]) if last_details else None
                ),
                "last_self_clearance_m": (
                    float(last_details["self_clearance_m"]) if last_details else None
                ),
                "last_calibrated_self_clearance_m": (
                    float(last_details["calibrated_self_clearance_m"])
                    if last_details else None
                ),
                "rejected_environment_clearance_m": (
                    float(rejected_details["environment_clearance_m"])
                    if rejected_details else None
                ),
                "rejected_self_clearance_m": (
                    float(rejected_details["self_clearance_m"])
                    if rejected_details else None
                ),
                "rejected_calibrated_self_clearance_m": (
                    float(rejected_details["calibrated_self_clearance_m"])
                    if rejected_details else None
                ),
                "rejected_self_link_pair": (
                    rejected_details["self_link_pair"] if rejected_details else []
                ),
            }
        )
    return results, np.asarray(pose_routes, dtype=object), route_diagnostics


def _draw_sphere_glyph(axis, center: np.ndarray, radius: float, color: str, alpha: float, width: float) -> None:
    """Draw three great circles as a lightweight collision-sphere glyph."""
    angle = np.linspace(0.0, 2.0 * np.pi, 18)
    cosine, sine = float(radius) * np.cos(angle), float(radius) * np.sin(angle)
    x, y, z = np.asarray(center, dtype=np.float64)
    axis.plot(x + cosine, y + sine, z + 0.0 * angle, color=color, alpha=alpha, linewidth=width)
    axis.plot(x + cosine, y + 0.0 * angle, z + sine, color=color, alpha=alpha, linewidth=width)
    axis.plot(x + 0.0 * angle, y + cosine, z + sine, color=color, alpha=alpha, linewidth=width)


def draw_ik_diagnostic(
    path: Path,
    occupied: np.ndarray,
    poses: np.ndarray,
    result: dict[str, object],
    diagnostic: dict[str, object],
    scene_boxes: np.ndarray,
    support_boxes: np.ndarray,
    kinematics: UR5Kinematics,
    checker,
    show: bool,
) -> None:
    """Plot proposed versus lifted poses and every accepted robot sphere model."""
    import matplotlib.pyplot as plt

    figure = plt.figure(figsize=(13, 10))
    axis = figure.add_subplot(111, projection="3d")
    points = np.asarray(occupied, dtype=np.float64).reshape(-1, 3)
    if len(points):
        axis.scatter(*points.T, s=2.0, c="0.4", alpha=0.18, depthshade=False)
    for box in scene_boxes:
        _draw_box(axis, box, "black", 0.55)
    for box in support_boxes:
        _draw_box(axis, box, "#8c6d31", 0.45)

    route = np.asarray(poses, dtype=np.float64).reshape(-1, 4, 4)
    xyz = route[:, :3, 3]
    joint_path = np.asarray(diagnostic["joint_path"], dtype=np.float64).reshape(-1, 6)
    accepted_count = min(len(joint_path), len(route))
    lifted_xyz = np.asarray([kinematics.fk(q)[:3, 3] for q in joint_path])
    axis.plot(*xyz.T, color="0.65", linestyle=":", linewidth=1.5, label="complete SE(3) proposal")
    if len(lifted_xyz):
        axis.plot(*lifted_xyz.T, color="#2ca02c", linewidth=3.0, label="accepted IK lift")
    if accepted_count < len(xyz):
        remainder = xyz[max(0, accepted_count - 1):]
        axis.plot(*remainder.T, color="#d62728", linestyle="--", linewidth=2.5, label="unlifted proposal")

    link_colors = ("#9467bd", "#1f77b4", "#17becf", "#bcbd22", "#ff7f0e", "#e377c2")
    counts = [len(spheres) for spheres in checker.link_spheres_local]
    sphere_link_colors = np.concatenate([
        np.full(count, color, dtype=object) for count, color in zip(counts, link_colors)
    ])
    for waypoint, q in enumerate(joint_path):
        centers, radii = checker.robot_spheres(q)
        emphasized = waypoint == len(joint_path) - 1
        for center, radius, color in zip(centers, radii, sphere_link_colors):
            _draw_sphere_glyph(
                axis, center, radius, str(color), 0.55 if emphasized else 0.055,
                0.8 if emphasized else 0.22,
            )

    rejected_q = diagnostic.get("rejected_q")
    rejected_details = diagnostic.get("rejected_details")
    if rejected_q is not None and rejected_details is not None:
        centers = np.asarray(rejected_details["sphere_centers"])
        radii = np.asarray(rejected_details["sphere_radii"])
        colliding = set(int(value) for value in rejected_details["self_sphere_indices"])
        for sphere_index, (center, radius) in enumerate(zip(centers, radii)):
            highlight = sphere_index in colliding
            _draw_sphere_glyph(
                axis, center, radius, "#ff0000" if highlight else "#111111",
                1.0 if highlight else 0.28, 2.4 if highlight else 0.55,
            )
        rejected_tool = kinematics.fk(np.asarray(rejected_q))[:3, 3]
        axis.scatter(*rejected_tool, marker="X", s=140, c="#ff0000", label="rejected IK configuration")

    frame_indices = np.linspace(0, len(route) - 1, min(8, len(route)), dtype=int)
    for frame_index in np.unique(frame_indices):
        pose = route[frame_index]
        origin = pose[:3, 3]
        for axis_index, color in enumerate(("red", "green", "blue")):
            direction = 0.05 * pose[:3, axis_index]
            axis.quiver(*origin, *direction, color=color, linewidth=1.2)

    pair = result.get("rejected_self_link_pair", [])
    axis.set_title(
        f"Goal {result['goal']} IK diagnostic: accepted robot spheres and rejected branch\n"
        f"closest rejected self pair={pair or 'none'}, "
        f"environment={result.get('rejected_environment_clearance_m')} m, "
        f"self={result.get('rejected_self_clearance_m')} m"
    )
    axis.set_xlabel("x [m]")
    axis.set_ylabel("y [m]")
    axis.set_zlabel("z [m]")
    axis.legend(loc="upper right")
    geometry = [points, xyz]
    if len(joint_path):
        all_centers = [checker.robot_spheres(q)[0] for q in joint_path]
        geometry.extend(all_centers)
    _equal_axes(axis, np.vstack([value for value in geometry if len(value)]))
    figure.tight_layout()
    figure.savefig(path, dpi=190)
    if not show:
        plt.close(figure)


def draw_figure(
    path: Path,
    occupied: np.ndarray,
    routes: np.ndarray,
    scene_boxes: np.ndarray,
    support_boxes: np.ndarray,
    show: bool,
    occupied_point_size: float = 3.0,
    occupied_alpha: float = 0.28,
    orientation_axis_length_m: float = 0.04,
    orientation_axis_count: int = 8,
    show_orientation_axes: bool = True,
    route_labels: list[str] | None = None,
    route_results: list[dict[str, object]] | None = None,
) -> None:
    """Draw readable cabinet geometry and optionally show the live figure."""
    import matplotlib.pyplot as plt

    figure = plt.figure(figsize=(12, 9))
    axis = figure.add_subplot(111, projection="3d")
    points = np.asarray(occupied, dtype=np.float64).reshape(-1, 3)
    if len(points):
        stride = max(1, len(points) // 12000)
        shown = points[::stride]
        axis.scatter(
            shown[:, 0], shown[:, 1], shown[:, 2],
            s=max(0.1, float(occupied_point_size)), c="0.28",
            alpha=float(np.clip(occupied_alpha, 0.0, 1.0)), depthshade=False,
        )
    for box in scene_boxes:
        _draw_box(axis, box, "black", 0.65)
    for box in support_boxes:
        _draw_box(axis, box, "#8c6d31", 0.55)
    colors = plt.cm.tab10(np.linspace(0.0, 1.0, max(1, len(routes))))
    labels = route_labels or [f"goal {index}" for index in range(1, len(routes) + 1)]
    statuses = route_results or [{} for _ in routes]
    for index, (route, color, label, status) in enumerate(zip(routes, colors, labels, statuses), start=1):
        poses = np.asarray(route, dtype=np.float64).reshape(-1, 4, 4)
        xyz = poses[:, :3, 3]
        accepted = bool(status.get("collision_free", True) and status.get("ik_success", True))
        route_color = color if accepted else "#d62728"
        route_label = label if accepted else f"{label} REJECTED"
        axis.plot(
            xyz[:, 0], xyz[:, 1], xyz[:, 2], color=route_color,
            linewidth=2.5, linestyle="-" if accepted else "--", label=route_label,
        )
        failed = int(status.get("rejection_pose_waypoint", -1))
        if failed >= 0 and len(xyz):
            failed = min(failed, len(xyz) - 1)
            axis.scatter(*xyz[failed], marker="x", s=90, linewidths=2.5, c="#ff0000")
        if show_orientation_axes and orientation_axis_count > 0:
            stride = max(1, len(poses) // max(1, int(orientation_axis_count)))
            for pose in poses[::stride]:
                origin = pose[:3, 3]
                for local_axis, axis_color in enumerate(("red", "green", "blue")):
                    direction = pose[:3, local_axis] * float(orientation_axis_length_m)
                    axis.quiver(*origin, *direction, color=axis_color, linewidth=0.9)
    axis.set_xlabel("x [m]")
    axis.set_ylabel("y [m]")
    axis.set_zlabel("z [m]")
    axis.set_title("SE(3) field rollouts: tool0 position and full XYZ orientation")
    axis.legend(loc="upper right")
    geometry = [points]
    if len(scene_boxes):
        geometry.append(scene_boxes[:, :3])
    if len(support_boxes):
        geometry.append(support_boxes[:, :3])
    geometry.extend(np.asarray(route)[:, :3, 3] for route in routes)
    _equal_axes(axis, np.vstack([item for item in geometry if len(item)]))
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    if not show:
        plt.close(figure)


def main() -> None:
    """Run all offline tests and save their JSON and PNG artifacts."""
    args = build_parser().parse_args()
    if args.no_show:
        import matplotlib
        matplotlib.use("Agg")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results, routes, diagnostics = evaluate_routes(args)
    voxel_map = SparseVoxelMap.load(args.voxel_map)
    report = {
        "checkpoint": str(args.checkpoint.resolve()),
        "voxel_map": str(args.voxel_map.resolve()),
        "route_mode": args.route_mode,
        "ik_backend": args.ik_backend,
        "rollout_candidates": args.rollout_candidates,
        "rollout_direction_noise": args.rollout_direction_noise,
        "rollout_seed": args.rollout_seed,
        "required_clearance_m": args.required_clearance_m,
        "exhaustive_rollouts": args.exhaustive_rollouts,
        "results": results,
    }
    json_path = args.output_dir / "se3_trajectory_report.json"
    image_path = args.output_dir / "se3_trajectory_routes.png"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    _camera, scene_boxes, support_boxes, boxes_frame = _load_scene(args.scene_config)
    if boxes_frame == "world":
        offset = np.asarray(args.world_from_base_xyz, dtype=np.float64)
        scene_boxes[:, :3] -= offset
        support_boxes[:, :3] -= offset
    occupied = voxel_map.occupied_points()
    if len(occupied) > args.max_occupied_points:
        selected = np.linspace(0, len(occupied) - 1, args.max_occupied_points, dtype=int)
        occupied = occupied[selected]
    figure_options = {
        "occupied_point_size": args.occupied_point_size,
        "occupied_alpha": args.occupied_alpha,
        "orientation_axis_length_m": args.orientation_axis_length_m,
        "orientation_axis_count": args.orientation_axis_count,
        "show_orientation_axes": not args.hide_orientation_axes,
    }
    if not args.no_individual_plots:
        for index, route in enumerate(routes, start=1):
            draw_figure(
                args.output_dir / f"se3_goal_{index:02d}_route.png",
                occupied,
                np.asarray([route], dtype=object),
                scene_boxes,
                support_boxes,
                show=not args.no_show,
                route_labels=[f"goal {index}"],
                route_results=[results[index - 1]],
                **figure_options,
            )
            if not bool(results[index - 1]["ik_success"]):
                rejected_q = diagnostics[index - 1].get("rejected_q")
                np.savez_compressed(
                    args.output_dir / f"se3_goal_{index:02d}_ik_states.npz",
                    accepted_joint_path=np.asarray(
                        diagnostics[index - 1]["joint_path"], dtype=np.float64
                    ),
                    rejected_q=np.asarray(
                        np.zeros((0, 6), dtype=np.float64)
                        if rejected_q is None else rejected_q,
                        dtype=np.float64,
                    ).reshape(-1, 6),
                    proposed_poses=np.asarray(route, dtype=np.float64).reshape(-1, 4, 4),
                )
                draw_ik_diagnostic(
                    args.output_dir / f"se3_goal_{index:02d}_ik_diagnostic.png",
                    occupied, np.asarray(route), results[index - 1], diagnostics[index - 1],
                    scene_boxes, support_boxes, UR5Kinematics(),
                    UR5PointCloudCollisionChecker(
                        UR5Kinematics(),
                        voxel_map.occupied_points(),
                        box_obstacles=np.vstack((scene_boxes, support_boxes)),
                        support_box_count=len(support_boxes),
                        attached_spheres_local=wrist_camera_collision_spheres(_camera),
                    ),
                    show=not args.no_show,
                )
    draw_figure(
        image_path, occupied, routes, scene_boxes, support_boxes,
        show=bool(args.show_combined and not args.no_show),
        route_results=results, **figure_options,
    )
    if not args.no_show:
        import matplotlib.pyplot as plt
        plt.show()
        plt.close("all")
    print(json.dumps(report, indent=2))
    print(f"SE3_REPORT {json_path}")
    print(f"SE3_FIGURE {image_path}")


if __name__ == "__main__":
    main()
