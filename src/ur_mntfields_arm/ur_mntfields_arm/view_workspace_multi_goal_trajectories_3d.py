"""Offline 3-D visualization of one workspace field against many joint goals.

No ROS graph, simulator, RViz, anchor planner, or IK conversion is used. The
default mode follows the intended inter-shelf sequence from the startup pose
through each goal consecutively.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from ur_mntfields_arm.ur5_kinematics import UR5Kinematics
from ur_mntfields_arm.view_workspace_field_trajectories_3d import (
    DEFAULT_START_Q,
    _auto_checkpoint,
    _camera_xyz,
    _draw_box,
    _equal_axes,
    _load_occupied,
    _load_scene,
)
from ur_mntfields_arm.workspace_field_model import WorkspaceFieldModel
from ur_mntfields_arm.workspace_planner import WorkspaceFieldPlanner
from ur_mntfields_arm.workspace_training import (
    denormalize_workspace_xyz,
    normalize_workspace_xyz,
)


# Six cabinet-view goals already used by run_planner_baseline.sh.  They are
# deliberately evaluated without the legacy transition anchor.
DEFAULT_SIX_GOALS_Q = np.asarray(
    [
        [0.407674, -0.573785, 1.257008, -3.851825, -1.572289, 0.006915],
        [-0.605580, -0.766260, 1.468910, -3.822720, -1.569990, 0.000000],
        [-0.262560, -1.217050, 0.113680, -2.111690, -1.569990, 0.000000],
        [-0.755570, -1.219830, 0.113680, -2.061690, -1.569990, 0.000000],
        [-0.755570, -1.011230, 0.751790, -2.446700, -1.569990, 0.000000],
        [0.517380, -0.955770, 0.751790, -2.625370, -1.569990, 0.000000],
    ],
    dtype=np.float64,
)


def route_endpoint_pairs(
    start_xyz: np.ndarray, goal_xyz: np.ndarray, mode: str
) -> tuple[np.ndarray, np.ndarray]:
    """Return comparable independent routes or a goal-to-goal sequence."""
    start = np.asarray(start_xyz, dtype=np.float64).reshape(3)
    goals = np.asarray(goal_xyz, dtype=np.float64).reshape(-1, 3)
    if mode == "independent":
        return np.broadcast_to(start, goals.shape).copy(), goals.copy()
    if mode == "sequence":
        sources = np.vstack((start, goals[:-1])) if len(goals) else np.zeros((0, 3))
        return sources, goals.copy()
    raise ValueError(f"Unsupported route mode {mode!r}")


def _camera_box_clearance(
    points: np.ndarray, boxes: np.ndarray, camera_radius_m: float
) -> float:
    xyz = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    obstacles = np.asarray(boxes, dtype=np.float64).reshape(-1, 6)
    if not len(xyz) or not len(obstacles):
        return float("inf")
    delta = (
        np.abs(xyz[:, None, :] - obstacles[None, :, :3])
        - 0.5 * obstacles[None, :, 3:]
    )
    signed = np.linalg.norm(np.maximum(delta, 0.0), axis=2) + np.minimum(
        np.max(delta, axis=2), 0.0
    )
    return float(np.min(signed) - float(camera_radius_m))


def _metric(item: dict[str, object], scene_boxes: np.ndarray) -> dict[str, object]:
    learned = np.asarray(item["learned_gradient_xyz_route"], dtype=np.float32).reshape(-1, 3)
    route = np.asarray(item["xyz_route"], dtype=np.float32).reshape(-1, 3)
    evaluated = learned if len(learned) else route
    speed = np.asarray(item.get("conservative_speed", []), dtype=np.float32)
    support = np.asarray(item.get("support_distance", []), dtype=np.float32)
    length = (
        float(np.sum(np.linalg.norm(np.diff(evaluated, axis=0), axis=1)))
        if len(evaluated) > 1 else 0.0
    )
    return {
        "gradient_reached": bool(item["nominal_gradient_reached"]),
        "nominal_accepted": bool(item["accepted"]),
        "used_direct_fallback": bool(item["used_direct_fallback"]),
        "rejection_reason": str(item["rejection_reason"]),
        "learned_points": int(len(learned)),
        "learned_length_m": length,
        "minimum_time_gradient_speed": (
            float(np.min(speed)) if len(speed) else None
        ),
        "maximum_coverage_distance": (
            float(np.max(support)) if len(support) else None
        ),
        "minimum_camera_box_clearance_m": _camera_box_clearance(
            evaluated, scene_boxes, camera_radius_m=0.03
        ),
    }


def _shape_metrics(path_xyz: np.ndarray) -> dict[str, float]:
    points = np.asarray(path_xyz, dtype=np.float64).reshape(-1, 3)
    edges = np.diff(points, axis=0)
    lengths = np.linalg.norm(edges, axis=1)
    valid = lengths > 1.0e-9
    directions = edges[valid] / lengths[valid, None]
    if len(directions) > 1:
        turning = np.arccos(np.clip(
            np.sum(directions[:-1] * directions[1:], axis=1),
            -1.0, 1.0,
        ))
    else:
        turning = np.zeros((0,), dtype=np.float64)
    return {
        "points": int(len(points)),
        "length_m": float(np.sum(lengths)),
        "total_turning_rad": float(np.sum(turning)),
        "maximum_turn_rad": (
            float(np.max(turning)) if len(turning) else 0.0
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Plot raw workspace-field rollouts for 5–6 goals without ROS, "
            "Gazebo, RViz, anchors, or IK."
        )
    )
    parser.add_argument(
        "--root", type=Path, default=Path("online_runs/workspace_scene_v4_001")
    )
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument(
        "--scene-config",
        type=Path,
        default=Path("src/ur_mntfields_arm_sim/config/sim_scene.yaml"),
    )
    parser.add_argument("--voxel-map", type=Path, default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--start-q", type=float, nargs=6, default=DEFAULT_START_Q.tolist())
    parser.add_argument(
        "--goals-q",
        type=float,
        nargs="+",
        default=DEFAULT_SIX_GOALS_Q.reshape(-1).tolist(),
        help="Flat N×6 joint-goal list. Defaults to the existing six-goal cabinet set.",
    )
    parser.add_argument(
        "--route-mode",
        choices=("independent", "sequence"),
        default="sequence",
        help="Sequence connects consecutive goals; independent compares every goal from startup.",
    )
    parser.add_argument("--workspace-step-m", type=float, default=0.02)
    parser.add_argument("--rollout-candidates", type=int, default=32)
    parser.add_argument("--rollout-max-detour-m", type=float, default=0.50)
    parser.add_argument("--min-conservative-speed", type=float, default=0.20)
    parser.add_argument("--max-unsafe-probability", type=float, default=0.10)
    parser.add_argument(
        "--world-from-base-xyz", type=float, nargs=3, default=[0.15, 0.35, 0.50]
    )
    parser.add_argument("--show-detours", action="store_true")
    parser.add_argument(
        "--show-rollout-processing", action="store_true",
        help=(
            "Overlay raw field points, uniform arc-length resampling, and "
            "diagnostic-only smoothing. Planner behavior is unchanged."
        ),
    )
    parser.add_argument("--smoothing-passes", type=int, default=6)
    parser.add_argument("--smoothing-alpha", type=float, default=0.55)
    parser.add_argument("--max-occupied-points", type=int, default=12000)
    parser.add_argument("--max-coverage-points", type=int, default=8000)
    parser.add_argument("--metrics-json", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=Path("workspace_multi_goal_rollouts.png"))
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()

    goals_q = np.asarray(args.goals_q, dtype=np.float64)
    if not goals_q.size or goals_q.size % 6:
        raise ValueError("--goals-q must contain N*6 joint values")
    goals_q = goals_q.reshape(-1, 6)
    if len(goals_q) > 12:
        raise ValueError("At most 12 goals may be plotted in one figure")

    root = args.root.expanduser().resolve()
    checkpoint = (
        args.checkpoint.expanduser().resolve()
        if args.checkpoint else _auto_checkpoint(root)
    )
    camera_in_tool, scene_boxes, support_boxes, boxes_frame = _load_scene(
        args.scene_config.expanduser().resolve()
    )
    if boxes_frame == "world":
        offset = np.asarray(args.world_from_base_xyz, dtype=np.float64)
        scene_boxes[:, :3] -= offset
        support_boxes[:, :3] -= offset

    kinematics = UR5Kinematics()
    model = WorkspaceFieldModel(str(root / "model"), device=args.device)
    model.load_checkpoint(checkpoint)
    planner = WorkspaceFieldPlanner(
        model,
        kinematics,
        camera_in_tool,
        workspace_step_m=args.workspace_step_m,
        rollout_candidate_count=args.rollout_candidates,
        rollout_max_detour_m=args.rollout_max_detour_m,
        min_conservative_speed=args.min_conservative_speed,
        max_unsafe_probability=args.max_unsafe_probability,
    )

    start_xyz = _camera_xyz(
        kinematics, camera_in_tool, np.asarray(args.start_q, dtype=np.float64)
    )
    goals_xyz = np.asarray([
        _camera_xyz(kinematics, camera_in_tool, q) for q in goals_q
    ])
    sources_xyz, destinations_xyz = route_endpoint_pairs(
        start_xyz, goals_xyz, args.route_mode
    )
    sources_n = normalize_workspace_xyz(sources_xyz, planner.bounds)
    destinations_n = normalize_workspace_xyz(destinations_xyz, planner.bounds)
    diagnostics = [
        planner.workspace_rollout_diagnostics(source, destination)
        for source, destination in zip(sources_n, destinations_n)
    ]

    metrics: list[dict[str, object]] = []
    print(
        f"checkpoint={checkpoint} epochs={model.total_epochs_trained} "
        f"goals={len(goals_q)} mode={args.route_mode} anchors=disabled"
    )
    for index, (source, destination, items) in enumerate(
        zip(sources_xyz, destinations_xyz, diagnostics), start=1
    ):
        metric = _metric(items[0], scene_boxes)
        metric.update({
            "goal_index": index,
            "source_xyz": source.tolist(),
            "goal_xyz": destination.tolist(),
            "accepted_hypotheses": int(sum(bool(item["accepted"]) for item in items)),
            "hypotheses": int(len(items)),
        })
        raw = np.asarray(
            items[0]["learned_gradient_xyz_route"], dtype=np.float64
        ).reshape(-1, 3)
        if len(raw):
            shortcut_n = planner._shortcut(
                normalize_workspace_xyz(raw, planner.bounds)
            )
            shortcut = denormalize_workspace_xyz(
                shortcut_n, planner.bounds
            )
            smoothed = planner._smooth_workspace_path(
                shortcut,
                passes=args.smoothing_passes,
                alpha=args.smoothing_alpha,
            )
            metric.update({
                "raw_shape": _shape_metrics(raw),
                "supported_shortcut_shape": _shape_metrics(shortcut),
                "smoothed_shape": _shape_metrics(smoothed),
            })
        metrics.append(metric)
        print(
            f"goal={index} reached={metric['gradient_reached']} "
            f"pass={metric['nominal_accepted']} "
            f"fallback={metric['used_direct_fallback']} "
            f"length_m={metric['learned_length_m']:.3f} "
            f"min_speed={metric['minimum_time_gradient_speed']} "
            f"camera_clearance_m={metric['minimum_camera_box_clearance_m']:.3f} "
            f"accepted={metric['accepted_hypotheses']}/{metric['hypotheses']}"
        )
        if args.show_rollout_processing and "raw_shape" in metric:
            print(
                "  rollout_shape "
                f"raw_turn={metric['raw_shape']['total_turning_rad']:.2f} "
                f"shortcut_turn={metric['supported_shortcut_shape']['total_turning_rad']:.2f} "
                f"smoothed_turn={metric['smoothed_shape']['total_turning_rad']:.2f}"
            )

    if args.metrics_json is not None:
        target = args.metrics_json.expanduser().resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps({
            "checkpoint": str(checkpoint),
            "epochs": int(model.total_epochs_trained),
            "route_mode": args.route_mode,
            "anchors_enabled": False,
            "goals": metrics,
        }, indent=2), encoding="utf-8")
        print(f"metrics={target}")

    import matplotlib
    if args.no_show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    occupied = _load_occupied(root, args.voxel_map)
    if len(occupied) > args.max_occupied_points:
        occupied = occupied[
            np.linspace(0, len(occupied) - 1, args.max_occupied_points, dtype=int)
        ]
    coverage = denormalize_workspace_xyz(model.coverage_states, planner.bounds)
    if len(coverage) > args.max_coverage_points:
        coverage = coverage[
            np.linspace(0, len(coverage) - 1, args.max_coverage_points, dtype=int)
        ]

    columns = min(3, max(1, len(goals_q)))
    rows = int(math.ceil(len(goals_q) / columns))
    fig = plt.figure(figsize=(6.1 * columns, 5.7 * rows))
    all_boxes = (
        np.concatenate((scene_boxes, support_boxes), axis=0)
        if len(scene_boxes) and len(support_boxes)
        else scene_boxes if len(scene_boxes) else support_boxes
    )
    for index, (source, destination, items, metric) in enumerate(
        zip(sources_xyz, destinations_xyz, diagnostics, metrics), start=1
    ):
        ax = fig.add_subplot(rows, columns, index, projection="3d")
        if len(occupied):
            ax.scatter(*occupied.T, s=1.0, c="0.25", alpha=0.16, depthshade=False)
        if len(coverage):
            ax.scatter(*coverage.T, s=0.6, c="#54c6d3", alpha=0.04, depthshade=False)
        for box in scene_boxes:
            _draw_box(ax, box, "black", 0.32)
        for box in support_boxes:
            _draw_box(ax, box, "#8c6d31", 0.24)

        if args.show_detours:
            for item in items[1:]:
                route = np.asarray(item["xyz_route"])
                ax.plot(
                    *route.T,
                    color="#19a35b" if item["accepted"] else "#b0b0b0",
                    alpha=0.55 if item["accepted"] else 0.15,
                    linewidth=1.0 if item["accepted"] else 0.6,
                )
        nominal = items[0]
        learned = np.asarray(nominal["learned_gradient_xyz_route"])
        if len(learned):
            ax.plot(
                *learned.T, color="#1665d8",
                linewidth=2.6 if args.show_rollout_processing else 3.0,
            )
            if args.show_rollout_processing:
                shortcut_n = planner._shortcut(
                    normalize_workspace_xyz(learned, planner.bounds)
                )
                shortcut = denormalize_workspace_xyz(
                    shortcut_n, planner.bounds
                )
                smoothed = planner._smooth_workspace_path(
                    shortcut,
                    passes=args.smoothing_passes,
                    alpha=args.smoothing_alpha,
                )
                ax.plot(
                    *shortcut.T, color="#00a6a6",
                    linestyle="--", linewidth=1.3, alpha=0.85,
                )
                ax.plot(
                    *smoothed.T, color="#d336b3",
                    linewidth=2.6, alpha=0.95,
                )
        if bool(nominal["used_direct_fallback"]):
            fallback = np.asarray(nominal["xyz_route"])
            ax.plot(*fallback.T, color="#00a6a6", linestyle="--", linewidth=2.0)
        if "speed_fail_mask" in nominal:
            fallback_route = np.asarray(nominal["xyz_route"])
            speed_fail = np.asarray(nominal["speed_fail_mask"], dtype=bool)
            coverage_fail = np.asarray(nominal["coverage_fail_mask"], dtype=bool)
            if np.any(speed_fail):
                ax.scatter(
                    *fallback_route[speed_fail].T, c="#ff8c00", marker="^",
                    s=18, depthshade=False,
                )
            if np.any(coverage_fail):
                ax.scatter(
                    *fallback_route[coverage_fail].T, c="#8e44ad", marker="s",
                    s=18, depthshade=False,
                )

        ax.scatter(*source, c="white", edgecolors="black", s=70, depthshade=False)
        ax.scatter(
            *destination, c="#ffe119", edgecolors="black", marker="*", s=125,
            depthshade=False,
        )
        state = "PASS" if metric["nominal_accepted"] else (
            f"REJECT: {metric['rejection_reason'] or 'gradient did not reach'}"
        )
        ax.set_title(
            f"Goal {index}: {state}; reached={metric['gradient_reached']}\n"
            f"L={metric['learned_length_m']:.2f} m, "
            f"clearance={metric['minimum_camera_box_clearance_m']:.3f} m"
        )
        ax.set_xlabel("base X [m]")
        ax.set_ylabel("base Y [m]")
        ax.set_zlabel("base Z [m]")
        ax.view_init(elev=24, azim=-56)
        extent = [sources_xyz, destinations_xyz, occupied, coverage]
        if len(all_boxes):
            extent.append(all_boxes[:, :3])
        extent.append(
            np.concatenate([
                np.asarray(item["xyz_route"]).reshape(-1, 3) for item in items
            ])
        )
        _equal_axes(ax, np.concatenate([part for part in extent if len(part)]))

    legend = [
        Line2D([0], [0], color="#1665d8", lw=3, label="raw learned bidirectional rollout"),
        Line2D([0], [0], color="#ff8c00", marker="^", lw=0, label="speed-gate failure"),
        Line2D([0], [0], color="#8e44ad", marker="s", lw=0, label="coverage failure"),
    ]
    if args.show_rollout_processing:
        legend.extend((
            Line2D([0], [0], color="#00a6a6", lw=1.5, ls="--", label="field-supported shortcut"),
            Line2D([0], [0], color="#d336b3", lw=2.5, label="shortcut + smoothing preview"),
        ))
    else:
        legend.append(
            Line2D([0], [0], color="#00a6a6", lw=2, ls="--", label="direct fallback")
        )
    if args.show_detours:
        legend.extend((
            Line2D([0], [0], color="#19a35b", lw=1, label="accepted heuristic detour"),
            Line2D([0], [0], color="#b0b0b0", lw=1, label="rejected heuristic detour"),
        ))
    fig.legend(handles=legend, loc="lower center", ncol=len(legend), fontsize=8.5)
    fig.suptitle(
        f"Anchor-free workspace field — {checkpoint.name} "
        f"({model.total_epochs_trained} epochs, {args.route_mode})"
        + (
            " — smoothing preview only"
            if args.show_rollout_processing else ""
        )
    )
    fig.tight_layout(rect=(0, 0.055, 1, 0.96))
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    print(f"saved={output}")
    if not args.no_show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
