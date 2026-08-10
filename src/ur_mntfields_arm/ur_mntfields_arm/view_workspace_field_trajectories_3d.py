"""Visualize workspace-field rollouts before any inverse kinematics is run."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import yaml

from ur_mntfields_arm.ur5_kinematics import UR5Kinematics
from ur_mntfields_arm.voxel_map import SparseVoxelMap
from ur_mntfields_arm.workspace_field_model import WorkspaceFieldModel
from ur_mntfields_arm.workspace_planner import WorkspaceFieldPlanner
from ur_mntfields_arm.workspace_training import (
    denormalize_workspace_xyz,
    normalize_workspace_xyz,
)


DEFAULT_START_Q = np.asarray(
    [0.0, -2.74850, 1.50004, -1.71994, -1.57000, 0.03334], dtype=np.float64
)
DEFAULT_GOALS_Q = np.asarray(
    [
        [0.0, -1.20804, 1.09161, -2.81853, -1.57000, 0.03334],
        [0.0, -0.83967, 1.61948, -4.01894, -1.57000, 0.03334],
        [-0.77152, -0.68967, 1.43704, -3.81446, -1.57000, 0.03334],
    ],
    dtype=np.float64,
)


def _auto_checkpoint(root: Path) -> Path:
    model_dir = root / "model"
    final = model_dir / "weights_final.pt"
    success = model_dir / "weights_success.pt"
    partial = model_dir / "weights_partial.pt"
    if final.exists():
        return final
    if success.exists():
        return success
    # A partial checkpoint is the last trained state and can be newer than the
    # periodic epoch checkpoint.  Prefer it for diagnostics.
    if partial.exists():
        return partial
    epochs = sorted(model_dir.glob("weights_epoch_*.pt"))
    if epochs:
        return epochs[-1]
    raise FileNotFoundError(f"No workspace checkpoint found under {model_dir}")


def _parse_boxes(entries: object) -> np.ndarray:
    boxes = []
    for entry in entries if isinstance(entries, list) else []:
        values = [float(value) for value in entry.split(",")] if isinstance(entry, str) else list(entry)
        if len(values) == 6:
            boxes.append(values)
    return np.asarray(boxes, dtype=np.float64).reshape(-1, 6)


def _load_scene(config_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    params = data["test_trained_field"]["ros__parameters"]
    explorer_params = data.get("arm_mntfields_explorer", {}).get("ros__parameters", {})
    camera_values = params.get("camera_in_tool", explorer_params.get("camera_in_tool"))
    if camera_values is None:
        raise KeyError(f"Neither test_trained_field nor arm_mntfields_explorer defines camera_in_tool in {config_path}")
    camera_in_tool = np.asarray(camera_values, dtype=np.float64).reshape(4, 4)
    scene_boxes = _parse_boxes(params.get("scene_boxes", []))
    support_boxes = _parse_boxes(params.get("support_boxes", []))
    return camera_in_tool, scene_boxes, support_boxes, str(params.get("scene_boxes_frame", "base_link"))


def _load_occupied(root: Path, explicit: Path | None) -> np.ndarray:
    candidates = [explicit] if explicit is not None else [
        root / "model" / "voxel_map_latest.npz",
        root / "model" / "voxel_map_final.npz",
        root / "voxel_map_final.npz",
    ]
    for path in candidates:
        if path is not None and path.exists():
            return SparseVoxelMap.load(path).occupied_points()
    samples = sorted((root / "samples").glob("workspace_step_*.npz"))
    if samples:
        with np.load(samples[-1], allow_pickle=False) as data:
            if "occupied_points" in data:
                return np.asarray(data["occupied_points"], dtype=np.float32).reshape(-1, 3)
    return np.zeros((0, 3), dtype=np.float32)


def _camera_xyz(kinematics: UR5Kinematics, camera_in_tool: np.ndarray, q: np.ndarray) -> np.ndarray:
    # Manipulation rollouts are controlled at tool0. The wrist camera remains
    # collision geometry, but its offset is not used as the planned endpoint.
    return kinematics.fk(q)[:3, 3]


def _draw_box(ax, box: np.ndarray, color: str, alpha: float) -> None:
    center, size = box[:3], box[3:]
    lo, hi = center - 0.5 * size, center + 0.5 * size
    corners = np.asarray(
        [[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
    )
    edges = [(i, j) for i in range(8) for j in range(i + 1, 8) if np.sum(corners[i] != corners[j]) == 1]
    for i, j in edges:
        ax.plot(*corners[[i, j]].T, color=color, alpha=alpha, linewidth=0.8)


def _equal_axes(ax, points: np.ndarray) -> None:
    if not len(points):
        return
    lo, hi = np.min(points, axis=0), np.max(points, axis=0)
    center = 0.5 * (lo + hi)
    radius = max(0.1, 0.53 * float(np.max(hi - lo)))
    ax.set_xlim(center[0] - radius, center[0] + radius)
    ax.set_ylim(center[1] - radius, center[1] + radius)
    ax.set_zlim(center[2] - radius, center[2] + radius)
    ax.set_box_aspect((1, 1, 1))


def _route_summary(item: dict[str, object]) -> str:
    if "unsafe_probability" not in item:
        return f"{item['name']}: REJECT {item['rejection_reason']}"
    unsafe = np.asarray(item["unsafe_probability"])
    speed = np.asarray(item["conservative_speed"])
    support = np.asarray(item["support_distance"])
    state = "PASS" if bool(item["accepted"]) else f"REJECT {item['rejection_reason']}"
    return (
        f"{item['name']}: {state}; points={len(unsafe)} length={float(item['length_m']):.3f}m "
        f"unsafe(max)={float(np.max(unsafe)):.3f} conservative_speed(min)={float(np.min(speed)):.3f} "
        f"support_distance(max)={float(np.max(support)):.3f}"
    )


def _gate_violation(item: dict[str, object], planner: WorkspaceFieldPlanner) -> float:
    if "unsafe_probability" not in item:
        return float("inf")
    unsafe = float(np.max(np.asarray(item["unsafe_probability"])))
    speed = float(np.min(np.asarray(item["conservative_speed"])))
    support = float(np.max(np.asarray(item["support_distance"])))
    coverage_radius = float(planner.field_model.coverage_radius)
    return (
        max(0.0, unsafe - planner.max_unsafe_probability)
        / max(planner.max_unsafe_probability, 1.0e-6)
        + max(0.0, planner.min_conservative_speed - speed)
        / max(planner.min_conservative_speed, 1.0e-6)
        + max(0.0, support - coverage_radius) / max(coverage_radius, 1.0e-6)
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot learned camera-XYZ rollout hypotheses and planner gates before IK."
    )
    parser.add_argument("--root", type=Path, default=Path("online_runs/workspace_scene_v2_010"))
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument(
        "--scene-config", type=Path,
        default=Path("src/ur_mntfields_arm_sim/config/sim_scene.yaml"),
    )
    parser.add_argument("--voxel-map", type=Path, default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--start-q", type=float, nargs=6, default=DEFAULT_START_Q.tolist())
    parser.add_argument("--goals-q", type=float, nargs="+", default=DEFAULT_GOALS_Q.reshape(-1).tolist())
    parser.add_argument("--workspace-step-m", type=float, default=0.02)
    parser.add_argument("--rollout-candidates", type=int, default=32)
    parser.add_argument("--rollout-max-detour-m", type=float, default=0.50)
    parser.add_argument("--min-conservative-speed", type=float, default=0.20)
    parser.add_argument("--max-unsafe-probability", type=float, default=0.10)
    parser.add_argument(
        "--world-from-base-xyz", type=float, nargs=3, default=[0.15, 0.35, 0.50],
        help="Translation of base_link in world; used only to put world-frame boxes in base coordinates.",
    )
    parser.add_argument("--max-occupied-points", type=int, default=12000)
    parser.add_argument("--max-coverage-points", type=int, default=8000)
    parser.add_argument("--mark-all-failures", action="store_true", help="Mark failed samples on every detour, not only on the learned rollout.")
    parser.add_argument("--verbose-routes", action="store_true", help="Print metrics for all rollout candidates.")
    parser.add_argument("--output", type=Path, default=None, help="Optional PNG output path.")
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()

    goals = np.asarray(args.goals_q, dtype=np.float64)
    if goals.size == 0 or goals.size % 6:
        raise ValueError("--goals-q must contain N*6 joint values")
    goals = goals.reshape(-1, 6)
    if len(goals) != 3:
        raise ValueError(f"This diagnostic expects exactly three goals; received {len(goals)}")

    root = args.root.expanduser().resolve()
    checkpoint = args.checkpoint.expanduser().resolve() if args.checkpoint else _auto_checkpoint(root)
    camera_in_tool, scene_boxes, support_boxes, boxes_frame = _load_scene(args.scene_config.expanduser().resolve())
    if boxes_frame == "world":
        offset = np.asarray(args.world_from_base_xyz, dtype=np.float64)
        scene_boxes[:, :3] -= offset
        support_boxes[:, :3] -= offset

    kinematics = UR5Kinematics()
    model = WorkspaceFieldModel(model_dir=str(root / "model"), device=args.device)
    model.load_checkpoint(checkpoint)
    planner = WorkspaceFieldPlanner(
        model, kinematics, camera_in_tool,
        workspace_step_m=args.workspace_step_m,
        rollout_candidate_count=args.rollout_candidates,
        rollout_max_detour_m=args.rollout_max_detour_m,
        min_conservative_speed=args.min_conservative_speed,
        max_unsafe_probability=args.max_unsafe_probability,
    )

    q_sequence = np.vstack((np.asarray(args.start_q, dtype=np.float64), goals))
    camera_sequence = np.asarray([_camera_xyz(kinematics, camera_in_tool, q) for q in q_sequence])
    normalized_sequence = normalize_workspace_xyz(camera_sequence, planner.bounds)
    leg_diagnostics = [
        planner.workspace_rollout_diagnostics(normalized_sequence[index], normalized_sequence[index + 1])
        for index in range(3)
    ]

    print(f"checkpoint={checkpoint} epochs={model.total_epochs_trained}")
    has_unsafe_head = hasattr(model.model.network, "state_geometry")
    print(
        f"bounds={np.round(np.asarray(planner.bounds), 3).tolist()} coverage_radius={model.coverage_radius:.3f} "
        + (
            f"unsafe_gate=<{planner.max_unsafe_probability:.3f} "
            if has_unsafe_head else "unsafe_gate=none "
        )
        + f"time_gradient_speed_gate=>={planner.min_conservative_speed:.3f}"
    )
    for leg_index, items in enumerate(leg_diagnostics, start=1):
        accepted_count = sum(bool(item["accepted"]) for item in items)
        print(
            f"leg {leg_index}: camera_start={np.round(camera_sequence[leg_index - 1], 3).tolist()} "
            f"camera_goal={np.round(camera_sequence[leg_index], 3).tolist()} "
            f"accepted={accepted_count}/{len(items)}"
        )
        print(
            f"  learned_gradient_reached={bool(items[0]['nominal_gradient_reached'])} "
            f"planner_used_direct_fallback={bool(items[0]['used_direct_fallback'])}"
        )
        print("  nominal " + _route_summary(items[0]))
        if args.verbose_routes:
            for item in items[1:]:
                print("  " + _route_summary(item))
        elif not accepted_count:
            closest = min(items[1:], key=lambda item: _gate_violation(item, planner))
            print("  closest detour " + _route_summary(closest))

    # Delay matplotlib import so --help and textual diagnostics remain useful
    # in minimal ROS environments.
    import matplotlib
    if args.no_show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    occupied = _load_occupied(root, args.voxel_map)
    if len(occupied) > args.max_occupied_points:
        occupied = occupied[np.linspace(0, len(occupied) - 1, args.max_occupied_points, dtype=int)]
    coverage = denormalize_workspace_xyz(model.coverage_states, planner.bounds)
    if len(coverage) > args.max_coverage_points:
        coverage = coverage[np.linspace(0, len(coverage) - 1, args.max_coverage_points, dtype=int)]

    fig = plt.figure(figsize=(18, 6.5))
    all_extent_points = [camera_sequence, occupied, coverage]
    for leg_index, items in enumerate(leg_diagnostics, start=1):
        ax = fig.add_subplot(1, 3, leg_index, projection="3d")
        if len(occupied):
            ax.scatter(*occupied.T, s=1.2, c="0.25", alpha=0.18, depthshade=False)
        if len(coverage):
            ax.scatter(*coverage.T, s=0.7, c="#54c6d3", alpha=0.05, depthshade=False)
        for box in scene_boxes:
            _draw_box(ax, box, "black", 0.32)
        for box in support_boxes:
            _draw_box(ax, box, "#8c6d31", 0.25)

        for item in items[1:]:
            route = np.asarray(item["xyz_route"])
            ax.plot(*route.T, color="#19a35b" if item["accepted"] else "#b0b0b0", alpha=0.75 if item["accepted"] else 0.22, linewidth=1.3 if item["accepted"] else 0.7)
        nominal = items[0]
        nominal_route = np.asarray(nominal["xyz_route"])
        learned_route = np.asarray(nominal["learned_gradient_xyz_route"])
        if len(learned_route):
            ax.plot(*learned_route.T, color="#1665d8", linewidth=3.0, label="learned gradient rollout")
        if bool(nominal["used_direct_fallback"]):
            ax.plot(*nominal_route.T, color="#00a6a6", linestyle="--", linewidth=2.4, label="planner direct fallback")

        marked_items = items if args.mark_all_failures else items[:1]
        for item in marked_items:
            route = np.asarray(item["xyz_route"])
            if "unsafe_fail_mask" in item:
                masks = (
                    ("unsafe_fail_mask", "#d62728", "x"),
                    ("speed_fail_mask", "#ff8c00", "^"),
                    ("coverage_fail_mask", "#8e44ad", "s"),
                )
                for mask_name, color, marker in masks:
                    mask = np.asarray(item[mask_name], dtype=bool)
                    if np.any(mask):
                        ax.scatter(*route[mask].T, c=color, marker=marker, s=16, alpha=0.75, depthshade=False)
            else:
                mask = ~np.asarray(item["in_bounds_mask"], dtype=bool)
                if np.any(mask):
                    ax.scatter(*route[mask].T, c="black", marker="x", s=16, alpha=0.7)

        start, goal = camera_sequence[leg_index - 1], camera_sequence[leg_index]
        ax.scatter(*start, c="white", edgecolors="black", marker="o", s=75, depthshade=False)
        ax.scatter(*goal, c="#ffe119", edgecolors="black", marker="*", s=130, depthshade=False)
        accepted_count = sum(bool(item["accepted"]) for item in items)
        nominal_state = "PASS" if nominal["accepted"] else f"REJECT: {str(nominal['rejection_reason']).replace(',', ' + ')}"
        gradient_state = "reached" if nominal["nominal_gradient_reached"] else "did not reach (direct fallback shown)"
        ax.set_title(f"Leg {leg_index}: goal {leg_index}; learned gradient {gradient_state}\nplanner nominal {nominal_state}; accepted {accepted_count}/{len(items)}")
        ax.set_xlabel("base X [m]")
        ax.set_ylabel("base Y [m]")
        ax.set_zlabel("base Z [m]")
        ax.view_init(elev=24, azim=-56)
        _equal_axes(ax, np.concatenate([points for points in all_extent_points if len(points)] + [np.concatenate([np.asarray(item["xyz_route"]) for item in items])]))

    legend = [
        Line2D([0], [0], color="#1665d8", lw=3, label="learned gradient rollout"),
        Line2D([0], [0], color="#00a6a6", lw=2, ls="--", label="planner direct fallback"),
        Line2D([0], [0], color="#19a35b", lw=2, label="accepted heuristic detour"),
        Line2D([0], [0], color="#b0b0b0", lw=1, label="rejected heuristic detour"),
        Line2D([0], [0], color="#ff8c00", marker="^", lw=0, label="time-gradient speed gate"),
        Line2D([0], [0], color="#8e44ad", marker="s", lw=0, label="coverage gate"),
    ]
    if has_unsafe_head:
        legend.insert(
            -2,
            Line2D([0], [0], color="#d62728", marker="x", lw=0, label="unsafe probability gate"),
        )
    fig.legend(handles=legend, loc="lower center", ncol=len(legend), fontsize=8.5)
    fig.suptitle(f"Workspace field rollout before IK — {checkpoint.name} ({model.total_epochs_trained} epochs)")
    fig.tight_layout(rect=(0, 0.08, 1, 0.94))
    if args.output is not None:
        output = args.output.expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=180)
        print(f"saved={output}")
    if not args.no_show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
