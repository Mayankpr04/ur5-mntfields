"""Hybrid camera-workspace field planner with continuous IK conversion."""
from __future__ import annotations

import heapq
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation, Slerp

from ur_mntfields_arm.collision_checker import UR5PointCloudCollisionChecker
from ur_mntfields_arm.ur5_kinematics import UR5Kinematics, look_at_rotation
from ur_mntfields_arm.workspace_field_model import WorkspaceFieldModel
from ur_mntfields_arm.workspace_training import denormalize_workspace_xyz, normalize_workspace_xyz


class WorkspaceFieldPlanner:
    """Plan in camera XYZ, then fail-closed through IK and exact arm checks."""

    def __init__(
        self,
        field_model: WorkspaceFieldModel,
        kinematics: UR5Kinematics,
        camera_in_tool: np.ndarray,
        *,
        roi_focus_xyz: np.ndarray | None = None,
        clearance_margin_m: float = 0.02,
        min_conservative_speed: float = 0.20,
        max_unsafe_probability: float = 0.10,
        workspace_step_m: float = 0.02,
        joint_edge_step_rad: float = 0.03,
        planning_time_limit_s: float = 1.0,
        max_ik_joint_step_rad: float = 0.45,
        rollout_candidate_count: int = 32,
        rollout_ik_candidate_count: int = 12,
        rollout_max_detour_m: float = 0.50,
        rollout_ik_workers: int = 1,
    ):
        if field_model.xyz_bounds is None:
            raise ValueError("WorkspaceFieldModel must have xyz normalization bounds")
        self.field_model = field_model
        self.kinematics = kinematics
        self.camera_in_tool = np.asarray(camera_in_tool, dtype=np.float64).reshape(4, 4)
        lo, hi = field_model.xyz_bounds
        self.roi_focus_xyz = (
            0.5 * (lo + hi) if roi_focus_xyz is None
            else np.asarray(roi_focus_xyz, dtype=np.float64).reshape(3)
        )
        self.clearance_margin_m = max(0.0, float(clearance_margin_m))
        self.min_conservative_speed = float(min_conservative_speed)
        self.max_unsafe_probability = float(max_unsafe_probability)
        self.workspace_step_m = max(0.005, float(workspace_step_m))
        self.joint_edge_step_rad = max(0.005, float(joint_edge_step_rad))
        self.planning_time_limit_s = max(0.05, float(planning_time_limit_s))
        self.max_ik_joint_step_rad = max(0.05, float(max_ik_joint_step_rad))
        self.rollout_candidate_count = max(1, int(rollout_candidate_count))
        self.rollout_ik_candidate_count = max(1, int(rollout_ik_candidate_count))
        self.rollout_max_detour_m = max(self.workspace_step_m, float(rollout_max_detour_m))
        self.rollout_ik_workers = max(1, int(rollout_ik_workers))
        self._coverage_graph_cache: tuple[object, ...] | None = None
        self.last_debug: dict[str, object] = {}

    @property
    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        assert self.field_model.xyz_bounds is not None
        return self.field_model.xyz_bounds

    def _normalized_step(self) -> float:
        lo, hi = self.bounds
        return float(self.workspace_step_m / max(float(np.max(hi - lo)), 1.0e-6))

    def _supported_mask(
        self, normalized_xyz: np.ndarray, goal: np.ndarray | None = None
    ) -> np.ndarray:
        query = np.asarray(normalized_xyz, dtype=np.float32).reshape(-1, 3)
        if goal is None or not hasattr(
            self.field_model, "predict_normalized_pair_speeds"
        ):
            raw, _unused_unsafe, conservative = (
                self.field_model.predict_normalized_state_geometry(query)
            )
        else:
            destination = np.broadcast_to(
                np.asarray(goal, dtype=np.float32).reshape(1, 3), query.shape
            )
            raw = self.field_model.predict_normalized_pair_speeds(query, destination)
            margin = float(self.field_model.calibration_margins.get("global", 0.0))
            conservative = np.clip(raw - margin, 0.0, 1.0)
        accepted = conservative >= self.min_conservative_speed
        if self.field_model.coverage_tree is None or self.field_model.coverage_radius <= 0.0:
            return np.zeros(len(query), dtype=bool)
        distance, _ = self.field_model.coverage_tree.query(query, k=1)
        return accepted & (np.asarray(distance) <= self.field_model.coverage_radius)

    def _edge_supported(self, start: np.ndarray, end: np.ndarray) -> bool:
        distance = float(np.linalg.norm(end - start))
        segments = max(1, int(np.ceil(distance / self._normalized_step())))
        points = np.linspace(start, end, segments + 1, dtype=np.float32)
        return bool(np.all(self._supported_mask(points, goal=end)))

    def _shortcut(self, path: np.ndarray) -> np.ndarray:
        points = np.asarray(path, dtype=np.float32).reshape(-1, 3)
        if len(points) < 3:
            return points
        result = [points[0]]
        index = 0
        while index < len(points) - 1:
            chosen = index + 1
            edge_parts: list[np.ndarray] = []
            edge_slices: list[slice] = []
            candidate_indices = list(range(index + 1, len(points)))
            cursor = 0
            for candidate in candidate_indices:
                distance = float(np.linalg.norm(points[candidate] - points[index]))
                segments = max(1, int(np.ceil(distance / self._normalized_step())))
                edge = np.linspace(
                    points[index], points[candidate], segments + 1, dtype=np.float32
                )
                edge_parts.append(edge)
                edge_slices.append(slice(cursor, cursor + len(edge)))
                cursor += len(edge)
            supported = self._supported_mask(np.concatenate(edge_parts, axis=0))
            valid = [
                candidate for candidate, section in zip(candidate_indices, edge_slices)
                if bool(np.all(supported[section]))
            ]
            if valid:
                chosen = valid[-1]
            result.append(points[chosen])
            index = chosen
        return np.asarray(result, dtype=np.float32)

    def _workspace_rollout_candidates(
        self, start: np.ndarray, goal: np.ndarray
    ) -> list[tuple[str, np.ndarray, float]]:
        """Generate field-guided route hypotheses in camera workspace.

        The travel-time gradient supplies the nominal route.  Smooth lateral
        perturbations of that route provide the alternatives that the former
        single-rollout implementation lacked.  State geometry and replay
        coverage are evaluated for every hypothesis in one batch below.
        """
        diagnostics = self.workspace_rollout_diagnostics(start, goal)
        output = [
            (
                str(item["name"]),
                np.asarray(item["normalized_route"], dtype=np.float32),
                float(item["field_cost"]),
            )
            for item in diagnostics
            if bool(item["accepted"])
        ]
        output.sort(key=lambda item: item[2])
        return output

    def workspace_rollout_diagnostics(
        self, start: np.ndarray, goal: np.ndarray
    ) -> list[dict[str, object]]:
        """Return every pre-IK workspace hypothesis and its exact gate values.

        This is intentionally the same path used by planning, rather than a
        visualization-only approximation.  ``field_rollout`` is the learned
        travel-time gradient path.  The other entries are deterministic
        sinusoidal perturbations used to give IK more route choices.
        """
        start = np.asarray(start, dtype=np.float32).reshape(3)
        goal = np.asarray(goal, dtype=np.float32).reshape(3)
        learned_base = np.asarray(self.field_model.gradient_rollout(
            start, goal, step_size=self._normalized_step(), max_steps=256,
            tol=1.5 * self._normalized_step(),
        ), dtype=np.float32).reshape(-1, 3)
        reached = bool(
            len(learned_base)
            and np.linalg.norm(learned_base[-1] - goal) <= 2.0 * self._normalized_step()
        )
        learned_xyz = denormalize_workspace_xyz(learned_base, self.bounds)
        base = learned_base
        if not reached:
            base = np.asarray([start, goal], dtype=np.float32)
        elif np.linalg.norm(base[-1] - goal) > 1.0e-7:
            base = np.concatenate((base, goal[None, :]), axis=0)

        base_xyz = self._densify_workspace_path(denormalize_workspace_xyz(base, self.bounds))
        candidates_xyz: list[tuple[str, np.ndarray]] = [("field_rollout", base_xyz)]
        delta = base_xyz[-1] - base_xyz[0]
        distance = float(np.linalg.norm(delta))
        if distance > 1.0e-6 and self.rollout_candidate_count > 1:
            tangent = delta / distance
            reference = np.eye(3, dtype=np.float64)[int(np.argmin(np.abs(tangent)))]
            lateral0 = np.cross(tangent, reference)
            lateral0 /= max(float(np.linalg.norm(lateral0)), 1.0e-9)
            lateral1 = np.cross(tangent, lateral0)
            lateral1 /= max(float(np.linalg.norm(lateral1)), 1.0e-9)
            alternatives = self.rollout_candidate_count - 1
            angle_count = max(4, min(8, alternatives))
            radius_count = max(1, int(np.ceil(alternatives / angle_count)))
            min_radius = max(3.0 * self.workspace_step_m, 0.06)
            radii = np.linspace(
                min_radius, self.rollout_max_detour_m, radius_count, dtype=np.float64
            )
            lengths = np.linalg.norm(np.diff(base_xyz, axis=0), axis=1)
            progress = np.concatenate(([0.0], np.cumsum(lengths)))
            progress /= max(float(progress[-1]), 1.0e-9)
            envelope = np.sin(np.pi * progress)[:, None]
            for index in range(alternatives):
                angle = 2.0 * np.pi * float(index % angle_count) / float(angle_count)
                radius = float(radii[min(index // angle_count, len(radii) - 1)])
                lateral = np.cos(angle) * lateral0 + np.sin(angle) * lateral1
                route = base_xyz + radius * envelope * lateral[None, :]
                candidates_xyz.append((f"field_detour_{index + 1}", route))

        lo, hi = self.bounds
        diagnostics: list[dict[str, object]] = []
        names: list[str] = []
        routes: list[np.ndarray] = []
        for name, xyz in candidates_xyz:
            in_bounds_mask = np.all((xyz >= lo[None, :]) & (xyz <= hi[None, :]), axis=1)
            item: dict[str, object] = {
                "name": name,
                "xyz_route": np.asarray(xyz, dtype=np.float32),
                "in_bounds_mask": in_bounds_mask,
                "nominal_gradient_reached": reached,
                "learned_gradient_xyz_route": learned_xyz if name == "field_rollout" else np.zeros((0, 3), dtype=np.float32),
                "used_direct_fallback": bool(name == "field_rollout" and not reached),
                "accepted": False,
                "rejection_reason": "workspace_bounds" if not bool(np.all(in_bounds_mask)) else "",
            }
            diagnostics.append(item)
            if bool(np.all(in_bounds_mask)):
                names.append(name)
                routes.append(normalize_workspace_xyz(xyz, self.bounds))
        if not routes:
            return diagnostics

        parts = np.concatenate(routes, axis=0)
        route_goals = np.concatenate([
            np.broadcast_to(route[-1], route.shape) for route in routes
        ], axis=0)
        if hasattr(self.field_model, "predict_normalized_pair_speeds"):
            raw = self.field_model.predict_normalized_pair_speeds(parts, route_goals)
            margin = float(
                getattr(self.field_model, "calibration_margins", {}).get("global", 0.0)
            )
            conservative = np.clip(raw - margin, 0.0, 1.0).astype(np.float32)
            # Workspace v3 has no independent unsafe classifier. Retain a
            # zero channel for backward-compatible diagnostics.
            unsafe = np.zeros(len(parts), dtype=np.float32)
        else:
            raw, unsafe, conservative = (
                self.field_model.predict_normalized_state_geometry(parts)
            )
        unsafe_allowed = (
            np.ones(len(parts), dtype=bool)
            if hasattr(self.field_model, "predict_normalized_pair_speeds")
            else np.asarray(unsafe < self.max_unsafe_probability)
        )
        has_coverage = (
            self.field_model.coverage_tree is not None
            and self.field_model.coverage_radius > 0.0
        )
        if has_coverage:
            support_distance, _ = self.field_model.coverage_tree.query(parts, k=1)
            support_distance = np.asarray(support_distance, dtype=np.float32)
        else:
            support_distance = np.full(len(parts), np.inf, dtype=np.float32)
        accepted = (
            unsafe_allowed
            & (conservative >= self.min_conservative_speed)
            & (support_distance <= self.field_model.coverage_radius)
        )
        bounded_by_name = {str(item["name"]): item for item in diagnostics}
        cursor = 0
        for name, route in zip(names, routes):
            section = slice(cursor, cursor + len(route))
            cursor += len(route)
            xyz = denormalize_workspace_xyz(route, self.bounds)
            length = float(np.sum(np.linalg.norm(np.diff(xyz, axis=0), axis=1)))
            risk = float(np.mean(1.0 - conservative[section]))
            unsafe_fail = (
                np.zeros(len(route), dtype=bool)
                if hasattr(self.field_model, "predict_normalized_pair_speeds")
                else np.asarray(unsafe[section] >= self.max_unsafe_probability)
            )
            speed_fail = np.asarray(conservative[section] < self.min_conservative_speed)
            coverage_fail = np.asarray(
                support_distance[section] > self.field_model.coverage_radius
            )
            route_accepted = bool(np.all(accepted[section]))
            reasons = []
            if bool(np.any(unsafe_fail)):
                reasons.append("unsafe_probability")
            if bool(np.any(speed_fail)):
                reasons.append("conservative_speed")
            if bool(np.any(coverage_fail)):
                reasons.append("coverage_support")
            item = bounded_by_name[name]
            item.update({
                "normalized_route": route,
                "raw_speed": np.asarray(raw[section], dtype=np.float32),
                "unsafe_probability": np.asarray(unsafe[section], dtype=np.float32),
                "conservative_speed": np.asarray(conservative[section], dtype=np.float32),
                "support_distance": np.asarray(support_distance[section], dtype=np.float32),
                "unsafe_fail_mask": unsafe_fail,
                "speed_fail_mask": speed_fail,
                "coverage_fail_mask": coverage_fail,
                "supported_mask": np.asarray(accepted[section], dtype=bool),
                "accepted": route_accepted,
                "rejection_reason": ",".join(reasons),
                "length_m": length,
                "field_cost": length + 0.25 * risk,
            })
        return diagnostics

    def _select_valid_joint_candidate(
        self,
        candidates: list[tuple[str, np.ndarray, float]],
        q_start: np.ndarray,
        checker: UR5PointCloudCollisionChecker,
        q_goal: np.ndarray | None,
    ) -> tuple[np.ndarray, dict[str, object]]:
        """Lift accepted routes in small ranked batches until one is valid.

        Field cost is only a camera-space ranking. The cheapest few routes can
        all place a wrist or forearm through the cabinet even when later
        accepted routes have valid arm lifts. Treat ``rollout_ik_candidate_count``
        as a maximum search budget rather than a hard first-N decision.
        """
        candidates = candidates[: self.rollout_ik_candidate_count]
        if not candidates:
            return np.zeros((0, 6), dtype=np.float32), {
                "ik_candidates": 0, "ik_solutions": 0, "collision_free_candidates": 0,
            }

        def convert(item: tuple[str, np.ndarray, float]):
            name, route_n, field_cost = item
            xyz = denormalize_workspace_xyz(route_n, self.bounds)
            path, failed = self._convert_ik(xyz, q_start, q_goal=q_goal)
            return name, route_n, field_cost, path, failed

        attempted = solved_count = 0
        batch_size = max(1, min(4, self.rollout_ik_candidate_count))
        for begin in range(0, len(candidates), batch_size):
            group = candidates[begin : begin + batch_size]
            converted = []
            with ThreadPoolExecutor(
                max_workers=max(1, min(self.rollout_ik_workers, len(group)))
            ) as pool:
                converted.extend(pool.map(convert, group))
            attempted += len(group)
            solved = [item for item in converted if len(item[3])]
            solved_count += len(solved)
            if not solved:
                continue

            dense_parts: list[np.ndarray] = []
            dense_slices: list[slice] = []
            cursor = 0
            for _name, _route, _field_cost, path, _failed in solved:
                dense = self._dense_joint_path(path)
                dense_parts.append(dense)
                dense_slices.append(slice(cursor, cursor + len(dense)))
                cursor += len(dense)
            clearance = np.asarray(
                checker.clearance_batch(np.concatenate(dense_parts, axis=0)),
                dtype=np.float32,
            )
            ranked: list[tuple[float, float, str, np.ndarray]] = []
            for item, section in zip(solved, dense_slices):
                name, _route, field_cost, path, _failed = item
                values = clearance[section]
                if not len(values) or not np.all(np.isfinite(values)):
                    continue
                minimum = float(np.min(values))
                if minimum < self.clearance_margin_m:
                    continue
                delta = np.diff(path.astype(np.float64), axis=0)
                joint_length = float(np.sum(np.linalg.norm(delta, axis=1)))
                smoothness = (
                    float(np.sum(np.linalg.norm(np.diff(delta, axis=0), axis=1)))
                    if len(delta) > 1 else 0.0
                )
                score = (
                    joint_length + 0.20 * smoothness
                    + 0.20 * field_cost - 2.0 * minimum
                )
                ranked.append((score, minimum, name, path))
            if ranked:
                ranked.sort(key=lambda item: item[0])
                score, minimum, name, path = ranked[0]
                return path, {
                    "ik_candidates": attempted,
                    "ik_solutions": solved_count,
                    "collision_free_candidates": len(ranked),
                    "selected_route": name,
                    "selected_score": float(score),
                    "min_clearance_m": float(minimum),
                }
        return np.zeros((0, 6), dtype=np.float32), {
            "ik_candidates": attempted,
            "ik_solutions": solved_count,
            "collision_free_candidates": 0,
        }

    def _coverage_astar(
        self, start: np.ndarray, goal: np.ndarray, blocked: set[tuple[int, int, int]]
    ) -> np.ndarray:
        states = np.asarray(self.field_model.coverage_states, dtype=np.float32).reshape(-1, 3)
        if not len(states):
            return np.zeros((0, 3), dtype=np.float32)
        cache_key = (
            id(self.field_model.coverage_states), len(states),
            int(getattr(self.field_model, "total_epochs_trained", 0)),
            float(self.field_model.coverage_radius),
            float(self.min_conservative_speed), float(self.max_unsafe_probability),
        )
        cached = self._coverage_graph_cache
        if cached is None or cached[0] != cache_key:
            safe = states[self._supported_mask(states)]
            if not len(safe):
                return np.zeros((0, 3), dtype=np.float32)
            tree = cKDTree(safe)
            radius = max(
                float(self.field_model.coverage_radius), 2.0 * self._normalized_step()
            )
            k = min(17, len(safe))
            neighbor_distance, neighbor_index = tree.query(
                safe, k=k, distance_upper_bound=radius, workers=-1
            )
            neighbor_distance = np.asarray(neighbor_distance).reshape(len(safe), k)
            neighbor_index = np.asarray(neighbor_index).reshape(len(safe), k)
            self._coverage_graph_cache = (
                cache_key, safe, tree, neighbor_distance, neighbor_index, radius,
            )
        else:
            _key, safe, tree, neighbor_distance, neighbor_index, radius = cached
        # The old exact-cell adjacency required every 8--10 mm normalized
        # grid cell to be populated.  Depth-ray support is dense but not a
        # lattice, so start and goal frequently belonged to the same visible
        # component while grid A* incorrectly reported no route.  A bounded
        # k-NN graph respects the certified coverage radius instead.
        cell_size = max(self._normalized_step(), 0.01)
        blocked_mask = np.zeros(len(safe), dtype=bool)
        if blocked:
            keys = np.floor((safe + 0.5) / cell_size).astype(np.int32)
            blocked_mask = np.asarray([
                tuple(int(v) for v in key) in blocked for key in keys
            ], dtype=bool)
        start_distance, start_index = tree.query(start, k=1)
        goal_distance, goal_index = tree.query(goal, k=1)
        if start_distance > radius or goal_distance > radius:
            return np.zeros((0, 3), dtype=np.float32)
        start_index, goal_index = int(start_index), int(goal_index)
        blocked_mask[start_index] = False
        blocked_mask[goal_index] = False
        frontier: list[tuple[float, float, int]] = [
            (float(np.linalg.norm(safe[start_index] - safe[goal_index])), 0.0, start_index)
        ]
        parent: dict[int, int | None] = {start_index: None}
        cost = {start_index: 0.0}
        while frontier:
            _priority, current_cost, current = heapq.heappop(frontier)
            if current == goal_index:
                route = []
                cursor = current
                while cursor is not None:
                    route.append(safe[cursor])
                    cursor = parent[cursor]
                route.reverse()
                result = self._shortcut(
                    np.asarray([start, *route, goal], dtype=np.float32)
                )
                if all(
                    self._edge_supported(a, b) for a, b in zip(result[:-1], result[1:])
                ):
                    return result
                return np.zeros((0, 3), dtype=np.float32)
            if current_cost > cost.get(current, float("inf")):
                continue
            if blocked_mask[current]:
                continue
            for edge, neighbor in zip(neighbor_distance[current, 1:], neighbor_index[current, 1:]):
                neighbor = int(neighbor)
                if neighbor >= len(safe) or blocked_mask[neighbor] or not np.isfinite(edge):
                    continue
                new_cost = current_cost + float(edge)
                if new_cost >= cost.get(neighbor, float("inf")):
                    continue
                cost[neighbor] = new_cost
                parent[neighbor] = current
                heuristic = float(np.linalg.norm(safe[neighbor] - safe[goal_index]))
                heapq.heappush(frontier, (new_cost + heuristic, new_cost, neighbor))
        return np.zeros((0, 3), dtype=np.float32)

    def _densify_workspace_path(self, path_xyz: np.ndarray) -> np.ndarray:
        output: list[np.ndarray] = []
        for start, end in zip(path_xyz[:-1], path_xyz[1:]):
            segments = max(1, int(np.ceil(np.linalg.norm(end - start) / self.workspace_step_m)))
            edge = np.linspace(start, end, segments + 1, dtype=np.float64)
            output.extend(edge[:-1])
        output.append(np.asarray(path_xyz[-1], dtype=np.float64))
        return np.asarray(output, dtype=np.float64)

    def _camera_pose(self, xyz: np.ndarray, rotation: np.ndarray | None = None) -> np.ndarray:
        pose = np.eye(4, dtype=np.float64)
        pose[:3, :3] = (
            look_at_rotation(
                np.asarray(xyz, dtype=np.float64), self.roi_focus_xyz,
                np.asarray([0.0, 0.0, 1.0], dtype=np.float64),
            )
            if rotation is None else np.asarray(rotation, dtype=np.float64).reshape(3, 3)
        )
        pose[:3, 3] = xyz
        return pose

    def _align_candidate_near_seed(self, candidate: np.ndarray, seed: np.ndarray) -> np.ndarray:
        q = np.asarray(candidate, dtype=np.float64).copy()
        ref = np.asarray(seed, dtype=np.float64).reshape(6)
        if not hasattr(self.kinematics, "joint_min") or not hasattr(self.kinematics, "joint_max"):
            return q
        for joint in range(6):
            options = q[joint] + 2.0 * np.pi * np.arange(-2, 3, dtype=np.float64)
            valid = options[
                (options >= self.kinematics.joint_min[joint])
                & (options <= self.kinematics.joint_max[joint])
            ]
            if len(valid):
                q[joint] = valid[int(np.argmin(np.abs(valid - ref[joint])))]
        return q

    def _ik_candidates(
        self, camera_pose: np.ndarray, seed: np.ndarray, *, enforce_continuity: bool = True
    ) -> list[np.ndarray]:
        tool_pose = self.kinematics.camera_to_tool_pose(camera_pose, self.camera_in_tool)
        candidates: list[np.ndarray] = []
        local = self.kinematics.solve_ik_fast(tool_pose, seed)
        if local is not None:
            candidates.append(self._align_candidate_near_seed(local, seed))
        # Full restarts are bounded and only run when the continuous branch
        # breaks. The result is ordered by distance to preserve continuity.
        if local is None:
            alternate = self.kinematics.solve_ik_full(tool_pose, seed)
            if alternate is not None:
                candidates.append(self._align_candidate_near_seed(alternate, seed))
        if enforce_continuity:
            candidates = [
                q for q in candidates
                if float(np.max(np.abs(q - seed))) <= self.max_ik_joint_step_rad
            ]
        candidates.sort(key=lambda q: float(np.linalg.norm(q - seed)))
        return candidates

    def _camera_pose_sequence(
        self, dense_xyz: np.ndarray, q_start: np.ndarray, q_goal: np.ndarray | None
    ) -> list[np.ndarray]:
        start_pose = self.kinematics.tool_to_camera_pose(
            self.kinematics.fk(q_start), self.camera_in_tool
        )
        if q_goal is not None:
            goal_pose = self.kinematics.tool_to_camera_pose(
                self.kinematics.fk(q_goal), self.camera_in_tool
            )
            goal_rotation = goal_pose[:3, :3]
        else:
            goal_rotation = self._camera_pose(dense_xyz[-1])[:3, :3]
        if len(dense_xyz) == 1:
            fractions = np.zeros((1,), dtype=np.float64)
        else:
            lengths = np.linalg.norm(np.diff(dense_xyz, axis=0), axis=1)
            cumulative = np.concatenate(([0.0], np.cumsum(lengths)))
            fractions = cumulative / max(float(cumulative[-1]), 1.0e-9)
        key_rots = Rotation.from_matrix(np.stack((start_pose[:3, :3], goal_rotation)))
        rotations = Slerp([0.0, 1.0], key_rots)(np.clip(fractions, 0.0, 1.0)).as_matrix()
        return [self._camera_pose(xyz, rot) for xyz, rot in zip(dense_xyz, rotations)]

    def _convert_ik(
        self,
        path_xyz: np.ndarray,
        q_start: np.ndarray,
        q_goal: np.ndarray | None = None,
    ) -> tuple[np.ndarray, int]:
        dense_xyz = self._densify_workspace_path(path_xyz)
        result = [np.asarray(q_start, dtype=np.float64).reshape(6)]
        poses = self._camera_pose_sequence(dense_xyz, result[0], q_goal)
        for index, pose in enumerate(poses[1:], start=1):
            if q_goal is not None and index == len(dense_xyz) - 1:
                exact_goal = self._align_candidate_near_seed(q_goal, result[-1])
                if float(np.max(np.abs(exact_goal - result[-1]))) > self.max_ik_joint_step_rad:
                    return np.zeros((0, 6), dtype=np.float32), index
                result.append(exact_goal)
                continue
            candidates = self._ik_candidates(pose, result[-1])
            if not candidates:
                return np.zeros((0, 6), dtype=np.float32), index
            result.append(candidates[0])
        return np.asarray(result, dtype=np.float32), -1

    def _dense_joint_path(self, path: np.ndarray) -> np.ndarray:
        dense: list[np.ndarray] = []
        for start, end in zip(path[:-1], path[1:]):
            count = max(1, int(np.ceil(np.max(np.abs(end - start)) / self.joint_edge_step_rad)))
            dense.extend(np.linspace(start, end, count + 1, dtype=np.float32)[:-1])
        if len(path):
            dense.append(np.asarray(path[-1], dtype=np.float32))
        return np.asarray(dense, dtype=np.float32).reshape(-1, 6)

    def _validate_joint_path(
        self, path: np.ndarray, checker: UR5PointCloudCollisionChecker
    ) -> tuple[bool, int, float]:
        dense: list[np.ndarray] = []
        segment_for_state: list[int] = []
        for segment, (start, end) in enumerate(zip(path[:-1], path[1:])):
            count = max(1, int(np.ceil(np.max(np.abs(end - start)) / self.joint_edge_step_rad)))
            edge = np.linspace(start, end, count + 1, dtype=np.float32)
            dense.extend(edge[:-1])
            segment_for_state.extend([segment] * (len(edge) - 1))
        dense.append(path[-1])
        segment_for_state.append(max(0, len(path) - 2))
        clearance = np.asarray(checker.clearance_batch(np.asarray(dense, dtype=np.float32)))
        if not len(clearance) or not np.all(np.isfinite(clearance)):
            return False, 0, float("-inf")
        minimum_index = int(np.argmin(clearance))
        return (
            bool(clearance[minimum_index] >= self.clearance_margin_m),
            int(segment_for_state[minimum_index]),
            float(clearance[minimum_index]),
        )

    def plan(
        self, q_start: np.ndarray, goal_xyz: np.ndarray,
        checker: UR5PointCloudCollisionChecker,
        *,
        q_goal: np.ndarray | None = None,
    ) -> np.ndarray:
        started = time.perf_counter()
        deadline = started + self.planning_time_limit_s
        q0 = np.asarray(q_start, dtype=np.float64).reshape(6)
        goal = np.asarray(goal_xyz, dtype=np.float64).reshape(3)
        camera_start = self.kinematics.tool_to_camera_pose(
            self.kinematics.fk(q0), self.camera_in_tool
        )[:3, 3]
        start_n = normalize_workspace_xyz(camera_start, self.bounds)[0]
        goal_n = normalize_workspace_xyz(goal, self.bounds)[0]
        if not np.all(self._supported_mask(np.asarray([start_n, goal_n]))):
            self.last_debug = {"status": "workspace_endpoint_rejected", "plan_ms": (time.perf_counter() - started) * 1e3}
            return np.zeros((0, 6), dtype=np.float32)

        # Fixed-goal tests already provide the exact desired joint state.  If
        # both the learned camera-space edge and the densely checked full-arm
        # joint edge are safe, no IK solve or sampled detour can improve
        # feasibility.  This removes hundreds of redundant nonlinear solves
        # for ordinary same-region motions.
        if q_goal is not None and self._edge_supported(start_n, goal_n):
            direct = np.asarray([q0, np.asarray(q_goal, dtype=np.float64).reshape(6)], dtype=np.float32)
            valid, _failed_segment, direct_clearance = self._validate_joint_path(direct, checker)
            if valid:
                self.last_debug = {
                    "status": "workspace_hybrid_reached",
                    "route_source": "direct_joint_edge",
                    "rollout_candidates_requested": self.rollout_candidate_count,
                    "field_candidates_supported": 1,
                    "joint_waypoints": 2,
                    "ik_candidates": 0,
                    "ik_solutions": 0,
                    "collision_free_candidates": 1,
                    "selected_route": "direct_joint_edge",
                    "min_clearance_m": float(direct_clearance),
                    "plan_ms": (time.perf_counter() - started) * 1.0e3,
                }
                return direct

        candidates = self._workspace_rollout_candidates(start_n, goal_n)
        field_candidate_count = len(candidates)
        # Fill an incomplete field shortlist with environment-derived graph
        # routes.  A single supported camera route can still lift to an arm
        # collision because camera-space geometry does not determine the
        # elbow/forearm realization.  The former ``if not candidates`` gate
        # prevented topology alternatives in exactly that case.
        if len(candidates) < self.rollout_ik_candidate_count and time.perf_counter() < deadline:
            astar = self._coverage_astar(start_n, goal_n, set())
            if len(astar):
                xyz = denormalize_workspace_xyz(astar, self.bounds)
                length = float(np.sum(np.linalg.norm(np.diff(xyz, axis=0), axis=1)))
                signatures = {
                    tuple(np.round(route.reshape(-1), 5)) for _name, route, _cost in candidates
                }
                astar_signature = tuple(np.round(astar.reshape(-1), 5))
                if astar_signature not in signatures:
                    candidates.append(("coverage_astar", astar, length))
                    signatures.add(astar_signature)
                # Produce topology-distinct graph routes by removing selected
                # cells from the shortest path.  These are genuine alternative
                # workspace rollouts, and all are subsequently lifted and
                # exact-checked together.  This matters when the shortest
                # camera route is safe but chooses an IK realization whose
                # elbow or forearm hits the scene.
                internal = astar[1:-1]
                if len(internal):
                    slots = np.unique(np.linspace(
                        0, len(internal) - 1,
                        min(len(internal), self.rollout_ik_candidate_count - 1),
                        dtype=np.int64,
                    ))
                    cell_size = max(self._normalized_step(), 0.01)
                    for slot in slots:
                        if (
                            len(candidates) >= self.rollout_ik_candidate_count
                            or time.perf_counter() >= deadline
                        ):
                            break
                        key = tuple(np.floor(
                            (internal[int(slot)] + 0.5) / cell_size
                        ).astype(int))
                        alternative = self._coverage_astar(start_n, goal_n, {key})
                        if not len(alternative):
                            continue
                        signature = tuple(np.round(alternative.reshape(-1), 5))
                        if signature in signatures:
                            continue
                        signatures.add(signature)
                        alt_xyz = denormalize_workspace_xyz(alternative, self.bounds)
                        alt_length = float(np.sum(np.linalg.norm(
                            np.diff(alt_xyz, axis=0), axis=1
                        )))
                        candidates.append((
                            f"coverage_astar_alt_{len(candidates)}",
                            alternative, alt_length,
                        ))

        joint_path, selection = self._select_valid_joint_candidate(
            candidates, q0, checker, q_goal
        )
        elapsed_ms = (time.perf_counter() - started) * 1.0e3
        if len(joint_path):
            self.last_debug = {
                "status": "workspace_hybrid_reached",
                "route_source": selection.get("selected_route", "field_rollout"),
                "rollout_candidates_requested": self.rollout_candidate_count,
                "field_candidates_supported": field_candidate_count,
                "joint_waypoints": int(len(joint_path)),
                **selection,
                "plan_ms": elapsed_ms,
            }
            return joint_path
        self.last_debug = {
            "status": "workspace_hybrid_failed",
            "rollout_candidates_requested": self.rollout_candidate_count,
            "field_candidates_supported": field_candidate_count,
            **selection,
            "plan_ms": elapsed_ms,
        }
        return np.zeros((0, 6), dtype=np.float32)

    def plan_batch(
        self,
        q_starts: np.ndarray,
        goal_xyz: np.ndarray,
        checker: UR5PointCloudCollisionChecker,
        *,
        max_workers: int = 4,
    ) -> tuple[list[np.ndarray], np.ndarray]:
        """Batch neural rollout, parallel CPU IK, and batch exact validation."""
        started = time.perf_counter()
        starts = np.asarray(q_starts, dtype=np.float64).reshape(-1, 6)
        goals = np.asarray(goal_xyz, dtype=np.float64).reshape(-1, 3)
        count = min(len(starts), len(goals))
        output = [np.zeros((0, 6), dtype=np.float32) for _ in range(count)]
        if count == 0:
            return output, np.zeros((0,), dtype=np.float64)
        camera_start = np.asarray([
            self.kinematics.tool_to_camera_pose(self.kinematics.fk(q), self.camera_in_tool)[:3, 3]
            for q in starts[:count]
        ])
        start_n = normalize_workspace_xyz(camera_start, self.bounds)
        goal_n = normalize_workspace_xyz(goals[:count], self.bounds)
        endpoint_ok = self._supported_mask(np.concatenate((start_n, goal_n), axis=0))
        endpoint_ok = endpoint_ok[:count] & endpoint_ok[count:]
        valid_index = np.flatnonzero(endpoint_ok)
        if not len(valid_index):
            return output, np.full(count, (time.perf_counter() - started) * 1.0e3 / count)

        # Test all direct edges in one state-head/coverage query. Direct routes
        # are preferred; non-direct routes use one vectorized gradient rollout.
        edge_parts: list[np.ndarray] = []
        edge_slices: list[slice] = []
        cursor = 0
        for index in valid_index:
            distance = float(np.linalg.norm(goal_n[index] - start_n[index]))
            segments = max(1, int(np.ceil(distance / self._normalized_step())))
            edge = np.linspace(start_n[index], goal_n[index], segments + 1, dtype=np.float32)
            edge_parts.append(edge)
            edge_slices.append(slice(cursor, cursor + len(edge)))
            cursor += len(edge)
        edge_ok_flat = self._supported_mask(np.concatenate(edge_parts, axis=0))
        direct_ok = np.asarray([np.all(edge_ok_flat[part]) for part in edge_slices], dtype=bool)
        route_n: dict[int, np.ndarray] = {}
        for position, index in enumerate(valid_index):
            if direct_ok[position]:
                route_n[int(index)] = np.asarray([start_n[index], goal_n[index]], dtype=np.float32)
        indirect_index = valid_index[~direct_ok]
        if len(indirect_index):
            rollouts = self.field_model.gradient_rollout_batch(
                start_n[indirect_index], goal_n[indirect_index],
                step_size=self._normalized_step(), max_steps=256,
                tol=1.5 * self._normalized_step(),
            )
            for index, rollout in zip(indirect_index, rollouts):
                if len(rollout) and np.linalg.norm(rollout[-1] - goal_n[index]) <= 2.0 * self._normalized_step():
                    route_n[int(index)] = rollout

        def convert(index: int) -> tuple[int, np.ndarray]:
            xyz = denormalize_workspace_xyz(route_n[index], self.bounds)
            path, _failed = self._convert_ik(xyz, starts[index])
            return index, path

        converted: dict[int, np.ndarray] = {}
        with ThreadPoolExecutor(max_workers=max(1, min(int(max_workers), len(route_n)))) as pool:
            for index, path in pool.map(convert, sorted(route_n)):
                if len(path):
                    converted[index] = path

        dense_parts: list[np.ndarray] = []
        dense_slices: dict[int, slice] = {}
        cursor = 0
        for index, path in converted.items():
            dense = self._dense_joint_path(path)
            dense_parts.append(dense)
            dense_slices[index] = slice(cursor, cursor + len(dense))
            cursor += len(dense)
        if dense_parts:
            clearance = np.asarray(checker.clearance_batch(np.concatenate(dense_parts, axis=0)))
            for index, path in converted.items():
                values = clearance[dense_slices[index]]
                if len(values) and np.all(np.isfinite(values)) and np.min(values) >= self.clearance_margin_m:
                    output[index] = path
        elapsed_each = np.full(count, (time.perf_counter() - started) * 1.0e3 / max(1, count))
        return output, elapsed_each
