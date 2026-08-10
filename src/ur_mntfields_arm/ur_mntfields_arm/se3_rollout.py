"""Roll out a trained pose field on SE(3) and lift poses through sequential IK."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from ur_mntfields_arm.se3_representation import (
    features_to_pose,
    normalize_pose_features,
    pose_to_features,
    rotation_to_6d,
    so3_exp,
)
from ur_mntfields_arm.ur5_kinematics import UR5Kinematics, pose_error


@dataclass
class SE3RolloutResult:
    """Hold one raw pose rollout and its convergence diagnostics."""

    poses: np.ndarray
    reached: bool
    steps: int
    final_position_error_m: float
    final_rotation_error_rad: float
    failure_reason: str = ""


@dataclass
class SE3RoutePlan:
    """Hold the best rollout, its IK lift, and candidate diagnostics."""

    rollout: SE3RolloutResult
    joint_path: np.ndarray
    failed_waypoint: int
    ik_trace: dict[str, object]
    candidate_index: int
    candidates_tested: int
    safe_candidates: int


def rotation_distance(first: np.ndarray, second: np.ndarray) -> float:
    """Return the geodesic SO(3) distance between two orientations."""
    cosine = 0.5 * (float(np.trace(first.T @ second)) - 1.0)
    return float(np.arccos(np.clip(cosine, -1.0, 1.0)))


def pose_matrix(position: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    """Combine position and orientation into a homogeneous transform."""
    pose = np.eye(4, dtype=np.float64)
    pose[:3, :3] = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
    pose[:3, 3] = np.asarray(position, dtype=np.float64).reshape(3)
    return pose


def orientation_feature_jacobian(rotation: np.ndarray, epsilon: float = 1.0e-5) -> np.ndarray:
    """Differentiate normalized 6D rotation features by a local rotation."""
    matrix = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
    base = 0.5 * rotation_to_6d(matrix).astype(np.float64)
    jacobian = np.empty((6, 3), dtype=np.float64)
    for axis in range(3):
        delta = np.zeros(3, dtype=np.float64)
        delta[axis] = epsilon
        jacobian[:, axis] = (
            0.5 * rotation_to_6d(matrix @ so3_exp(delta)) - base
        ) / epsilon
    return jacobian


def feature_gradient_to_twist(
    gradient: np.ndarray,
    rotation: np.ndarray,
    bounds: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Project an ambient 9D network gradient into an SE(3) tangent direction."""
    value = np.asarray(gradient, dtype=np.float64).reshape(9)
    span = np.diff(np.asarray(bounds, dtype=np.float64).reshape(2, 3), axis=0)[0]
    translation = value[:3] / span.clip(1.0e-6)
    angular = orientation_feature_jacobian(rotation).T @ value[3:]
    translation /= max(float(np.linalg.norm(translation)), 1.0e-12)
    angular /= max(float(np.linalg.norm(angular)), 1.0e-12)
    return translation, angular


def rollout_se3_field(
    field,
    start_pose: np.ndarray,
    goal_pose: np.ndarray,
    translation_step_m: float = 0.015,
    rotation_step_rad: float = np.deg2rad(3.0),
    max_steps: int = 160,
    position_tolerance_m: float = 0.03,
    rotation_tolerance_rad: float = np.deg2rad(10.0),
    direction_noise: float = 0.0,
    random_seed: int | None = None,
) -> SE3RolloutResult:
    """Integrate field gradients with optional smooth tangent exploration."""
    start = np.asarray(start_pose, dtype=np.float64).reshape(4, 4)
    goal = np.asarray(goal_pose, dtype=np.float64).reshape(4, 4)
    positions = [start[:3, 3].copy(), goal[:3, 3].copy()]
    rotations = [start[:3, :3].copy(), goal[:3, :3].copy()]
    forward = [start.copy()]
    reverse = [goal.copy()]
    reached = False
    failure = "maximum_steps"
    generator = np.random.default_rng(random_seed)
    linear_noise = np.zeros((2, 3), dtype=np.float64)
    angular_noise = np.zeros((2, 3), dtype=np.float64)
    for step in range(max(1, int(max_steps))):
        features = np.stack(
            [pose_to_features(position, rotation) for position, rotation in zip(positions, rotations)]
        )
        normalized = normalize_pose_features(features, field.bounds)
        pair = torch.from_numpy(normalized.reshape(1, 18)).to(field.model.device)
        gradient = field.model.function.Gradient(pair).detach().cpu().numpy().reshape(2, 9)
        if not np.all(np.isfinite(gradient)):
            failure = "nonfinite_gradient"
            break
        for endpoint in range(2):
            linear, angular = feature_gradient_to_twist(
                gradient[endpoint], rotations[endpoint], field.bounds
            )
            if direction_noise > 0.0:
                linear_noise[endpoint] = (
                    0.82 * linear_noise[endpoint] + 0.18 * generator.normal(size=3)
                )
                angular_noise[endpoint] = (
                    0.82 * angular_noise[endpoint] + 0.18 * generator.normal(size=3)
                )
                linear = linear + float(direction_noise) * linear_noise[endpoint]
                angular = angular + float(direction_noise) * angular_noise[endpoint]
                linear /= max(float(np.linalg.norm(linear)), 1.0e-12)
                angular /= max(float(np.linalg.norm(angular)), 1.0e-12)
            positions[endpoint] = positions[endpoint] + float(translation_step_m) * linear
            rotations[endpoint] = rotations[endpoint] @ so3_exp(float(rotation_step_rad) * angular)
        forward.append(pose_matrix(positions[0], rotations[0]))
        reverse.append(pose_matrix(positions[1], rotations[1]))
        position_error = float(np.linalg.norm(positions[0] - positions[1]))
        rotation_error = rotation_distance(rotations[0], rotations[1])
        if position_error <= position_tolerance_m and rotation_error <= rotation_tolerance_rad:
            reached = True
            failure = ""
            break
    poses = np.asarray(forward + list(reversed(reverse)), dtype=np.float64)
    return SE3RolloutResult(
        poses=poses,
        reached=reached,
        steps=len(forward) - 1,
        final_position_error_m=float(np.linalg.norm(positions[0] - positions[1])),
        final_rotation_error_rad=rotation_distance(rotations[0], rotations[1]),
        failure_reason=failure,
    )


def plan_se3_route_candidates(
    field,
    start_pose: np.ndarray,
    goal_pose: np.ndarray,
    start_q: np.ndarray,
    kinematics: UR5Kinematics,
    checker,
    *,
    candidate_count: int = 24,
    direction_noise: float = 0.70,
    random_seed: int = 41,
    clearance_margin_m: float = 0.0,
    ik_backend: str = "beam",
    stop_on_first_safe: bool = True,
    **rollout_options,
) -> SE3RoutePlan:
    """Try the nominal rollout first and stop at the first safe IK lift."""
    attempts: list[tuple[tuple[float, ...], int, SE3RolloutResult, np.ndarray, int, dict]] = []
    safe_count = 0
    for index in range(max(1, int(candidate_count))):
        noise = 0.0 if index == 0 else float(direction_noise)
        rollout = rollout_se3_field(
            field, start_pose, goal_pose,
            direction_noise=noise,
            random_seed=int(random_seed) + index,
            **rollout_options,
        )
        if ik_backend == "differential":
            joint_path, failed, trace = lift_pose_path_differential_ik(
                rollout.poses, start_q, kinematics, checker,
                clearance_margin_m=clearance_margin_m,
            )
        elif ik_backend == "beam":
            joint_path, failed, trace = lift_pose_path_collision_aware(
                rollout.poses, start_q, kinematics, checker,
                clearance_margin_m=clearance_margin_m,
            )
        else:
            raise ValueError(f"Unsupported IK backend: {ik_backend}")
        complete = bool(rollout.reached and failed < 0)
        safe_count += int(complete)
        progress = len(joint_path) / max(1, len(rollout.poses))
        clearance = float(trace.get("minimum_tested_clearance_m", float("-inf")))
        path_length = (
            float(np.sum(np.linalg.norm(np.diff(joint_path, axis=0), axis=1)))
            if len(joint_path) > 1 else float("inf")
        )
        rank = (
            0.0 if complete else 1.0,
            0.0 if rollout.reached else 1.0,
            -progress,
            path_length,
            -clearance,
            rollout.final_position_error_m,
            rollout.final_rotation_error_rad,
        )
        attempts.append((rank, index, rollout, joint_path, failed, trace))
        if complete and bool(stop_on_first_safe):
            break
    _rank, index, rollout, joint_path, failed, trace = min(attempts, key=lambda item: item[0])
    trace = dict(trace)
    trace["rollout_candidate_index"] = index
    trace["rollout_candidates_tested"] = len(attempts)
    trace["safe_rollout_candidates"] = safe_count
    return SE3RoutePlan(
        rollout, joint_path, failed, trace, index, len(attempts), safe_count
    )


def lift_pose_path_differential_ik(
    poses: np.ndarray,
    start_q: np.ndarray,
    kinematics: UR5Kinematics,
    checker,
    *,
    damping: float = 0.04,
    maximum_joint_step_rad: float = 0.04,
    maximum_iterations: int = 80,
    position_tolerance_m: float = 0.004,
    rotation_tolerance_rad: float = 0.04,
    clearance_margin_m: float = 0.0,
    clearance_influence_m: float = 0.04,
    avoidance_gain: float = 0.08,
) -> tuple[np.ndarray, int, dict[str, float | int | str]]:
    """Track a Cartesian path with damped differential IK and clearance bias."""
    path = np.asarray(poses, dtype=np.float64).reshape(-1, 4, 4)
    q = kinematics.clamp(np.asarray(start_q, dtype=np.float64).reshape(6))
    solutions = [q.copy()]
    iterations = 0
    collision_rejections = 0
    minimum_clearance = float("inf")
    for waypoint, desired in enumerate(path[1:], start=1):
        converged = False
        for _ in range(max(1, int(maximum_iterations))):
            iterations += 1
            error = pose_error(kinematics.fk(q), desired)
            if (
                float(np.linalg.norm(error[:3])) <= float(position_tolerance_m)
                and float(np.linalg.norm(error[3:])) <= float(rotation_tolerance_rad)
            ):
                converged = True
                break
            jacobian = kinematics.geometric_jacobian(q)
            regularizer = float(damping) ** 2 * np.eye(6, dtype=np.float64)
            inverse = jacobian.T @ np.linalg.solve(
                jacobian @ jacobian.T + regularizer, np.eye(6, dtype=np.float64)
            )
            task_step = inverse @ error
            clearance, normal = checker.clearance_and_normal_batch(q[None, :])
            current_clearance = float(clearance[0]) if len(clearance) else float("-inf")
            minimum_clearance = min(minimum_clearance, current_clearance)
            proximity = np.clip(
                (float(clearance_influence_m) - current_clearance)
                / max(1.0e-6, float(clearance_influence_m)),
                0.0,
                1.0,
            )
            nullspace = np.eye(6, dtype=np.float64) - inverse @ jacobian
            avoidance = float(avoidance_gain) * proximity * (nullspace @ normal[0])
            step = task_step + avoidance
            scale = max(1.0, float(np.max(np.abs(step))) / float(maximum_joint_step_rad))
            step = step / scale
            accepted = False
            for fraction in (1.0, 0.5, 0.25, 0.125):
                candidate = kinematics.clamp(q + fraction * step)
                candidate_clearance = checker.clearance_batch(candidate[None, :])
                if len(candidate_clearance) and float(candidate_clearance[0]) >= float(clearance_margin_m):
                    q = candidate
                    minimum_clearance = min(minimum_clearance, float(candidate_clearance[0]))
                    accepted = True
                    break
            if not accepted:
                collision_rejections += 1
                return np.asarray(solutions), waypoint, {
                    "failure_reason": "differential_step_in_collision",
                    "ik_candidates_generated": iterations,
                    "collision_pruned_branches": collision_rejections,
                    "continuity_pruned_branches": 0,
                    "minimum_tested_clearance_m": minimum_clearance,
                    "surviving_branches": 1,
                }
        if not converged:
            return np.asarray(solutions), waypoint, {
                "failure_reason": "differential_ik_not_converged",
                "ik_candidates_generated": iterations,
                "collision_pruned_branches": collision_rejections,
                "continuity_pruned_branches": 0,
                "minimum_tested_clearance_m": minimum_clearance,
                "surviving_branches": 1,
            }
        solutions.append(q.copy())
    return np.asarray(solutions), -1, {
        "failure_reason": "",
        "ik_candidates_generated": iterations,
        "collision_pruned_branches": collision_rejections,
        "continuity_pruned_branches": 0,
        "minimum_tested_clearance_m": minimum_clearance,
        "surviving_branches": 1,
    }


def lift_pose_path_with_ik(
    poses: np.ndarray,
    start_q: np.ndarray,
    kinematics: UR5Kinematics,
) -> tuple[np.ndarray, int]:
    """Lift pose waypoints through IK using each prior solution as the seed."""
    path = np.asarray(poses, dtype=np.float64).reshape(-1, 4, 4)
    solutions = [np.asarray(start_q, dtype=np.float64).reshape(6)]
    for index, pose in enumerate(path[1:], start=1):
        solution = kinematics.solve_ik_fast(pose, solutions[-1])
        if solution is None:
            return np.asarray(solutions), index
        solutions.append(solution)
    return np.asarray(solutions), -1


def lift_pose_path_collision_aware(
    poses: np.ndarray,
    start_q: np.ndarray,
    kinematics: UR5Kinematics,
    checker,
    *,
    beam_width: int = 8,
    maximum_joint_step_rad: float = 0.50,
    edge_step_rad: float = 0.04,
    clearance_margin_m: float = 0.0,
    branch_seed_delta_rad: float = 0.25,
) -> tuple[np.ndarray, int, dict[str, object]]:
    """Lift poses with a collision-pruned beam over custom IK branches."""
    path = np.asarray(poses, dtype=np.float64).reshape(-1, 4, 4)
    start = np.asarray(start_q, dtype=np.float64).reshape(6)
    # cost, configurations, previous delta, path minimum clearance
    frontier: list[tuple[float, list[np.ndarray], np.ndarray, float]] = [
        (0.0, [start], np.zeros(6, dtype=np.float64), float("inf"))
    ]
    generated = 0
    collision_pruned = 0
    continuity_pruned = 0
    minimum_tested = float("inf")
    failure_reason = ""
    for waypoint, pose in enumerate(path[1:], start=1):
        expanded: list[tuple[float, list[np.ndarray], np.ndarray, float]] = []
        least_colliding_q: np.ndarray | None = None
        least_collision_depth = float("inf")
        explore = waypoint == 1 or waypoint % 6 == 0
        for parent_index, (cost, history, previous_delta, path_clearance) in enumerate(frontier):
            parent = history[-1]
            seeds = [parent]
            if explore and parent_index < 2:
                for joint in (0, 1, 2, 4):
                    for direction in (-1.0, 1.0):
                        seed = parent.copy()
                        seed[joint] += direction * float(branch_seed_delta_rad)
                        seeds.append(kinematics.clamp(seed))
            candidates = kinematics.solve_ik_candidates(
                pose, seeds, max_solutions=max(1, int(beam_width))
            )
            generated += len(candidates)
            for candidate in candidates:
                delta = candidate - parent
                if float(np.max(np.abs(delta))) > float(maximum_joint_step_rad):
                    continuity_pruned += 1
                    continue
                divisions = max(
                    1,
                    int(np.ceil(np.max(np.abs(delta)) / max(1.0e-4, float(edge_step_rad)))),
                )
                edge = np.linspace(parent, candidate, divisions + 1, dtype=np.float32)[1:]
                clearance = checker.clearance_batch(edge)
                if not len(clearance) or not np.all(np.isfinite(clearance)):
                    collision_pruned += 1
                    continue
                edge_minimum = float(np.min(clearance))
                minimum_tested = min(minimum_tested, edge_minimum)
                if edge_minimum < float(clearance_margin_m):
                    collision_pruned += 1
                    collision_depth = float(clearance_margin_m) - edge_minimum
                    if collision_depth < least_collision_depth:
                        least_collision_depth = collision_depth
                        least_colliding_q = edge[int(np.argmin(clearance))].astype(np.float64)
                    continue
                transition = float(np.linalg.norm(delta))
                smoothness = float(np.linalg.norm(delta - previous_delta))
                clearance_cost = 0.05 * max(0.0, 0.03 - edge_minimum)
                expanded.append((
                    cost + transition + 0.10 * smoothness + clearance_cost,
                    [*history, candidate],
                    delta,
                    min(path_clearance, edge_minimum),
                ))
        if not expanded:
            failure_reason = (
                "all_ik_branches_in_collision"
                if collision_pruned else "no_continuous_ik_candidates"
            )
            best = min(frontier, key=lambda item: item[0])
            return np.asarray(best[1]), waypoint, {
                "failure_reason": failure_reason,
                "ik_candidates_generated": generated,
                "collision_pruned_branches": collision_pruned,
                "continuity_pruned_branches": continuity_pruned,
                "minimum_tested_clearance_m": minimum_tested,
                "surviving_branches": len(frontier),
                "rejected_q": least_colliding_q,
            }
        unique: dict[tuple[int, ...], tuple[float, list[np.ndarray], np.ndarray, float]] = {}
        for item in expanded:
            key = tuple(np.round(item[1][-1] / 0.04).astype(np.int64).tolist())
            if key not in unique or item[0] < unique[key][0]:
                unique[key] = item
        frontier = sorted(unique.values(), key=lambda item: item[0])[: max(1, int(beam_width))]
    best = min(frontier, key=lambda item: item[0])
    return np.asarray(best[1]), -1, {
        "failure_reason": "",
        "ik_candidates_generated": generated,
        "collision_pruned_branches": collision_pruned,
        "continuity_pruned_branches": continuity_pruned,
        "minimum_tested_clearance_m": best[3],
        "surviving_branches": len(frontier),
        "rejected_q": None,
    }
