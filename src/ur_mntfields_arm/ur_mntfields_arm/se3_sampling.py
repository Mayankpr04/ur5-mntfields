"""Generate oriented end-effector pose labels from an observed voxel map."""
from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from ur_mntfields_arm.se3_dataset import (
    CLEARANCE_COLUMN,
    DATASET_VERSION_COLUMN,
    KNOWN_COLUMN,
    MAP_VERSION_COLUMN,
    POSE_SLICE,
    SE3_DATASET_VERSION,
    SE3_STATE_WIDTH,
    SOURCE_COLUMN,
    SPEED_COLUMN,
    TWIST_NORMAL_SLICE,
    UNSAFE_COLUMN,
    SE3SampleSource,
)
from ur_mntfields_arm.se3_representation import pose_to_features, random_rotations
from ur_mntfields_arm.voxel_map import SparseVoxelMap


@dataclass(frozen=True)
class EndEffectorSphereModel:
    """Represent end-effector geometry as tool-frame xyz-radius spheres."""

    spheres: np.ndarray

    def __post_init__(self) -> None:
        """Reject malformed or non-positive sphere geometry."""
        value = np.asarray(self.spheres, dtype=np.float64).reshape(-1, 4)
        if not len(value) or not np.all(np.isfinite(value)) or np.any(value[:, 3] <= 0.0):
            raise ValueError("End-effector spheres require finite xyz and positive radii")
        object.__setattr__(self, "spheres", value)


class SE3ClearanceStratum(IntEnum):
    """Group pose labels by support and obstacle clearance."""

    COLLIDING = 0
    NEAR_FREE = 1
    MODERATE_FREE = 2
    FAR_FREE = 3
    UNKNOWN = 4


DEFAULT_STRATUM_SHARES = {
    SE3ClearanceStratum.COLLIDING: 0.25,
    SE3ClearanceStratum.NEAR_FREE: 0.30,
    SE3ClearanceStratum.MODERATE_FREE: 0.25,
    SE3ClearanceStratum.FAR_FREE: 0.15,
    SE3ClearanceStratum.UNKNOWN: 0.05,
}


def default_end_effector_model() -> EndEffectorSphereModel:
    """Load the repository's wrist-3 sphere model in the tool0 frame."""
    repository = Path(__file__).resolve().parents[3]
    candidates = (
        repository / "ntrl-demo/datasets/arm/UR5/meshes/sphere/sphere/wrist_3_link.npy",
        repository / "ntrl-demo/datasets/arm/UR5/meshes/sphere/wrist_3_link.npy",
    )
    for path in candidates:
        if path.is_file():
            return load_end_effector_model(path)
    raise FileNotFoundError("The UR5 wrist_3_link.npy collision asset was not found")


def load_end_effector_model(path: str | Path) -> EndEffectorSphereModel:
    """Load tool-frame xyz-radius spheres from a NumPy collision asset."""
    asset = Path(path)
    if asset.suffix.lower() != ".npy":
        raise ValueError("End-effector sphere assets must use the .npy format")
    return EndEffectorSphereModel(np.load(asset, allow_pickle=False))


def summarize_se3_rows(rows: np.ndarray) -> dict[str, float | int]:
    """Return compact label and map-support diagnostics for sampled rows."""
    value = np.asarray(rows, dtype=np.float32).reshape(-1, SE3_STATE_WIDTH)
    count = len(value)
    known = value[:, KNOWN_COLUMN] > 0.5
    unsafe = value[:, UNSAFE_COLUMN] > 0.5
    clearance = value[:, CLEARANCE_COLUMN]
    strata = classify_clearance_strata(value)
    summary = {
        "rows": count,
        "known_rows": int(np.count_nonzero(known)),
        "unknown_rows": int(np.count_nonzero(~known)),
        "unsafe_rows": int(np.count_nonzero(unsafe)),
        "known_fraction": 0.0 if not count else float(np.mean(known)),
        "unsafe_fraction": 0.0 if not count else float(np.mean(unsafe)),
        "clearance_min_m": 0.0 if not count else float(np.min(clearance)),
        "clearance_mean_m": 0.0 if not count else float(np.mean(clearance)),
        "clearance_max_m": 0.0 if not count else float(np.max(clearance)),
    }
    for stratum in SE3ClearanceStratum:
        summary[f"stratum_{stratum.name.lower()}"] = int(np.count_nonzero(strata == int(stratum)))
    return summary


def classify_clearance_strata(
    rows: np.ndarray,
    near_free_max_m: float = 0.04,
    moderate_free_max_m: float = 0.10,
) -> np.ndarray:
    """Assign each row to one mutually exclusive clearance stratum."""
    value = np.asarray(rows, dtype=np.float32).reshape(-1, SE3_STATE_WIDTH)
    clearance = value[:, CLEARANCE_COLUMN]
    known = value[:, KNOWN_COLUMN] > 0.5
    strata = np.full(len(value), int(SE3ClearanceStratum.UNKNOWN), dtype=np.int8)
    strata[known & (clearance <= 0.0)] = int(SE3ClearanceStratum.COLLIDING)
    strata[known & (clearance > 0.0) & (clearance <= near_free_max_m)] = int(
        SE3ClearanceStratum.NEAR_FREE
    )
    strata[
        known & (clearance > near_free_max_m) & (clearance <= moderate_free_max_m)
    ] = int(SE3ClearanceStratum.MODERATE_FREE)
    strata[known & (clearance > moderate_free_max_m)] = int(SE3ClearanceStratum.FAR_FREE)
    return strata


def allocate_stratum_counts(
    count: int,
    shares: dict[SE3ClearanceStratum, float],
) -> dict[SE3ClearanceStratum, int]:
    """Convert normalized stratum shares into exact integer counts."""
    count = max(0, int(count))
    weights = np.array([max(0.0, float(shares.get(item, 0.0))) for item in SE3ClearanceStratum])
    if float(np.sum(weights)) <= 0.0:
        raise ValueError("At least one SE(3) stratum share must be positive")
    exact = count * weights / np.sum(weights)
    allocated = np.floor(exact).astype(int)
    remainder = count - int(np.sum(allocated))
    if remainder:
        order = np.argsort(exact - allocated)[::-1]
        allocated[order[:remainder]] += 1
    return {item: int(allocated[int(item)]) for item in SE3ClearanceStratum}


def transform_tool_spheres(
    positions: np.ndarray,
    rotations: np.ndarray,
    model: EndEffectorSphereModel,
) -> tuple[np.ndarray, np.ndarray]:
    """Transform local end-effector spheres into the map frame."""
    xyz = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
    rotation = np.asarray(rotations, dtype=np.float64).reshape(-1, 3, 3)
    centers = xyz[:, None, :] + np.einsum("nij,sj->nsi", rotation, model.spheres[:, :3])
    radii = np.broadcast_to(model.spheres[None, :, 3], centers.shape[:2])
    return centers, radii


def label_end_effector_poses(
    voxel_map: SparseVoxelMap,
    positions: np.ndarray,
    rotations: np.ndarray,
    model: EndEffectorSphereModel,
    clearance_scale_m: float = 0.10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Label tool clearance, tangent normal, unsafe state, and map support."""
    centers, radii = transform_tool_spheres(positions, rotations, model)
    count = len(centers)
    clearance = np.full(count, np.inf, dtype=np.float64)
    twist_normal = np.zeros((count, 6), dtype=np.float64)
    occupied = voxel_map.occupied_points()
    if len(occupied):
        tree = cKDTree(occupied)
        distance, index = tree.query(centers.reshape(-1, 3), k=1)
        distance = distance.reshape(centers.shape[:2]) - radii
        point_index = index.reshape(centers.shape[:2])
        sphere_index = np.argmin(distance, axis=1)
        row_index = np.arange(count)
        clearance = distance[row_index, sphere_index]
        closest_center = centers[row_index, sphere_index]
        closest_point = occupied[point_index[row_index, sphere_index]]
        translation = closest_center - closest_point
        translation /= np.linalg.norm(translation, axis=1, keepdims=True).clip(1.0e-12)
        lever = closest_center - np.asarray(positions, dtype=np.float64).reshape(-1, 3)
        twist_normal[:, :3] = translation
        twist_normal[:, 3:] = np.cross(lever, translation)
        norm = np.linalg.norm(twist_normal, axis=1, keepdims=True)
        twist_normal /= norm.clip(1.0e-12)
    known = np.array(
        [all(voxel_map.state(center) != SparseVoxelMap.UNKNOWN for center in pose) for pose in centers],
        dtype=bool,
    )
    unsafe = clearance <= 0.0
    scale = max(1.0e-6, float(clearance_scale_m))
    speed = np.clip(clearance / scale, 0.0, 1.0)
    speed[~known] = 0.0
    return clearance, twist_normal, unsafe, known


def sample_map_driven_poses(
    voxel_map: SparseVoxelMap,
    count: int,
    rng: np.random.Generator,
    occupied_fraction: float = 0.40,
    uniform_fraction: float = 0.10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Propose positions from map evidence and orientations uniformly in SO(3)."""
    count = max(0, int(count))
    occupied_fraction = float(np.clip(occupied_fraction, 0.0, 1.0))
    uniform_fraction = float(np.clip(uniform_fraction, 0.0, 1.0 - occupied_fraction))
    occupied = voxel_map.occupied_points()
    free = voxel_map.free_points()
    if not len(occupied) and not len(free):
        raise ValueError("Cannot sample poses from an empty voxel map")
    occupied_count = min(count, int(round(count * occupied_fraction))) if len(occupied) else 0
    uniform_count = int(round(count * uniform_fraction))
    free_count = count - occupied_count - uniform_count
    if not len(free):
        uniform_count += free_count
        free_count = 0
    parts: list[np.ndarray] = []
    sources: list[np.ndarray] = []
    jitter = 0.75 * voxel_map.voxel_size
    for points, amount, source in (
        (occupied, occupied_count, SE3SampleSource.OCCUPIED_NEARBY),
        (free, free_count, SE3SampleSource.OBSERVED_FREE),
    ):
        if amount:
            chosen = points[rng.integers(0, len(points), size=amount)]
            parts.append(chosen + rng.normal(scale=jitter, size=(amount, 3)))
            sources.append(np.full(amount, int(source), dtype=np.int32))
    if uniform_count:
        all_points = np.vstack(tuple(part for part in (occupied, free) if len(part)))
        low, high = np.min(all_points, axis=0), np.max(all_points, axis=0)
        parts.append(rng.uniform(low, high, size=(uniform_count, 3)))
        sources.append(np.full(uniform_count, int(SE3SampleSource.UNIFORM_BOUNDS), dtype=np.int32))
    positions = np.vstack(parts) if parts else np.zeros((0, 3), dtype=np.float64)
    source = np.concatenate(sources) if sources else np.zeros((0,), dtype=np.int32)
    order = rng.permutation(len(positions))
    return positions[order], random_rotations(len(positions), rng)[order], source[order]


def sample_se3_training_rows(
    voxel_map: SparseVoxelMap,
    model: EndEffectorSphereModel,
    count: int,
    rng: np.random.Generator,
    clearance_scale_m: float = 0.10,
) -> np.ndarray:
    """Create versioned SE(3) state rows directly from one voxel map."""
    positions, rotations, sources = sample_map_driven_poses(voxel_map, count, rng)
    clearance, normal, unsafe, known = label_end_effector_poses(
        voxel_map, positions, rotations, model, clearance_scale_m
    )
    rows = np.zeros((len(positions), SE3_STATE_WIDTH), dtype=np.float32)
    for index, (position, rotation) in enumerate(zip(positions, rotations)):
        rows[index, POSE_SLICE] = pose_to_features(position, rotation)
    rows[:, CLEARANCE_COLUMN] = np.nan_to_num(clearance, posinf=clearance_scale_m)
    rows[:, SPEED_COLUMN] = np.where(known, np.clip(clearance / clearance_scale_m, 0.0, 1.0), 0.0)
    rows[:, TWIST_NORMAL_SLICE] = normal
    rows[:, UNSAFE_COLUMN] = unsafe.astype(np.float32)
    rows[:, KNOWN_COLUMN] = known.astype(np.float32)
    rows[:, SOURCE_COLUMN] = sources
    rows[:, MAP_VERSION_COLUMN] = voxel_map.map_version
    rows[:, DATASET_VERSION_COLUMN] = SE3_DATASET_VERSION
    return rows


def sample_stratified_se3_training_rows(
    voxel_map: SparseVoxelMap,
    model: EndEffectorSphereModel,
    count: int,
    rng: np.random.Generator,
    clearance_scale_m: float = 0.10,
    near_free_max_m: float = 0.04,
    moderate_free_max_m: float = 0.10,
    proposal_multiplier: int = 12,
    shares: dict[SE3ClearanceStratum, float] | None = None,
) -> np.ndarray:
    """Select an approximately balanced pose table from map-driven proposals."""
    target = allocate_stratum_counts(count, shares or DEFAULT_STRATUM_SHARES)
    proposal_count = max(int(count), int(count) * max(1, int(proposal_multiplier)))
    candidates = sample_se3_training_rows(
        voxel_map, model, proposal_count, rng, clearance_scale_m
    )
    strata = classify_clearance_strata(candidates, near_free_max_m, moderate_free_max_m)
    chosen: list[int] = []
    selected = np.zeros(len(candidates), dtype=bool)
    for stratum in SE3ClearanceStratum:
        available = np.flatnonzero(strata == int(stratum))
        take = min(len(available), target[stratum])
        if take:
            picked = rng.choice(available, size=take, replace=False)
            selected[picked] = True
            chosen.extend(picked.tolist())
    missing = max(0, int(count) - len(chosen))
    if missing:
        remaining = np.flatnonzero(~selected)
        take = min(missing, len(remaining))
        if take:
            chosen.extend(rng.choice(remaining, size=take, replace=False).tolist())
    if len(chosen) < int(count):
        raise RuntimeError("SE(3) proposal pool could not fill the requested dataset")
    order = rng.permutation(np.asarray(chosen[: int(count)], dtype=np.int64))
    return candidates[order].astype(np.float32, copy=False)
