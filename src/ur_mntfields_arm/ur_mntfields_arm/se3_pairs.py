"""Build local, map-consistent endpoint pairs for SE(3) field training."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from ur_mntfields_arm.se3_dataset import (
    CLEARANCE_COLUMN,
    DATASET_VERSION_COLUMN,
    KNOWN_COLUMN,
    MAP_VERSION_COLUMN,
    PAIR_CLEARANCE0_COLUMN,
    PAIR_CLEARANCE1_COLUMN,
    PAIR_DATASET_VERSION_COLUMN,
    PAIR_KNOWN0_COLUMN,
    PAIR_KNOWN1_COLUMN,
    PAIR_MAP_VERSION_COLUMN,
    PAIR_POSE0_SLICE,
    PAIR_POSE1_SLICE,
    PAIR_SOURCE0_COLUMN,
    PAIR_SOURCE1_COLUMN,
    PAIR_SPEED0_COLUMN,
    PAIR_SPEED1_COLUMN,
    PAIR_TWIST_NORMAL0_SLICE,
    PAIR_TWIST_NORMAL1_SLICE,
    PAIR_UNSAFE0_COLUMN,
    PAIR_UNSAFE1_COLUMN,
    POSE_SLICE,
    SE3_DATASET_VERSION,
    SE3_PAIR_WIDTH,
    SOURCE_COLUMN,
    SPEED_COLUMN,
    TWIST_NORMAL_SLICE,
    UNSAFE_COLUMN,
    validate_se3_rows,
)
from ur_mntfields_arm.se3_representation import features_to_pose


def rotation_angle(first: np.ndarray, second: np.ndarray) -> float:
    """Return the geodesic angle between two rotation matrices."""
    cosine = 0.5 * (float(np.trace(first.T @ second)) - 1.0)
    return float(np.arccos(np.clip(cosine, -1.0, 1.0)))


def decode_row_rotations(rows: np.ndarray) -> np.ndarray:
    """Decode every row's continuous rotation representation."""
    value = validate_se3_rows(rows)
    return np.asarray([features_to_pose(row[POSE_SLICE])[1] for row in value])


def compatible_pair_indices(
    rows: np.ndarray,
    count: int,
    rng: np.random.Generator,
    min_translation_m: float = 0.005,
    max_translation_m: float = 0.20,
    min_rotation_rad: float = np.deg2rad(3.0),
    max_rotation_rad: float = np.deg2rad(45.0),
    require_known: bool = True,
) -> np.ndarray:
    """Choose local endpoint indices with bounded pose displacement."""
    value = validate_se3_rows(rows)
    count = max(0, int(count))
    eligible = np.ones(len(value), dtype=bool)
    if require_known:
        eligible &= value[:, KNOWN_COLUMN] > 0.5
    eligible_indices = np.flatnonzero(eligible)
    if count == 0:
        return np.zeros((0, 2), dtype=np.int64)
    if len(eligible_indices) < 2:
        raise ValueError("At least two eligible SE(3) states are required")
    positions = value[eligible_indices, POSE_SLICE.start : POSE_SLICE.start + 3]
    rotations = decode_row_rotations(value[eligible_indices])
    versions = np.rint(value[eligible_indices, MAP_VERSION_COLUMN]).astype(np.int64)
    tree = cKDTree(positions)
    pairs: list[tuple[int, int]] = []
    attempts = 0
    max_attempts = max(1000, count * 80)
    while len(pairs) < count and attempts < max_attempts:
        local_a = int(rng.integers(0, len(eligible_indices)))
        neighbors = tree.query_ball_point(positions[local_a], max_translation_m)
        if len(neighbors) < 2:
            attempts += 1
            continue
        candidate_order = rng.permutation(neighbors)[: min(32, len(neighbors))]
        for local_b in candidate_order:
            attempts += 1
            if local_a == local_b or versions[local_a] != versions[local_b]:
                continue
            translation = float(np.linalg.norm(positions[local_a] - positions[local_b]))
            angle = rotation_angle(rotations[local_a], rotations[local_b])
            separated = translation >= min_translation_m or angle >= min_rotation_rad
            if separated and translation <= max_translation_m and angle <= max_rotation_rad:
                pairs.append((int(eligible_indices[local_a]), int(eligible_indices[local_b])))
                break
    if len(pairs) < count:
        raise RuntimeError(f"Only found {len(pairs)} of {count} compatible SE(3) pairs")
    return np.asarray(pairs, dtype=np.int64)


def format_se3_pairs(rows: np.ndarray, indices: np.ndarray) -> np.ndarray:
    """Copy endpoint state labels into the versioned pair schema."""
    value = validate_se3_rows(rows)
    pair_indices = np.asarray(indices, dtype=np.int64).reshape(-1, 2)
    if len(pair_indices) and (np.min(pair_indices) < 0 or np.max(pair_indices) >= len(value)):
        raise IndexError("SE(3) pair index is outside the state table")
    first = value[pair_indices[:, 0]]
    second = value[pair_indices[:, 1]]
    pairs = np.zeros((len(pair_indices), SE3_PAIR_WIDTH), dtype=np.float32)
    pairs[:, PAIR_POSE0_SLICE] = first[:, POSE_SLICE]
    pairs[:, PAIR_POSE1_SLICE] = second[:, POSE_SLICE]
    pairs[:, PAIR_CLEARANCE0_COLUMN] = first[:, CLEARANCE_COLUMN]
    pairs[:, PAIR_CLEARANCE1_COLUMN] = second[:, CLEARANCE_COLUMN]
    pairs[:, PAIR_SPEED0_COLUMN] = first[:, SPEED_COLUMN]
    pairs[:, PAIR_SPEED1_COLUMN] = second[:, SPEED_COLUMN]
    pairs[:, PAIR_TWIST_NORMAL0_SLICE] = first[:, TWIST_NORMAL_SLICE]
    pairs[:, PAIR_TWIST_NORMAL1_SLICE] = second[:, TWIST_NORMAL_SLICE]
    pairs[:, PAIR_UNSAFE0_COLUMN] = first[:, UNSAFE_COLUMN]
    pairs[:, PAIR_UNSAFE1_COLUMN] = second[:, UNSAFE_COLUMN]
    pairs[:, PAIR_KNOWN0_COLUMN] = first[:, KNOWN_COLUMN]
    pairs[:, PAIR_KNOWN1_COLUMN] = second[:, KNOWN_COLUMN]
    pairs[:, PAIR_SOURCE0_COLUMN] = first[:, SOURCE_COLUMN]
    pairs[:, PAIR_SOURCE1_COLUMN] = second[:, SOURCE_COLUMN]
    pairs[:, PAIR_MAP_VERSION_COLUMN] = first[:, MAP_VERSION_COLUMN]
    pairs[:, PAIR_DATASET_VERSION_COLUMN] = SE3_DATASET_VERSION
    return pairs


def make_se3_training_pairs(
    rows: np.ndarray,
    count: int,
    rng: np.random.Generator,
    **compatibility: float | bool,
) -> np.ndarray:
    """Select compatible endpoints and return formatted training pairs."""
    indices = compatible_pair_indices(rows, count, rng, **compatibility)
    return format_se3_pairs(rows, indices)


def summarize_se3_pairs(pairs: np.ndarray) -> dict[str, float | int]:
    """Report translational and rotational endpoint separation."""
    value = np.asarray(pairs, dtype=np.float32).reshape(-1, SE3_PAIR_WIDTH)
    if not len(value):
        return {"pairs": 0}
    position0 = value[:, PAIR_POSE0_SLICE][:, :3]
    position1 = value[:, PAIR_POSE1_SLICE][:, :3]
    translation = np.linalg.norm(position1 - position0, axis=1)
    rotation0 = np.asarray([features_to_pose(row[PAIR_POSE0_SLICE])[1] for row in value])
    rotation1 = np.asarray([features_to_pose(row[PAIR_POSE1_SLICE])[1] for row in value])
    angles = np.asarray([rotation_angle(first, second) for first, second in zip(rotation0, rotation1)])
    return {
        "pairs": len(value),
        "pair_translation_mean_m": float(np.mean(translation)),
        "pair_translation_max_m": float(np.max(translation)),
        "pair_rotation_mean_deg": float(np.rad2deg(np.mean(angles))),
        "pair_rotation_max_deg": float(np.rad2deg(np.max(angles))),
    }
