"""Check local and versioned SE(3) training-pair construction."""
import numpy as np

from ur_mntfields_arm.se3_dataset import (
    KNOWN_COLUMN,
    MAP_VERSION_COLUMN,
    PAIR_KNOWN0_COLUMN,
    PAIR_KNOWN1_COLUMN,
    PAIR_MAP_VERSION_COLUMN,
    PAIR_POSE0_SLICE,
    PAIR_POSE1_SLICE,
    SE3_PAIR_WIDTH,
)
from ur_mntfields_arm.se3_pairs import make_se3_training_pairs
from ur_mntfields_arm.se3_sampling import EndEffectorSphereModel, sample_se3_training_rows
from ur_mntfields_arm.voxel_map import SparseVoxelMap


def populated_map() -> SparseVoxelMap:
    """Build a dense synthetic map that supports local pose pairs."""
    voxel_map = SparseVoxelMap(voxel_size=0.02)
    voxel_map.free = {(x, y, z) for x in range(8) for y in range(5) for z in range(4)}
    voxel_map.occupied = {(8, y, z) for y in range(5) for z in range(4)}
    voxel_map.map_version = 6
    return voxel_map


def test_training_pairs_are_local_known_and_versioned():
    """Pair endpoints share map evidence and satisfy local displacement limits."""
    rows = sample_se3_training_rows(
        populated_map(),
        EndEffectorSphereModel(np.array([[0.0, 0.0, 0.0, 0.004]])),
        500,
        np.random.default_rng(3),
    )
    assert np.count_nonzero(rows[:, KNOWN_COLUMN] > 0.5) >= 2
    pairs = make_se3_training_pairs(
        rows,
        100,
        np.random.default_rng(4),
        max_translation_m=0.08,
        max_rotation_rad=np.pi,
    )
    assert pairs.shape == (100, SE3_PAIR_WIDTH)
    assert np.all(pairs[:, PAIR_KNOWN0_COLUMN] > 0.5)
    assert np.all(pairs[:, PAIR_KNOWN1_COLUMN] > 0.5)
    assert np.all(pairs[:, PAIR_MAP_VERSION_COLUMN] == 6)
    translation = np.linalg.norm(
        pairs[:, PAIR_POSE0_SLICE][:, :3] - pairs[:, PAIR_POSE1_SLICE][:, :3], axis=1
    )
    assert np.all(translation <= 0.08 + 1.0e-6)


def test_pairing_rejects_mixed_map_versions():
    """Endpoints from different map versions are never paired together."""
    rows = sample_se3_training_rows(
        populated_map(),
        EndEffectorSphereModel(np.array([[0.0, 0.0, 0.0, 0.004]])),
        500,
        np.random.default_rng(9),
    )
    rows[::2, MAP_VERSION_COLUMN] = 7
    pairs = make_se3_training_pairs(
        rows, 80, np.random.default_rng(10), max_rotation_rad=np.pi
    )
    assert np.all(np.isin(pairs[:, PAIR_MAP_VERSION_COLUMN], [6, 7]))
