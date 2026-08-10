"""Check the isolated SE(3) representation, labelling, and dataset format."""
import numpy as np

from ur_mntfields_arm.se3_dataset import (
    KNOWN_COLUMN,
    SE3_STATE_WIDTH,
    UNSAFE_COLUMN,
    load_se3_dataset,
    save_se3_dataset,
)
from ur_mntfields_arm.se3_representation import (
    features_to_pose,
    pose_to_features,
    random_rotations,
)
from ur_mntfields_arm.se3_sampling import (
    EndEffectorSphereModel,
    SE3ClearanceStratum,
    allocate_stratum_counts,
    classify_clearance_strata,
    default_end_effector_model,
    label_end_effector_poses,
    load_end_effector_model,
    sample_se3_training_rows,
    sample_stratified_se3_training_rows,
    summarize_se3_rows,
)
from ur_mntfields_arm.voxel_map import SparseVoxelMap


def small_observed_map() -> SparseVoxelMap:
    """Build a tiny map with adjacent free and occupied voxels."""
    voxel_map = SparseVoxelMap(voxel_size=0.02)
    voxel_map.free = {(0, 0, 0), (1, 0, 0), (2, 0, 0)}
    voxel_map.occupied = {(3, 0, 0)}
    voxel_map.map_version = 4
    return voxel_map


def test_pose_representation_round_trip():
    """The 6D orientation encoding preserves a valid rotation."""
    rotation = random_rotations(1, np.random.default_rng(2))[0]
    features = pose_to_features(np.array([0.1, -0.2, 0.3]), rotation)
    position_out, rotation_out = features_to_pose(features)
    np.testing.assert_allclose(position_out, [0.1, -0.2, 0.3], atol=1.0e-7)
    np.testing.assert_allclose(rotation_out, rotation, atol=1.0e-6)
    np.testing.assert_allclose(rotation_out.T @ rotation_out, np.eye(3), atol=1.0e-7)


def test_orientation_changes_offset_tool_clearance():
    """Rotating an asymmetric tool changes its obstacle clearance."""
    voxel_map = small_observed_map()
    model = EndEffectorSphereModel(np.array([[0.06, 0.0, 0.0, 0.005]]))
    positions = np.array([[0.01, 0.01, 0.01], [0.01, 0.01, 0.01]])
    rotations = np.array([np.eye(3), np.diag([-1.0, -1.0, 1.0])])
    clearance, _normal, unsafe, _known = label_end_effector_poses(
        voxel_map, positions, rotations, model
    )
    assert clearance[0] < clearance[1]
    assert bool(unsafe[0])
    assert not bool(unsafe[1])


def test_map_sampler_produces_versioned_rows():
    """Map-driven sampling returns only the new SE(3) row format."""
    rows = sample_se3_training_rows(
        small_observed_map(),
        EndEffectorSphereModel(np.array([[0.0, 0.0, 0.0, 0.005]])),
        100,
        np.random.default_rng(4),
    )
    assert rows.shape == (100, SE3_STATE_WIDTH)
    assert np.any(rows[:, KNOWN_COLUMN] > 0.5)
    assert np.any(rows[:, UNSAFE_COLUMN] > 0.5)


def test_dataset_round_trip(tmp_path):
    """Dataset files retain rows, geometry, and simple metadata."""
    model = EndEffectorSphereModel(np.array([[0.0, 0.0, 0.0, 0.005]]))
    rows = sample_se3_training_rows(
        small_observed_map(), model, 20, np.random.default_rng(5)
    )
    path = save_se3_dataset(tmp_path / "se3.npz", rows, model.spheres, {"scene": "tiny"})
    loaded, spheres, metadata = load_se3_dataset(path)
    np.testing.assert_array_equal(loaded, rows)
    np.testing.assert_allclose(spheres, model.spheres)
    assert str(metadata["scene"]) == "tiny"


def test_repository_end_effector_asset_is_available():
    """The default model uses the established wrist-3 collision asset."""
    model = default_end_effector_model()
    assert model.spheres.shape == (3, 4)
    assert np.all(model.spheres[:, 3] > 0.0)


def test_model_loader_and_summary(tmp_path):
    """Custom sphere assets load and dataset summaries count labels."""
    path = tmp_path / "tool.npy"
    np.save(path, np.array([[0.0, 0.0, 0.0, 0.01]]))
    model = load_end_effector_model(path)
    rows = sample_se3_training_rows(
        small_observed_map(), model, 30, np.random.default_rng(8)
    )
    summary = summarize_se3_rows(rows)
    assert summary["rows"] == 30
    assert summary["known_rows"] + summary["unknown_rows"] == 30


def test_stratum_allocation_has_exact_size():
    """Fractional shares always allocate exactly the requested rows."""
    counts = allocate_stratum_counts(
        101, {item: 1.0 for item in SE3ClearanceStratum}
    )
    assert sum(counts.values()) == 101


def test_stratified_sampler_balances_available_labels():
    """Selection follows target strata when the proposal pool supports them."""
    rows = sample_stratified_se3_training_rows(
        small_observed_map(),
        EndEffectorSphereModel(np.array([[0.0, 0.0, 0.0, 0.005]])),
        100,
        np.random.default_rng(12),
        near_free_max_m=0.015,
        moderate_free_max_m=0.035,
        proposal_multiplier=20,
    )
    strata = classify_clearance_strata(rows, 0.015, 0.035)
    assert len(rows) == 100
    assert len(np.unique(strata)) >= 3
