import numpy as np

from ur_mntfields_arm.voxel_map import SparseVoxelMap
from ur_mntfields_arm.workspace_training import (
    MAP_VERSION_COLUMN,
    SOURCE_COLUMN,
    SPEED_COLUMN,
    UNSAFE_COLUMN,
    WORKSPACE_STATE_WIDTH,
    WORKSPACE_PAIR_WIDTH,
    PAIR_CONTACT0_SLICE,
    PAIR_MAP_VERSION_COLUMN,
    PAIR_SOURCE_COLUMN,
    PAIR_SPEED0_COLUMN,
    PAIR_X0_SLICE,
    WorkspaceDepthRayReplay,
    WorkspacePairReplay,
    WorkspaceReplay,
    WorkspaceSampleSource,
    depth_contact_workspace_pairs,
    denormalize_workspace_xyz,
    normalize_workspace_xyz,
    normalize_workspace_normals,
    workspace_bounds,
)


def _small_map() -> SparseVoxelMap:
    voxel_map = SparseVoxelMap(
        voxel_size=0.02,
        roi_min=np.array([0.0, 0.0, 0.0]),
        roi_max=np.array([0.08, 0.04, 0.04]),
        approach_envelope_m=0.0,
    )
    voxel_map.free = {(0, 0, 0), (1, 0, 0), (2, 0, 0), (3, 0, 0)}
    voxel_map.occupied = {(4, 0, 0)}
    voxel_map.map_version = 3
    return voxel_map


def test_workspace_normalization_round_trip():
    voxel_map = _small_map()
    bounds = workspace_bounds(voxel_map)
    xyz = np.array([[0.01, 0.01, 0.01], [0.07, 0.03, 0.03]], dtype=np.float32)
    restored = denormalize_workspace_xyz(normalize_workspace_xyz(xyz, bounds), bounds)
    np.testing.assert_allclose(restored, xyz, atol=1.0e-6)


def test_workspace_normals_are_transformed_for_anisotropic_bounds():
    bounds = (np.zeros(3), np.array([1.0, 2.0, 4.0]))
    physical = np.array([[1.0, 1.0, 1.0]]) / np.sqrt(3.0)
    transformed = normalize_workspace_normals(physical, bounds)
    expected = np.array([[1.0, 2.0, 4.0]]) / np.sqrt(21.0)
    np.testing.assert_allclose(transformed, expected, atol=1.0e-6)
    np.testing.assert_allclose(np.linalg.norm(transformed, axis=1), 1.0)


def test_workspace_bounds_include_configured_robot_approach_envelope():
    voxel_map = SparseVoxelMap(
        voxel_size=0.02,
        roi_min=np.array([0.51, -0.74, 0.05]),
        roi_max=np.array([0.89, 0.74, 1.34]),
        approach_envelope_m=0.75,
    )
    lo, hi = workspace_bounds(voxel_map)
    np.testing.assert_allclose(hi - lo, np.full(3, 2.98), atol=1.0e-6)
    np.testing.assert_allclose(0.5 * (lo + hi), [0.70, 0.0, 0.695], atol=1.0e-6)
    startup_camera_xyz = np.array([-0.1372, 0.1066, 0.7785])
    assert np.all(startup_camera_xyz >= lo)
    assert np.all(startup_camera_xyz <= hi)


def _depth_rays(voxel_map: SparseVoxelMap) -> WorkspaceDepthRayReplay:
    replay = WorkspaceDepthRayReplay(capacity=1000)
    origin = np.array([-0.05, 0.01, 0.01], dtype=np.float32)
    hits = np.array([[0.09, 0.01, 0.01], [0.09, 0.03, 0.01]], dtype=np.float32)
    replay.add(origin, hits, voxel_map.map_version)
    return replay


def test_depth_contact_pairs_preserve_surface_contacts_and_shell():
    voxel_map = _small_map()
    pairs, states, stats = depth_contact_workspace_pairs(
        voxel_map, _depth_rays(voxel_map).rows, camera_radius_m=0.0,
        bounds=(np.array([-0.06, -0.02, -0.02]), np.array([0.11, 0.06, 0.06])),
    )
    assert pairs.shape[1] == WORKSPACE_PAIR_WIDTH
    assert states.shape[1] == WORKSPACE_STATE_WIDTH
    # The second synthetic hit is not in a currently occupied voxel and is
    # correctly discarded as stale/noisy surface evidence.
    assert stats["depth_rays"] == 1
    assert stats["surface_points"] == 1
    assert stats["shell_states"] > 0
    assert np.all(pairs[:, PAIR_MAP_VERSION_COLUMN] == 3)
    assert np.all(states[:, MAP_VERSION_COLUMN] == 3)
    sources = np.rint(states[:, SOURCE_COLUMN]).astype(int)
    assert int(WorkspaceSampleSource.BOUNDARY_SHELL) in sources
    assert int(WorkspaceSampleSource.SURFACE) in sources
    assert np.any(states[:, UNSAFE_COLUMN] > 0.5)
    assert np.any(states[:, SPEED_COLUMN] > 0.0)
    # Contacts are actual accumulated occupied points, not unknown-frontier cells.
    contacts = denormalize_workspace_xyz(
        pairs[:, PAIR_CONTACT0_SLICE],
        (np.array([-0.06, -0.02, -0.02]), np.array([0.11, 0.06, 0.06])),
    )
    np.testing.assert_allclose(contacts[:, 0], 0.09, atol=1.0e-6)


def test_ray_strata_are_retained_even_inside_coarse_surface_voxel():
    voxel_map = _small_map()
    bounds = (np.array([-0.06, -0.02, -0.02]), np.array([0.11, 0.06, 0.06]))
    _pairs, states, _ = depth_contact_workspace_pairs(
        voxel_map, _depth_rays(voxel_map).rows, camera_radius_m=0.0, bounds=bounds,
    )
    xyz = denormalize_workspace_xyz(states[:, :3], bounds)
    source = np.rint(states[:, SOURCE_COLUMN]).astype(int)
    non_surface = source != int(WorkspaceSampleSource.SURFACE)
    # Fine 5/10 mm shells are valid line-of-sight samples even though a 20 mm
    # occupancy grid assigns some of them to the hit voxel.
    keys = np.floor(xyz[non_surface] / voxel_map.voxel_size).astype(int)
    assert any(tuple(key) in voxel_map.occupied for key in keys)
    assert np.all(xyz[non_surface, 0] < 0.09 + 1.0e-6)


def test_free_ray_samples_are_stratified_across_the_observed_range():
    voxel_map = _small_map()
    bounds = (np.array([-0.06, -0.02, -0.02]), np.array([0.11, 0.06, 0.06]))
    _pairs, states, stats = depth_contact_workspace_pairs(
        voxel_map,
        _depth_rays(voxel_map).rows,
        camera_radius_m=0.0,
        bounds=bounds,
        stratified_free_samples_per_ray=4,
        seed=4,
    )
    source = np.rint(states[:, SOURCE_COLUMN]).astype(int)
    free_x = np.sort(denormalize_workspace_xyz(
        states[source == int(WorkspaceSampleSource.FREE_INTERIOR), :3], bounds
    )[:, 0])
    assert stats["stratified_free_samples_per_ray"] == 4
    assert len(free_x) == 4
    # Each point occupies a different quarter of the usable ray interval.
    edges = np.linspace(-0.04, 0.085, 5)
    assert np.all(free_x >= edges[:-1] - 1.0e-6)
    assert np.all(free_x <= edges[1:] + 1.0e-6)


def test_workspace_replay_versioning_and_hard_sample_retention():
    voxel_map = _small_map()
    _pairs, rows, _ = depth_contact_workspace_pairs(
        voxel_map, _depth_rays(voxel_map).rows, camera_radius_m=0.0,
        bounds=(np.array([-0.06, -0.02, -0.02]), np.array([0.11, 0.06, 0.06])),
    )
    replay = WorkspaceReplay(capacity=1000)
    replay.set_map_version(3)
    replay.add(rows)
    assert len(replay.valid_rows()) > 0
    hard = rows[:1].copy()
    hard[:, SOURCE_COLUMN] = int(WorkspaceSampleSource.MODEL_HARD)
    replay.add(hard)
    same = np.all(np.isclose(replay.rows[:, :3], hard[0, :3]), axis=1)
    assert int(round(float(replay.rows[same][0, SOURCE_COLUMN]))) == int(WorkspaceSampleSource.MODEL_HARD)
    replay.set_map_version(4)
    assert len(replay.valid_rows()) == 0
    assert len(replay.stale_rows()) > 0


def test_depth_ray_and_pair_replays_are_bounded_and_versioned():
    voxel_map = _small_map()
    rays = WorkspaceDepthRayReplay(capacity=2)
    for y in (0.01, 0.02, 0.03):
        rays.add(np.array([-0.05, y, 0.01]), np.array([[0.09, y, 0.01]]), 3)
    assert len(rays) == 2
    pairs, _states, _ = depth_contact_workspace_pairs(
        voxel_map, _depth_rays(voxel_map).rows, camera_radius_m=0.0,
        bounds=(np.array([-0.06, -0.02, -0.02]), np.array([0.11, 0.06, 0.06])),
    )
    replay = WorkspacePairReplay(capacity=100)
    replay.set_map_version(3)
    replay.add(pairs)
    assert len(replay.valid_rows()) > 0
    replay.set_map_version(4)
    assert len(replay.valid_rows()) == 0


def test_pair_optimizer_batch_renormalizes_quotas_across_available_sources():
    replay = WorkspacePairReplay(capacity=10_000)
    replay.set_map_version(3)
    rows = np.zeros((300, WORKSPACE_PAIR_WIDTH), dtype=np.float32)
    rows[:, 0] = np.linspace(-0.49, 0.49, len(rows))
    rows[:, 3] = rows[:, 0] + 0.001
    rows[:, PAIR_MAP_VERSION_COLUMN] = 3
    rows[:100, PAIR_SOURCE_COLUMN] = int(WorkspaceSampleSource.FREE_INTERIOR)
    rows[100:200, PAIR_SOURCE_COLUMN] = int(WorkspaceSampleSource.SURFACE)
    rows[200:, PAIR_SOURCE_COLUMN] = int(WorkspaceSampleSource.BOUNDARY_SHELL)
    replay.add(rows)
    sampled = replay.valid_rows()[replay.sample_indices(8000)]
    source = np.rint(sampled[:, PAIR_SOURCE_COLUMN]).astype(int)
    # Hard and trajectory reservoirs are not present yet, so their 20% is
    # redistributed proportionally: free/surface/shell = 37.5/25/37.5%.
    assert np.mean(source == int(WorkspaceSampleSource.FREE_INTERIOR)) == 0.375
    assert np.mean(source == int(WorkspaceSampleSource.SURFACE)) == 0.25
    assert np.mean(source == int(WorkspaceSampleSource.BOUNDARY_SHELL)) == 0.375
