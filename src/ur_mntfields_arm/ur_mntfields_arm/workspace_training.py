"""Dense, map-versioned training data for the 3-D camera workspace field.

This module intentionally has no ROS or robot-kinematics dependency.  The
workspace field learns the observed environment; IK and full-arm safety are
handled by :mod:`workspace_planner` after a spatial route is produced.
"""
from __future__ import annotations

from enum import IntEnum
from dataclasses import dataclass
import time

import numpy as np
from scipy.spatial import cKDTree

from ur_mntfields_arm.voxel_map import SparseVoxelMap


WORKSPACE_STATE_WIDTH = 11
XYZ_SLICE = slice(0, 3)
CLEARANCE_COLUMN = 3
SPEED_COLUMN = 4
NORMAL_SLICE = slice(5, 8)
UNSAFE_COLUMN = 8
SOURCE_COLUMN = 9
MAP_VERSION_COLUMN = 10

# Workspace-v2 optimizer rows preserve the observation contact that produced
# each clearance target.  This is the true 3-D analogue of the TurtleBot
# ``[x0, x1, closest0, closest1]`` representation.
WORKSPACE_PAIR_WIDTH = 24
PAIR_X0_SLICE = slice(0, 3)
PAIR_X1_SLICE = slice(3, 6)
PAIR_CONTACT0_SLICE = slice(6, 9)
PAIR_CONTACT1_SLICE = slice(9, 12)
PAIR_CLEARANCE0_COLUMN = 12
PAIR_CLEARANCE1_COLUMN = 13
PAIR_SPEED0_COLUMN = 14
PAIR_SPEED1_COLUMN = 15
PAIR_NORMAL0_SLICE = slice(16, 19)
PAIR_NORMAL1_SLICE = slice(19, 22)
PAIR_SOURCE_COLUMN = 22
PAIR_MAP_VERSION_COLUMN = 23


class WorkspaceSampleSource(IntEnum):
    FREE_INTERIOR = 0
    SURFACE = 1
    BOUNDARY_SHELL = 2
    MODEL_HARD = 3
    TRAJECTORY = 4

    # Kept as a source-name alias for old diagnostic code. Workspace-v2 never
    # turns unknown cells into UNSAFE samples.
    UNSAFE = SURFACE


WORKSPACE_SOURCE_SHARES = {
    WorkspaceSampleSource.FREE_INTERIOR: 0.30,
    WorkspaceSampleSource.SURFACE: 0.20,
    WorkspaceSampleSource.BOUNDARY_SHELL: 0.30,
    WorkspaceSampleSource.MODEL_HARD: 0.10,
    WorkspaceSampleSource.TRAJECTORY: 0.10,
}


class WorkspaceDepthRayReplay:
    """Bounded replay of timestamp-aligned camera origins and surface hits."""

    WIDTH = 7

    def __init__(self, capacity: int = 250_000, hit_grid_m: float = 0.005):
        self.capacity = max(1, int(capacity))
        self.hit_grid_m = max(1.0e-4, float(hit_grid_m))
        self._rows = np.zeros((0, self.WIDTH), dtype=np.float32)

    @property
    def rows(self) -> np.ndarray:
        return self._rows

    def __len__(self) -> int:
        return len(self._rows)

    def add(
        self,
        camera_origin_xyz: np.ndarray,
        surface_hits_xyz: np.ndarray,
        map_version: int,
        *,
        max_frame_rays: int = 8192,
    ) -> int:
        hits = np.asarray(surface_hits_xyz, dtype=np.float32).reshape(-1, 3)
        origin = np.asarray(camera_origin_xyz, dtype=np.float32).reshape(3)
        valid = np.all(np.isfinite(hits), axis=1)
        hits = hits[valid]
        if not len(hits) or not np.all(np.isfinite(origin)):
            return 0
        if len(hits) > max(1, int(max_frame_rays)):
            # Even image-space stride preserves the camera ray distribution
            # better than selecting a dense random patch.
            index = np.linspace(0, len(hits) - 1, int(max_frame_rays), dtype=np.int64)
            hits = hits[index]
        incoming = np.concatenate((
            np.broadcast_to(origin, hits.shape), hits,
            np.full((len(hits), 1), float(map_version), dtype=np.float32),
        ), axis=1)
        merged = np.concatenate((self._rows, incoming), axis=0)
        # Deduplicate by both hit and viewpoint cell. Multiple viewpoints of a
        # surface are valuable because they establish different observed-free
        # ray interiors.
        hit_key = np.floor(merged[:, 3:6] / self.hit_grid_m).astype(np.int64)
        view_key = np.floor(merged[:, 0:3] / 0.05).astype(np.int64)
        key = np.concatenate((hit_key, view_key), axis=1)
        _, reverse = np.unique(key[::-1], axis=0, return_index=True)
        keep = len(merged) - 1 - reverse
        keep.sort()
        if len(keep) > self.capacity:
            keep = keep[-self.capacity:]
        self._rows = merged[keep].astype(np.float32, copy=False)
        return int(len(incoming))


class WorkspacePairReplay:
    """Map-versioned structured pair replay used by the workspace-v2 loss."""

    def __init__(self, capacity: int = 300_000, grid_size: float = 0.005):
        self.capacity = max(1, int(capacity))
        self.grid_size = max(1.0e-6, float(grid_size))
        self._rows = np.zeros((0, WORKSPACE_PAIR_WIDTH), dtype=np.float32)
        self.current_map_version = 0

    def __len__(self) -> int:
        return len(self.valid_rows())

    @property
    def rows(self) -> np.ndarray:
        return self._rows

    def set_map_version(self, version: int) -> None:
        self.current_map_version = int(version)

    def valid_rows(self) -> np.ndarray:
        if not len(self._rows):
            return self._rows
        version = np.rint(self._rows[:, PAIR_MAP_VERSION_COLUMN]).astype(np.int64)
        return self._rows[version == self.current_map_version]

    def add(self, rows: np.ndarray) -> None:
        incoming = np.asarray(rows, dtype=np.float32).reshape(-1, WORKSPACE_PAIR_WIDTH)
        if not len(incoming):
            return
        merged = np.concatenate((self._rows, incoming), axis=0)
        # An ordered endpoint key retains local and global pairs separately.
        key = np.floor((merged[:, :6] + 0.5) / self.grid_size).astype(np.int32)
        _, reverse = np.unique(key[::-1], axis=0, return_index=True)
        keep = len(merged) - 1 - reverse
        keep.sort()
        if len(keep) > self.capacity:
            keep = keep[-self.capacity:]
        deduped = merged[keep].astype(np.float32, copy=False)
        # Keep independent source reservoirs.  Previously the pair replay was
        # only globally capped, so the very numerous depth shells displaced
        # free, hard-mined, and trajectory pairs before balanced sampling had
        # a chance to see them.
        source = np.rint(deduped[:, PAIR_SOURCE_COLUMN]).astype(np.int32)
        parts: list[np.ndarray] = []
        for kind, share in WORKSPACE_SOURCE_SHARES.items():
            group = deduped[source == int(kind)]
            quota = max(1, int(round(self.capacity * share)))
            if len(group) > quota:
                # Rows are appended in map/time order; retain the most recent
                # evidence within each source reservoir.
                group = group[-quota:]
            parts.append(group)
        self._rows = np.concatenate(parts, axis=0).astype(np.float32, copy=False)

    def sample_indices(self, count: int) -> np.ndarray:
        rows = self.valid_rows()
        if not len(rows):
            return np.zeros((0,), dtype=np.int64)
        source = np.rint(rows[:, PAIR_SOURCE_COLUMN]).astype(np.int32)
        result: list[np.ndarray] = []
        requested = max(1, int(count))
        available = [
            (kind, float(share), np.flatnonzero(source == int(kind)))
            for kind, share in WORKSPACE_SOURCE_SHARES.items()
            if np.any(source == int(kind))
        ]
        if not available:
            return np.zeros((0,), dtype=np.int64)
        # Renormalize only across sources that currently exist.  Filling a
        # missing hard/trajectory quota from the global replay silently made
        # shell pairs dominate more than half of every optimizer batch.
        weight_sum = sum(share for _kind, share, _pool in available)
        allocation = np.asarray(
            [requested * share / max(weight_sum, 1.0e-9) for _kind, share, _pool in available]
        )
        take = np.floor(allocation).astype(np.int64)
        remainder = requested - int(np.sum(take))
        if remainder > 0:
            order = np.argsort(-(allocation - take))
            take[order[:remainder]] += 1
        for amount, (_kind, _share, pool) in zip(take, available):
            if amount:
                result.append(np.random.choice(pool, int(amount), replace=amount > len(pool)))
        out = np.concatenate(result).astype(np.int64, copy=False)
        return out[np.random.permutation(len(out))]

    def source_counts(self) -> dict[str, int]:
        rows = self.valid_rows()
        source = (
            np.rint(rows[:, PAIR_SOURCE_COLUMN]).astype(np.int32)
            if len(rows) else np.zeros((0,), dtype=np.int32)
        )
        return {
            kind.name.lower(): int(np.count_nonzero(source == int(kind)))
            for kind in WorkspaceSampleSource
        }


@dataclass
class WorkspaceCertificationMetrics:
    low_clearance_states: int
    low_clearance_false_free_rate: float
    route_attempts: int
    route_acceptance_rate: float
    accepted_goal_reach_rate: float
    accepted_collision_free_rate: float
    scene_version_match: bool
    direct_edge_median_ms: float
    planning_p95_ms: float
    route_requested: int = 0
    route_free_states: int = 0

    @property
    def passed(self) -> bool:
        return (
            self.low_clearance_states >= 1000
            and self.low_clearance_false_free_rate <= 0.02
            and self.route_attempts >= 200
            and self.route_acceptance_rate >= 0.60
            and self.accepted_goal_reach_rate >= 0.95
            and self.accepted_collision_free_rate >= 0.95
            and self.scene_version_match
        )


def workspace_bounds(voxel_map: SparseVoxelMap) -> tuple[np.ndarray, np.ndarray]:
    """Return isotropic normalization bounds for the ROI and approach region.

    Arrival time uses an ordinary Euclidean norm in normalized coordinates.
    Per-axis min/max scaling therefore changes the physical metric unless all
    three spans are equal. Pad the shorter axes about their centers so one
    normalized step always represents the same number of metres.
    """
    if voxel_map.roi_min is None or voxel_map.roi_max is None:
        keys = voxel_map.occupied | voxel_map.free
        if not keys:
            raise ValueError("Workspace bounds require an ROI or at least one known voxel")
        points = np.asarray([voxel_map._center(key) for key in keys], dtype=np.float64)
        lo, hi = points.min(axis=0), points.max(axis=0)
    else:
        padding = float(voxel_map.approach_envelope_m)
        lo = np.asarray(voxel_map.roi_min, dtype=np.float64) - padding
        hi = np.asarray(voxel_map.roi_max, dtype=np.float64) + padding
    hi = np.maximum(hi, lo + float(voxel_map.voxel_size))
    center = 0.5 * (lo + hi)
    span = max(float(np.max(hi - lo)), float(voxel_map.voxel_size))
    lo = center - 0.5 * span
    hi = center + 0.5 * span
    return lo.astype(np.float32), hi.astype(np.float32)


def normalize_workspace_xyz(xyz: np.ndarray, bounds: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    values = np.asarray(xyz, dtype=np.float32).reshape(-1, 3)
    lo, hi = (np.asarray(v, dtype=np.float32).reshape(3) for v in bounds)
    return np.clip((values - lo) / np.maximum(hi - lo, 1.0e-6) - 0.5, -0.5, 0.5)


def denormalize_workspace_xyz(xyz_normalized: np.ndarray, bounds: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    values = np.asarray(xyz_normalized, dtype=np.float32).reshape(-1, 3)
    lo, hi = (np.asarray(v, dtype=np.float32).reshape(3) for v in bounds)
    return lo + (values + 0.5) * (hi - lo)


def normalize_workspace_normals(
    normals_xyz: np.ndarray, bounds: tuple[np.ndarray, np.ndarray]
) -> np.ndarray:
    """Transform metric-space directions to normalized-coordinate gradients."""
    values = np.asarray(normals_xyz, dtype=np.float32).reshape(-1, 3)
    lo, hi = (np.asarray(v, dtype=np.float32).reshape(3) for v in bounds)
    transformed = values * (hi - lo)[None, :]
    return np.divide(
        transformed,
        np.maximum(np.linalg.norm(transformed, axis=1, keepdims=True), 1.0e-8),
    ).astype(np.float32, copy=False)


def make_workspace_state_rows(
    normalized_xyz: np.ndarray,
    clearance_m: np.ndarray,
    speed_label: np.ndarray,
    clearance_normal_xyz: np.ndarray,
    unsafe_label: np.ndarray,
    sample_source: WorkspaceSampleSource | int | np.ndarray,
    map_version: int | np.ndarray,
) -> np.ndarray:
    xyz = np.asarray(normalized_xyz, dtype=np.float32).reshape(-1, 3)
    count = len(xyz)
    normal = np.asarray(clearance_normal_xyz, dtype=np.float32).reshape(count, 3)

    def col(value) -> np.ndarray:
        return np.broadcast_to(np.asarray(value, dtype=np.float32), (count,)).reshape(-1, 1)

    rows = np.concatenate(
        (xyz, col(clearance_m), col(speed_label), normal, col(unsafe_label),
         col(sample_source), col(map_version)), axis=1
    )
    if not np.all(np.isfinite(rows)):
        raise ValueError("Workspace replay rows must be finite")
    rows[:, XYZ_SLICE] = np.clip(rows[:, XYZ_SLICE], -0.5, 0.5)
    rows[:, SPEED_COLUMN] = np.clip(rows[:, SPEED_COLUMN], 0.0, 1.0)
    rows[:, UNSAFE_COLUMN] = np.clip(rows[:, UNSAFE_COLUMN], 0.0, 1.0)
    return rows.astype(np.float32, copy=False)


def workspace_pair_endpoint_rows(pair_rows: np.ndarray) -> np.ndarray:
    """Return the two endpoint state views of workspace-v2 pair rows."""
    pairs = np.asarray(pair_rows, dtype=np.float32).reshape(-1, WORKSPACE_PAIR_WIDTH)
    if not len(pairs):
        return np.zeros((0, WORKSPACE_STATE_WIDTH), dtype=np.float32)
    source = pairs[:, PAIR_SOURCE_COLUMN]
    version = pairs[:, PAIR_MAP_VERSION_COLUMN]
    unsafe0 = pairs[:, PAIR_CLEARANCE0_COLUMN] <= 0.0
    unsafe1 = pairs[:, PAIR_CLEARANCE1_COLUMN] <= 0.0
    row0 = make_workspace_state_rows(
        pairs[:, PAIR_X0_SLICE], pairs[:, PAIR_CLEARANCE0_COLUMN],
        pairs[:, PAIR_SPEED0_COLUMN], pairs[:, PAIR_NORMAL0_SLICE], unsafe0,
        source, version,
    )
    row1 = make_workspace_state_rows(
        pairs[:, PAIR_X1_SLICE], pairs[:, PAIR_CLEARANCE1_COLUMN],
        pairs[:, PAIR_SPEED1_COLUMN], pairs[:, PAIR_NORMAL1_SLICE], unsafe1,
        source, version,
    )
    return np.concatenate((row0, row1), axis=0)


def depth_contact_workspace_pairs(
    voxel_map: SparseVoxelMap,
    ray_rows: np.ndarray,
    *,
    camera_radius_m: float = 0.03,
    clearance_scale_m: float = 0.10,
    bounds: tuple[np.ndarray, np.ndarray] | None = None,
    max_rays: int = 65_536,
    stratified_free_samples_per_ray: int = 4,
    seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Create true 3-D contact-supervised pairs from accumulated depth rays.

    Only ray interiors and measured surface hits are labelled. Unobserved
    voxels are deliberately absent: unknown-space rejection belongs to the
    coverage mask, not to the learned obstacle surface.
    """
    started = time.perf_counter()
    rays = np.asarray(ray_rows, dtype=np.float32).reshape(-1, WorkspaceDepthRayReplay.WIDTH)
    occupied_xyz = voxel_map.occupied_points()
    if bounds is None:
        bounds = workspace_bounds(voxel_map)
    if not len(rays) or not len(occupied_xyz):
        empty_pairs = np.zeros((0, WORKSPACE_PAIR_WIDTH), dtype=np.float32)
        empty_states = np.zeros((0, WORKSPACE_STATE_WIDTH), dtype=np.float32)
        return empty_pairs, empty_states, {
            "depth_rays": float(len(rays)), "surface_points": float(len(occupied_xyz)),
            "states": 0.0, "pairs": 0.0,
            "ms": float((time.perf_counter() - started) * 1.0e3),
        }

    rng = np.random.default_rng(int(voxel_map.map_version if seed is None else seed))
    if len(rays) > max(1, int(max_rays)):
        rays = rays[rng.choice(len(rays), int(max_rays), replace=False)]
    # A later free-space ray may clear an earlier noisy endpoint. Only retain
    # historical depth contacts whose current fused voxel is still occupied.
    hit_keys = np.floor(rays[:, 3:6] / float(voxel_map.voxel_size)).astype(np.int64)
    active_hit = np.fromiter(
        (tuple(int(v) for v in key) in voxel_map.occupied for key in hit_keys),
        dtype=bool, count=len(hit_keys),
    )
    rays = rays[active_hit]
    if not len(rays):
        empty_pairs = np.zeros((0, WORKSPACE_PAIR_WIDTH), dtype=np.float32)
        empty_states = np.zeros((0, WORKSPACE_STATE_WIDTH), dtype=np.float32)
        return empty_pairs, empty_states, {
            "depth_rays": 0.0, "surface_points": 0.0, "states": 0.0, "pairs": 0.0,
            "ms": float((time.perf_counter() - started) * 1.0e3),
        }
    # Raw self-filtered depth hits preserve substantially more geometry than
    # the 20 mm occupancy centers. Quantize only at 2 mm to control KD-tree
    # size and sensor noise.
    surface_key = np.round(rays[:, 3:6] / 0.002).astype(np.int64)
    _, surface_index = np.unique(surface_key, axis=0, return_index=True)
    surface_xyz = rays[np.sort(surface_index), 3:6]
    origin = rays[:, 0:3]
    hit = rays[:, 3:6]
    vector = hit - origin
    length = np.linalg.norm(vector, axis=1)
    good_ray = np.isfinite(length) & (length > max(0.04, float(camera_radius_m)))
    origin, hit, vector, length = origin[good_ray], hit[good_ray], vector[good_ray], length[good_ray]
    if not len(hit):
        return depth_contact_workspace_pairs(
            voxel_map, np.zeros((0, WorkspaceDepthRayReplay.WIDTH), dtype=np.float32),
            camera_radius_m=camera_radius_m, clearance_scale_m=clearance_scale_m,
            bounds=bounds, max_rays=max_rays, seed=seed,
        )
    direction = vector / length[:, None]

    xyz_parts: list[np.ndarray] = []
    source_parts: list[np.ndarray] = []
    surface_normal_parts: list[np.ndarray] = []

    # Exact measured hits anchor zero clearance. The outward direction toward
    # the observing camera is a robust depth-derived normal before multi-view
    # nearest-contact refinement.
    xyz_parts.append(hit)
    source_parts.append(np.full(len(hit), int(WorkspaceSampleSource.SURFACE), np.int32))
    surface_normal_parts.append(-direction)

    # Dense, metric offsets in front of the measured surface. Cycling all
    # offsets across the ray set gives balanced 5/10/20/30/50/100 mm shells
    # without materializing the full ROI grid.
    offsets = np.asarray([0.005, 0.010, 0.020, 0.030, 0.050, 0.100], dtype=np.float32)
    for offset in offsets:
        use = length > float(offset + 0.01)
        xyz_parts.append(hit[use] - float(offset) * direction[use])
        source_parts.append(np.full(np.count_nonzero(use), int(WorkspaceSampleSource.BOUNDARY_SHELL), np.int32))
        surface_normal_parts.append(-direction[use])

    # Algorithm 1 / Sec. IV-E1 samples m stratified points along every sensed
    # ray.  One uniform point per ray left large visible volumes unsupported
    # and made workspace routing depend on a very sparse accidental draw.
    # Keep the broad samples outside the inflated surface shell; the explicit
    # metric offsets above densely supervise that shell on both sides of the
    # camera-clearance threshold.
    strata = max(1, int(stratified_free_samples_per_ray))
    alpha_lo = np.clip((float(camera_radius_m) + 0.01) / length, 0.01, 0.80)
    alpha_hi = np.clip(
        1.0 - (float(camera_radius_m) + 0.005) / length,
        alpha_lo + 1.0e-4,
        0.995,
    )
    span = np.maximum(alpha_hi - alpha_lo, 1.0e-4)
    for stratum in range(strata):
        jitter = rng.random(len(hit)).astype(np.float32)
        alpha = alpha_lo + span * (float(stratum) + jitter) / float(strata)
        xyz_parts.append(origin + alpha[:, None] * vector)
        source_parts.append(np.full(
            len(hit), int(WorkspaceSampleSource.FREE_INTERIOR), np.int32
        ))
        surface_normal_parts.append(-direction)

    query_xyz = np.concatenate(xyz_parts, axis=0).astype(np.float32, copy=False)
    source = np.concatenate(source_parts, axis=0)
    fallback_normal = np.concatenate(surface_normal_parts, axis=0).astype(np.float32, copy=False)

    lo, hi = (np.asarray(v, dtype=np.float32).reshape(3) for v in bounds)
    inside = np.all((query_xyz >= lo) & (query_xyz <= hi), axis=1)
    query_xyz, source, fallback_normal = query_xyz[inside], source[inside], fallback_normal[inside]

    # Every query above lies on a currently active measured ray. Do not require
    # its coarse voxel to be in ``free``: with 20 mm map voxels, the 5/10 mm
    # shell samples share a voxel with the surface and were previously erased.
    # Active-hit filtering above already removes rays invalidated by later map
    # fusion, while the coverage mask independently remains voxel-free-only.
    is_surface = source == int(WorkspaceSampleSource.SURFACE)

    surface_tree = cKDTree(np.asarray(surface_xyz, dtype=np.float32))
    distance, contact_index = surface_tree.query(query_xyz, k=1, workers=-1)
    contact_xyz = np.asarray(surface_xyz, dtype=np.float32)[np.asarray(contact_index, dtype=np.int64)]
    delta = query_xyz - contact_xyz
    delta_norm = np.linalg.norm(delta, axis=1, keepdims=True)
    normal = np.divide(delta, np.maximum(delta_norm, 1.0e-8))
    use_fallback = delta_norm[:, 0] < 1.0e-6
    normal[use_fallback] = fallback_normal[use_fallback]
    clearance = distance.astype(np.float32) - float(camera_radius_m)
    clearance[is_surface] = -float(camera_radius_m)
    speed = np.clip(clearance / max(1.0e-6, float(clearance_scale_m)), 0.0, 1.0).astype(np.float32)

    xyz_n = normalize_workspace_xyz(query_xyz, bounds)
    contact_n = normalize_workspace_xyz(contact_xyz, bounds)
    # The model differentiates with respect to normalized XYZ, not metres.
    # For x_n=(x-lo)/(hi-lo)-0.5, grad_{x_n} d = (hi-lo)*grad_x d.
    # Comparing a physical-space unit normal directly with that gradient was
    # incorrect whenever the workspace spans differed by axis (as they do in
    # the cabinet scene). Store the direction in normalized coordinates.
    normalized_normal = normalize_workspace_normals(normal, bounds)
    states = make_workspace_state_rows(
        xyz_n, clearance, speed, normalized_normal, clearance <= 0.0, source,
        voxel_map.map_version,
    )

    navigable = np.flatnonzero((speed >= 0.20) & (source != int(WorkspaceSampleSource.SURFACE)))
    near = np.flatnonzero(speed < 0.50)
    if len(navigable) < 2:
        empty_pairs = np.zeros((0, WORKSPACE_PAIR_WIDTH), dtype=np.float32)
        return empty_pairs, states, {
            "depth_rays": float(len(rays)), "surface_points": float(len(surface_xyz)),
            "states": float(len(states)), "pairs": 0.0,
            "ms": float((time.perf_counter() - started) * 1.0e3),
        }

    # Half local and half global pairs. Local pairs teach smooth gradients;
    # global pairs teach topology and long-range direction. Near-surface
    # endpoints are included only when paired with supported free space.
    nav_xyz = query_xyz[navigable]
    nav_tree = cKDTree(nav_xyz)
    k = min(8, len(nav_xyz))
    _dist, neighbor = nav_tree.query(nav_xyz, k=k, workers=-1)
    neighbor = np.asarray(neighbor, dtype=np.int64).reshape(len(nav_xyz), k)
    local_slot = rng.integers(1 if k > 1 else 0, k, len(nav_xyz))
    local0 = navigable
    local1 = navigable[neighbor[np.arange(len(nav_xyz)), local_slot]]
    global0 = navigable
    global1 = np.roll(navigable, int(rng.integers(1, len(navigable))))
    first = [local0, global0]
    second = [local1, global1]
    if len(near):
        count = min(len(near), len(navigable))
        first.append(near[rng.choice(len(near), count, replace=False)])
        second.append(navigable[rng.choice(len(navigable), count, replace=count > len(navigable))])
    i0 = np.concatenate(first)
    i1 = np.concatenate(second)

    pair_source = np.maximum(source[i0], source[i1]).astype(np.float32)
    pairs = np.concatenate((
        xyz_n[i0], xyz_n[i1], contact_n[i0], contact_n[i1],
        clearance[i0, None], clearance[i1, None],
        speed[i0, None], speed[i1, None],
        normalized_normal[i0], normalized_normal[i1],
        pair_source[:, None],
        np.full((len(i0), 1), float(voxel_map.map_version), dtype=np.float32),
    ), axis=1).astype(np.float32, copy=False)
    if pairs.shape[1] != WORKSPACE_PAIR_WIDTH or not np.all(np.isfinite(pairs)):
        raise ValueError("Invalid workspace-v2 contact pair rows")
    elapsed = max(1.0e-9, time.perf_counter() - started)
    return pairs, states, {
        "depth_rays": float(len(rays)), "surface_points": float(len(surface_xyz)),
        "states": float(len(states)), "pairs": float(len(pairs)),
        "surface_states": float(np.count_nonzero(source == int(WorkspaceSampleSource.SURFACE))),
        "shell_states": float(np.count_nonzero(source == int(WorkspaceSampleSource.BOUNDARY_SHELL))),
        "free_states": float(np.count_nonzero(source == int(WorkspaceSampleSource.FREE_INTERIOR))),
        "stratified_free_samples_per_ray": float(strata),
        "labels_per_second": float(len(states) / elapsed), "ms": float(elapsed * 1.0e3),
    }


class WorkspaceReplay:
    """Deduplicated workspace replay with independent source reservoirs."""

    def __init__(self, capacity: int = 300_000, grid_size: float = 0.005):
        self.capacity = max(1, int(capacity))
        self.grid_size = max(1.0e-6, float(grid_size))
        self._rows = np.zeros((0, WORKSPACE_STATE_WIDTH), dtype=np.float32)
        self.current_map_version = 0

    @property
    def rows(self) -> np.ndarray:
        return self._rows

    def __len__(self) -> int:
        return len(self._rows)

    def set_map_version(self, version: int) -> None:
        self.current_map_version = int(version)

    def valid_rows(self) -> np.ndarray:
        if not len(self._rows):
            return self._rows
        version = np.rint(self._rows[:, MAP_VERSION_COLUMN]).astype(np.int64)
        return self._rows[version == self.current_map_version]

    def stale_rows(self) -> np.ndarray:
        if not len(self._rows):
            return self._rows
        version = np.rint(self._rows[:, MAP_VERSION_COLUMN]).astype(np.int64)
        return self._rows[version != self.current_map_version]

    def limit_stale(self, max_rows: int) -> tuple[int, int]:
        valid = self.valid_rows()
        stale = self.stale_rows()
        keep = min(len(stale), max(0, int(max_rows)))
        if len(stale) > keep:
            stale = stale[np.random.choice(len(stale), size=keep, replace=False)]
        discarded = max(0, len(self._rows) - len(valid) - len(stale))
        self._rows = np.concatenate((valid, stale), axis=0).astype(np.float32, copy=False)
        return int(len(stale)), int(discarded)

    @staticmethod
    def _prefer(candidate: np.ndarray, incumbent: np.ndarray) -> bool:
        cv = int(round(float(candidate[MAP_VERSION_COLUMN])))
        iv = int(round(float(incumbent[MAP_VERSION_COLUMN])))
        if cv != iv:
            return cv > iv
        ch = int(round(float(candidate[SOURCE_COLUMN]))) in (
            int(WorkspaceSampleSource.MODEL_HARD), int(WorkspaceSampleSource.TRAJECTORY)
        )
        ih = int(round(float(incumbent[SOURCE_COLUMN]))) in (
            int(WorkspaceSampleSource.MODEL_HARD), int(WorkspaceSampleSource.TRAJECTORY)
        )
        if ch != ih:
            return ch
        return float(candidate[CLEARANCE_COLUMN]) < float(incumbent[CLEARANCE_COLUMN])

    def add(self, rows: np.ndarray) -> None:
        incoming = np.asarray(rows, dtype=np.float32)
        if incoming.ndim != 2 or incoming.shape[1] != WORKSPACE_STATE_WIDTH:
            raise ValueError(f"Expected workspace replay rows [N,{WORKSPACE_STATE_WIDTH}]")
        if not len(incoming):
            return
        merged = np.concatenate((self._rows, incoming), axis=0)
        keys = np.floor((merged[:, XYZ_SLICE] + 0.5) / self.grid_size).astype(np.int32)
        selected: dict[tuple[int, int, int], int] = {}
        for index, key_values in enumerate(keys):
            key = tuple(int(v) for v in key_values)
            old = selected.get(key)
            if old is None or self._prefer(merged[index], merged[old]):
                selected[key] = index
        deduped = merged[np.fromiter(selected.values(), dtype=np.int64)]
        source = np.rint(deduped[:, SOURCE_COLUMN]).astype(np.int32)
        parts: list[np.ndarray] = []
        for kind, share in WORKSPACE_SOURCE_SHARES.items():
            group = deduped[source == int(kind)]
            quota = max(1, int(round(self.capacity * share)))
            if len(group) > quota:
                # Prefer recent, low-clearance evidence within each reservoir.
                order = np.lexsort((group[:, CLEARANCE_COLUMN], -group[:, MAP_VERSION_COLUMN]))
                group = group[order[:quota]]
            parts.append(group)
        self._rows = np.concatenate(parts, axis=0).astype(np.float32, copy=False)

    def sample_learning_balanced_indices(self, count: int) -> np.ndarray:
        data = self.valid_rows()
        if not len(data) or count <= 0:
            return np.zeros((0,), dtype=np.int64)
        source = np.rint(data[:, SOURCE_COLUMN]).astype(np.int32)
        selected: list[np.ndarray] = []
        remaining = int(count)
        for index, (kind, share) in enumerate(WORKSPACE_SOURCE_SHARES.items()):
            pool = np.flatnonzero(source == int(kind))
            if not len(pool):
                continue
            take = remaining if index == len(WORKSPACE_SOURCE_SHARES) - 1 else int(round(count * share))
            take = max(0, min(take, len(pool) * 4))
            if take:
                selected.append(np.random.choice(pool, size=take, replace=take > len(pool)))
                remaining -= take
        if remaining > 0:
            selected.append(np.random.choice(len(data), size=remaining, replace=remaining > len(data)))
        result = np.concatenate(selected).astype(np.int64, copy=False)
        return result[np.random.permutation(len(result))]

    def sample_source_counts(self) -> dict[str, int]:
        values = np.rint(self.valid_rows()[:, SOURCE_COLUMN]).astype(np.int32)
        return {kind.name.lower(): int(np.count_nonzero(values == int(kind))) for kind in WorkspaceSampleSource}

    def source_counts(self, valid_only: bool = True) -> dict[str, int]:
        data = self.valid_rows() if valid_only else self._rows
        values = np.rint(data[:, SOURCE_COLUMN]).astype(np.int32) if len(data) else np.zeros((0,), dtype=np.int32)
        return {kind.name.lower(): int(np.count_nonzero(values == int(kind))) for kind in WorkspaceSampleSource}
