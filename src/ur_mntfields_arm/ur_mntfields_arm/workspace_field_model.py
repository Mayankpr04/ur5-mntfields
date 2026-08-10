"""Three-dimensional camera-workspace neural field.

The class deliberately mirrors only the stable public surface needed by the
workspace trainer and planner.  It does not alter ``ArmFieldModel`` or its
six-dimensional checkpoint format.
"""
from __future__ import annotations

from pathlib import Path
import json

import numpy as np
import torch
from scipy.spatial import cKDTree

from ur_mntfields_arm.online_training import calibrate_conservative_speed
from ur_mntfields_arm.tb_core.model_base import Model
from ur_mntfields_arm.workspace_training import (
    CLEARANCE_COLUMN,
    NORMAL_SLICE,
    SPEED_COLUMN,
    UNSAFE_COLUMN,
    WORKSPACE_STATE_WIDTH,
    WORKSPACE_PAIR_WIDTH,
    PAIR_MAP_VERSION_COLUMN,
    PAIR_NORMAL0_SLICE,
    PAIR_NORMAL1_SLICE,
    PAIR_SOURCE_COLUMN,
    PAIR_SPEED0_COLUMN,
    PAIR_SPEED1_COLUMN,
    PAIR_X0_SLICE,
    PAIR_X1_SLICE,
    XYZ_SLICE,
    WorkspaceDepthRayReplay,
    WorkspacePairReplay,
    WorkspaceReplay,
    WorkspaceSampleSource,
    workspace_pair_endpoint_rows,
)


WORKSPACE_ARCHITECTURE_VERSION = "mntfields_tb_workspace_xyz_v4"
COMPATIBLE_WORKSPACE_ARCHITECTURE_VERSIONS = {
    WORKSPACE_ARCHITECTURE_VERSION,
    "mntfields_tb_workspace_xyz_v3",
}


class WorkspaceFieldModel:
    dim = 3

    def __init__(
        self,
        model_dir: str,
        *,
        device: str = "cuda:0",
        replay_capacity: int = 300_000,
        minibatch_size: int = 4096,
        state_clearance_loss_weight: float = 1.0,
        unsafe_loss_weight: float = 0.5,
        shell_normal_loss_weight: float = 0.1,
        false_free_loss_weight: float = 2.0,
        consistency_loss_weight: float = 0.01,
        td_loss_weight: float = 0.01,
        xyz_bounds: tuple[np.ndarray, np.ndarray] | None = None,
    ):
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.device = device if torch.cuda.is_available() else "cpu"
        self.loss_config = {
            "td_loss_weight": float(td_loss_weight),
            "speed_loss_weight": 0.01,
            "normal_loss_weight": float(shell_normal_loss_weight) * 0.01,
            "near_obstacle_loss_weight": 4.0,
            "log_speed_loss_weight": 0.02,
            "low_speed_threshold": 0.20,
            "low_speed_pred_max": 0.20,
            "low_speed_penalty_weight": 0.05,
        }
        self.model = Model(
            folder=str(self.model_dir), dim=3, B_scale=4.0, device=self.device,
            lr=5.0e-4,
            network_variant="mntfields_tb",
            factorized_arrival_time=False,
            **self.loss_config,
        )
        self.depth_ray_replay = WorkspaceDepthRayReplay()
        self.pair_replay = WorkspacePairReplay(capacity=replay_capacity)
        self.state_replay = WorkspaceReplay(capacity=replay_capacity)
        self.replay_capacity = int(replay_capacity)
        self.minibatch_size = max(2, int(minibatch_size))
        self.effective_minibatch_size = self.minibatch_size
        self.learning_rate = 5.0e-4
        self.replay_size = 0
        self.total_epochs_trained = 0
        self.last_checkpoint_epoch = 0
        self.last_train_batch_size = 0
        self.last_train_pair_count = 0
        self.last_train_source_counts: dict[str, int] = {}
        self.loss_history: list[float] = []
        self.last_diagnostics: dict[str, float] = {}
        self.calibration_margins: dict[str, float] = {}
        self.coverage_states = np.zeros((0, 3), dtype=np.float32)
        self.coverage_tree: cKDTree | None = None
        self.coverage_radius = 0.0
        self.shell_coverage_radius = 0.0
        self.free_coverage_radius = 0.0
        self.certification_passed = False
        self.checkpoint_metadata: dict[str, object] = {}
        self.xyz_bounds = None if xyz_bounds is None else (
            np.asarray(xyz_bounds[0], dtype=np.float32).reshape(3),
            np.asarray(xyz_bounds[1], dtype=np.float32).reshape(3),
        )

    def set_xyz_bounds(self, bounds: tuple[np.ndarray, np.ndarray]) -> None:
        self.xyz_bounds = (
            np.asarray(bounds[0], dtype=np.float32).reshape(3),
            np.asarray(bounds[1], dtype=np.float32).reshape(3),
        )

    def add_depth_observation(
        self, camera_origin_xyz: np.ndarray, surface_hits_xyz: np.ndarray, map_version: int
    ) -> int:
        return self.depth_ray_replay.add(camera_origin_xyz, surface_hits_xyz, map_version)

    def train_step(
        self, pair_rows: np.ndarray, epochs: int, *, state_rows: np.ndarray | None = None
    ) -> float | None:
        """Train from structured depth-contact pairs.

        State replay remains a derived view for coverage/calibration. Randomly
        pairing independent voxel rows is intentionally no longer supported.
        """
        values = np.asarray(pair_rows, dtype=np.float32)
        if values.ndim != 2 or values.shape[1] != WORKSPACE_PAIR_WIDTH or not len(values):
            return None
        version = int(np.max(np.rint(values[:, PAIR_MAP_VERSION_COLUMN])))
        self.pair_replay.set_map_version(version)
        self.pair_replay.add(values)
        endpoints = (
            workspace_pair_endpoint_rows(values)
            if state_rows is None else np.asarray(state_rows, dtype=np.float32).reshape(-1, WORKSPACE_STATE_WIDTH)
        )
        self.state_replay.set_map_version(version)
        self.state_replay.add(endpoints)
        self.replay_size = len(self.state_replay.valid_rows())
        pair_replay = self.pair_replay.valid_rows()
        if not len(pair_replay):
            return None
        pair_t = torch.from_numpy(np.ascontiguousarray(pair_replay)).to(
            self.device, dtype=torch.float32, non_blocking=True
        )
        last_loss = None
        steps = max(1, int(epochs))
        sampled_source_counts = {kind.name.lower(): 0 for kind in WorkspaceSampleSource}
        for _ in range(steps):
            indices = self.pair_replay.sample_indices(max(2, self.minibatch_size // 2))
            if not len(indices):
                continue
            pair_batch = pair_t.index_select(
                0, torch.from_numpy(indices).to(self.device, non_blocking=True)
            )
            pair_batch = pair_batch.index_select(
                0, torch.randperm(len(pair_batch), device=self.device)
            )
            sampled_source = torch.round(pair_batch[:, PAIR_SOURCE_COLUMN]).to(torch.int64)
            for kind in WorkspaceSampleSource:
                sampled_source_counts[kind.name.lower()] += int(
                    torch.count_nonzero(sampled_source == int(kind)).item()
                )
            count = len(pair_batch)
            pair_points = torch.cat((pair_batch[:, PAIR_X0_SLICE], pair_batch[:, PAIR_X1_SLICE]), dim=1)
            pair_targets = torch.stack((
                pair_batch[:, PAIR_SPEED0_COLUMN],
                pair_batch[:, PAIR_SPEED1_COLUMN],
            ), dim=1)
            pair_normals = torch.cat((
                pair_batch[:, PAIR_NORMAL0_SLICE],
                pair_batch[:, PAIR_NORMAL1_SLICE],
            ), dim=1)
            optimizer_rows = torch.cat((pair_points, pair_targets, pair_normals), dim=1)
            last_loss = self.model.train_batch(optimizer_rows)
            self.last_train_batch_size = int(2 * count)
            self.last_train_pair_count = int(count)
        self.total_epochs_trained += steps
        sampled_total = max(1, sum(sampled_source_counts.values()))
        self.last_train_source_counts = {
            name: count for name, count in sampled_source_counts.items()
        }
        self.last_diagnostics.update({
            f"train_share_{name}": float(count) / float(sampled_total)
            for name, count in sampled_source_counts.items()
        })
        if last_loss is not None:
            self.loss_history.append(float(last_loss))
        return None if last_loss is None else float(last_loss)

    def predict_normalized_state_geometry(
        self, xyz_batch: np.ndarray, batch_size: int = 8192
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compatibility query derived only from the learned travel-time field.

        Workspace v3 has no state-geometry or unsafe-classification head.
        Probe each state against short axis-aligned neighbors and use the
        median Eikonal speed as a goal-independent diagnostic estimate.
        Runtime route gating uses ``predict_normalized_pair_speeds`` directly.
        """
        xyz = np.asarray(xyz_batch, dtype=np.float32).reshape(-1, 3)
        if not len(xyz):
            empty = np.zeros((0,), dtype=np.float32)
            return empty, empty, empty
        probe_step = 0.02
        offsets = probe_step * np.vstack((np.eye(3), -np.eye(3))).astype(np.float32)
        start = np.repeat(np.clip(xyz, -0.5, 0.5), len(offsets), axis=0)
        goal = np.clip(start + np.tile(offsets, (len(xyz), 1)), -0.5, 0.5)
        probe_speed = self.predict_normalized_pair_speeds(
            start, goal, batch_size=batch_size
        ).reshape(len(xyz), len(offsets))
        speed = np.median(probe_speed, axis=1).astype(np.float32)
        unsafe_probability = np.zeros(len(speed), dtype=np.float32)
        margin = float(self.calibration_margins.get("global", 0.0))
        conservative = np.clip(speed - margin, 0.0, 1.0).astype(np.float32)
        return speed, unsafe_probability, conservative

    def predict_normalized_pair_speeds(
        self,
        start_normalized: np.ndarray,
        goal_normalized: np.ndarray,
        batch_size: int = 4096,
    ) -> np.ndarray:
        """Return speed at each start state conditioned on its paired goal."""
        start = np.asarray(start_normalized, dtype=np.float32).reshape(-1, 3)
        goal = np.asarray(goal_normalized, dtype=np.float32).reshape(-1, 3)
        count = min(len(start), len(goal))
        parts: list[np.ndarray] = []
        for begin in range(0, count, max(1, int(batch_size))):
            end = min(count, begin + max(1, int(batch_size)))
            pair = torch.from_numpy(np.ascontiguousarray(np.concatenate((
                start[begin:end], goal[begin:end],
            ), axis=1))).to(self.device, dtype=torch.float32)
            speed = self.model.function.Speed(pair).detach().cpu().numpy()
            parts.append(np.clip(speed, 0.0, 1.0).astype(np.float32))
        return np.concatenate(parts) if parts else np.zeros((0,), dtype=np.float32)

    def predict_travel_times(
        self, start_normalized: np.ndarray, goal_normalized: np.ndarray, batch_size: int = 4096
    ) -> np.ndarray:
        start = np.asarray(start_normalized, dtype=np.float32).reshape(-1, 3)
        goal = np.asarray(goal_normalized, dtype=np.float32).reshape(-1, 3)
        count = min(len(start), len(goal))
        parts: list[np.ndarray] = []
        for begin in range(0, count, max(1, int(batch_size))):
            end = min(count, begin + max(1, int(batch_size)))
            pair = torch.from_numpy(np.concatenate((start[begin:end], goal[begin:end]), axis=1)).to(self.device)
            parts.append(self.model.function.TravelTimes(pair).detach().cpu().numpy().astype(np.float32))
        return np.concatenate(parts) if parts else np.zeros((0,), dtype=np.float32)

    def gradient_rollout(
        self, start_normalized: np.ndarray, goal_normalized: np.ndarray,
        *, step_size: float = 0.015, max_steps: int = 256, tol: float = 0.015,
    ) -> np.ndarray:
        source = torch.as_tensor(start_normalized, dtype=torch.float32, device=self.device).reshape(3)
        target = torch.as_tensor(goal_normalized, dtype=torch.float32, device=self.device).reshape(3)
        pair = torch.cat((source, target), dim=0)
        start_points = [source.detach().clone()]
        goal_points = [target.detach().clone()]
        reached = bool(torch.linalg.vector_norm(source - target).item() <= tol)
        for _ in range(max(0, int(max_steps))):
            gradient = self.model.function.Gradient(pair[None, :])[0].detach()
            magnitudes = torch.linalg.vector_norm(gradient.reshape(2, 3), dim=1)
            if (
                not bool(torch.all(torch.isfinite(gradient)).item())
                or bool(torch.any(magnitudes < 1.0e-8).item())
            ):
                break
            with torch.no_grad():
                pair = pair.detach().clone()
                # Reference mNTFields rollout: update both ends with the full
                # -S^2 grad(T) vector. Do not normalize away its magnitude.
                pair.add_(float(step_size) * gradient)
                pair.clamp_(-0.5, 0.5)
                finite = bool(torch.all(torch.isfinite(pair)).item())
                reached_now = bool(
                    (torch.linalg.vector_norm(pair[:3] - pair[3:]) <= tol).item()
                )
            if not finite:
                break
            start_points.append(pair[:3].detach().clone())
            goal_points.append(pair[3:].detach().clone())
            if reached_now:
                reached = True
                break
        # Preserve the existing API contract: an unreached rollout must not
        # end at the requested goal merely because the reverse branch started
        # there. The planner uses the final point to distinguish convergence
        # from a partial field trace.
        points = (
            start_points + list(reversed(goal_points))
            if reached else start_points
        )
        result = torch.stack(points).cpu().numpy().astype(np.float32)
        return result[np.all(np.isfinite(result), axis=1)]

    def gradient_rollout_batch(
        self,
        start_normalized: np.ndarray,
        goal_normalized: np.ndarray,
        *,
        step_size: float = 0.015,
        max_steps: int = 256,
        tol: float = 0.015,
    ) -> list[np.ndarray]:
        """Vectorized field rollout for independent workspace routes."""
        start = np.asarray(start_normalized, dtype=np.float32).reshape(-1, 3)
        goal = np.asarray(goal_normalized, dtype=np.float32).reshape(-1, 3)
        count = min(len(start), len(goal))
        if count == 0:
            return []
        pair = torch.from_numpy(np.concatenate((start[:count], goal[:count]), axis=1)).to(
            self.device, dtype=torch.float32
        )
        start_paths: list[list[np.ndarray]] = [[start[i].copy()] for i in range(count)]
        goal_paths: list[list[np.ndarray]] = [[goal[i].copy()] for i in range(count)]
        active = torch.linalg.vector_norm(pair[:, :3] - pair[:, 3:], dim=1) > float(tol)
        reached = ~active
        for _ in range(max(0, int(max_steps))):
            active_index = torch.nonzero(active, as_tuple=False).flatten()
            if not len(active_index):
                break
            active_pair = pair.index_select(0, active_index)
            gradient = self.model.function.Gradient(active_pair).detach()
            magnitude = torch.linalg.vector_norm(gradient.reshape(-1, 2, 3), dim=2)
            finite = torch.all(torch.isfinite(gradient), dim=1) & torch.all(
                magnitude > 1.0e-8, dim=1
            )
            if not bool(torch.any(finite).item()):
                break
            with torch.no_grad():
                moved_index = active_index[finite]
                updated = pair[moved_index] + float(step_size) * gradient[finite]
                updated.clamp_(-0.5, 0.5)
                pair[moved_index] = updated
                now_reached = torch.linalg.vector_norm(
                    updated[:, :3] - updated[:, 3:], dim=1
                ) <= float(tol)
                invalid_index = active_index[~finite]
                active[invalid_index] = False
                active[moved_index[now_reached]] = False
                reached[moved_index[now_reached]] = True
            moved_cpu = moved_index.detach().cpu().numpy()
            updated_cpu = updated.detach().cpu().numpy().astype(np.float32)
            for route_index, point in zip(moved_cpu, updated_cpu):
                start_paths[int(route_index)].append(point[:3].copy())
                goal_paths[int(route_index)].append(point[3:].copy())
        output: list[np.ndarray] = []
        reached_cpu = reached.detach().cpu().numpy()
        for index, (forward, reverse) in enumerate(zip(start_paths, goal_paths)):
            points = (
                forward + list(reversed(reverse))
                if bool(reached_cpu[index]) else forward
            )
            route = np.asarray(points, dtype=np.float32).reshape(-1, 3)
            output.append(route[np.all(np.isfinite(route), axis=1)])
        return output

    def calibrate_state_geometry(self, rows: np.ndarray) -> dict[str, float]:
        values = np.asarray(rows, dtype=np.float32).reshape(-1, WORKSPACE_STATE_WIDTH)
        pred, _unsafe, _conservative = self.predict_normalized_state_geometry(values[:, XYZ_SLICE])
        self.calibration_margins = calibrate_conservative_speed(
            pred, values[:, SPEED_COLUMN], values[:, CLEARANCE_COLUMN]
        )
        return dict(self.calibration_margins)

    def set_coverage_support(self, states: np.ndarray, radius: float) -> None:
        values = np.unique(np.round(np.asarray(states, dtype=np.float32).reshape(-1, 3), 6), axis=0)
        self.coverage_states = values
        self.coverage_tree = cKDTree(values) if len(values) else None
        self.coverage_radius = float(np.clip(radius, 0.0, 0.08))
        self.shell_coverage_radius = self.coverage_radius
        self.free_coverage_radius = self.coverage_radius

    def evaluate_replay_diagnostics(self, max_rows: int = 4096) -> dict[str, float]:
        rows = self.state_replay.valid_rows()
        if len(rows) > max_rows:
            rows = rows[np.random.choice(len(rows), size=max_rows, replace=False)]
        if not len(rows):
            return {"diag_rows": 0.0}
        pred, unsafe, conservative = self.predict_normalized_state_geometry(rows[:, XYZ_SLICE])
        target = rows[:, SPEED_COLUMN]
        low = target <= 0.20
        free = target >= 0.50
        diagnostics = {
            "diag_rows": float(len(rows)),
            "speed_mae": float(np.mean(np.abs(pred - target))),
            "speed_corr": float(np.corrcoef(pred, target)[0, 1])
            if np.std(pred) > 1.0e-8 and np.std(target) > 1.0e-8 else 0.0,
            "low_target_overpred_frac": float(np.mean((conservative[low] >= 0.20) & (unsafe[low] < 0.10)))
            if np.any(low) else 0.0,
            "free_state_recall": float(np.mean((conservative[free] >= 0.20) & (unsafe[free] < 0.10)))
            if np.any(free) else 0.0,
            "low_target_count": float(np.count_nonzero(low)),
            "free_target_count": float(np.count_nonzero(free)),
        }
        # Audit the arrival-time gradient on the actual stored endpoint pairs,
        # in addition to the short-pair state probes above.
        pairs = self.pair_replay.valid_rows()
        if len(pairs) > max_rows:
            pairs = pairs[np.random.choice(len(pairs), size=max_rows, replace=False)]
        if len(pairs):
            pair_points = torch.from_numpy(np.ascontiguousarray(np.concatenate((
                pairs[:, PAIR_X0_SLICE], pairs[:, PAIR_X1_SLICE],
            ), axis=1))).to(self.device, dtype=torch.float32)
            _arrival, _tau, dtime, _mapped = self.model.function._arrival_with_gradient(
                pair_points, create_graph=False
            )
            time0, time1 = self.model.function._speed_from_time_gradient(dtime, self.dim)
            time_speed = torch.cat((time0, time1)).detach().cpu().numpy()
            time_target = np.concatenate((
                pairs[:, PAIR_SPEED0_COLUMN], pairs[:, PAIR_SPEED1_COLUMN],
            ))
            time_low = time_target <= 0.20
            time_free = time_target >= 0.50
            diagnostics.update({
                "time_speed_mae": float(np.mean(np.abs(time_speed - time_target))),
                "time_low_target_overpred_frac": float(np.mean(time_speed[time_low] >= 0.20))
                if np.any(time_low) else 0.0,
                "time_free_state_recall": float(np.mean(time_speed[time_free] >= 0.20))
                if np.any(time_free) else 0.0,
                "time_low_target_count": float(np.count_nonzero(time_low)),
            })
        self.last_diagnostics = diagnostics
        return diagnostics

    def save_checkpoint(self, path: str | Path, metadata: dict[str, object] | None = None) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        combined = dict(self.checkpoint_metadata)
        if metadata:
            combined.update(metadata)
        combined.setdefault("certification_passed", bool(self.certification_passed))
        if target.name == "weights_final.pt" and not bool(combined["certification_passed"]):
            raise RuntimeError("weights_final.pt may only be saved after workspace certification passes")
        bounds = self.xyz_bounds
        payload = {
            "network_state_dict": self.model.network.state_dict(),
            "optimizer_state_dict": self.model.optimizer.state_dict(),
            "B": self.model.B.detach().cpu(),
            "architecture_version": WORKSPACE_ARCHITECTURE_VERSION,
            "coordinate_space": "workspace_xyz",
            "training_representation": "depth_ray_closest_surface_contacts",
            "dim": 3,
            "loss_config": dict(self.loss_config),
            "loss_history": list(self.loss_history),
            "total_epochs_trained": int(self.total_epochs_trained),
            "state_source_counts": self.state_replay.source_counts(valid_only=True),
            "pair_source_counts": self.pair_replay.source_counts(),
            "last_train_source_counts": dict(self.last_train_source_counts),
            "calibration_margins": dict(self.calibration_margins),
            "coverage_states": torch.from_numpy(self.coverage_states),
            "coverage_radius": float(self.coverage_radius),
            "xyz_normalization_bounds": None if bounds is None else [bounds[0].tolist(), bounds[1].tolist()],
            **combined,
        }
        torch.save(payload, target)

    def load_checkpoint(self, path: str | Path, *, certified_execution: bool = False) -> None:
        payload = torch.load(Path(path), map_location=self.device)
        if (
            payload.get("coordinate_space") != "workspace_xyz"
            or payload.get("architecture_version")
            not in COMPATIBLE_WORKSPACE_ARCHITECTURE_VERSIONS
        ):
            raise RuntimeError(
                "Workspace mode requires a compatible mntfields_tb_workspace_xyz checkpoint; "
                "older workspace checkpoints use a different network and are incompatible"
            )
        if certified_execution and not bool(payload.get("certification_passed", False)):
            raise RuntimeError("Certified workspace execution requires certification_passed=true")
        B = payload.get("B")
        if B is not None:
            self.model.B = B.to(self.device).float()
            self.model.network.B = self.model.B.T.to(self.device)
            self.model.network._fourier_w = 2.0 * np.pi * self.model.network.B
        self.model.network.load_state_dict(payload["network_state_dict"])
        if payload.get("optimizer_state_dict") is not None:
            self.model.optimizer.load_state_dict(payload["optimizer_state_dict"])
        self.calibration_margins = dict(payload.get("calibration_margins", {}))
        self.total_epochs_trained = int(payload.get("total_epochs_trained", 0))
        self.loss_history = list(payload.get("loss_history", []))
        bounds = payload.get("xyz_normalization_bounds")
        if bounds is not None:
            self.set_xyz_bounds((np.asarray(bounds[0]), np.asarray(bounds[1])))
        coverage = payload.get("coverage_states", np.zeros((0, 3), dtype=np.float32))
        if torch.is_tensor(coverage):
            coverage = coverage.cpu().numpy()
        self.set_coverage_support(coverage, float(payload.get("coverage_radius", 0.0)))
        self.certification_passed = bool(payload.get("certification_passed", False))
        ignored = {"network_state_dict", "optimizer_state_dict", "B", "loss_config", "loss_history", "coverage_states"}
        self.checkpoint_metadata = {key: value for key, value in payload.items() if key not in ignored}

    def save_loss_plot(self, plot_path: str | Path) -> None:
        # Keep matplotlib out of the online hot path unless the final artifact
        # is requested.
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        target = Path(plot_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        plt.figure(figsize=(8, 4))
        plt.plot(self.loss_history)
        plt.xlabel("Train step")
        plt.ylabel("Loss")
        plt.title("Workspace field training loss")
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(target, dpi=150)
        plt.close()

    def save_metadata_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.checkpoint_metadata, indent=2, default=str))

    def save_replay_diagnostic_plots(self, *args, **kwargs) -> list[Path]:
        # Workspace diagnostics are scalar and 3-D; the old joint-slice plots
        # are intentionally not generated for this backend.
        return []
