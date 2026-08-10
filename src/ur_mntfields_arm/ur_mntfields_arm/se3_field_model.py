"""Adapt SE(3) pose pairs to the unchanged NTFields network and optimizer."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from ur_mntfields_arm.se3_dataset import (
    PAIR_POSE0_SLICE,
    PAIR_POSE1_SLICE,
    PAIR_SPEED0_COLUMN,
    PAIR_SPEED1_COLUMN,
    PAIR_TWIST_NORMAL0_SLICE,
    PAIR_TWIST_NORMAL1_SLICE,
    validate_se3_pairs,
)
from ur_mntfields_arm.se3_representation import (
    SE3_FEATURE_WIDTH,
    normalize_pose_features,
    twist_normal_to_feature_normal,
)
from ur_mntfields_arm.tb_core.model_base import Model


SE3_ARCHITECTURE_VERSION = "mntfields_tb_se3_pose_v1"


def infer_position_bounds(pairs: np.ndarray, padding_m: float = 0.02) -> np.ndarray:
    """Infer stable xyz normalization bounds from both pair endpoints."""
    value = validate_se3_pairs(pairs)
    xyz = np.concatenate(
        (value[:, PAIR_POSE0_SLICE][:, :3], value[:, PAIR_POSE1_SLICE][:, :3]), axis=0
    )
    low = np.min(xyz, axis=0) - float(padding_m)
    high = np.max(xyz, axis=0) + float(padding_m)
    return np.stack((low, high)).astype(np.float32)


def adapt_se3_pairs_for_model(pairs: np.ndarray, bounds: np.ndarray) -> np.ndarray:
    """Convert versioned pose pairs into the existing NTFields batch layout."""
    value = validate_se3_pairs(pairs)
    pose0 = normalize_pose_features(value[:, PAIR_POSE0_SLICE], bounds)
    pose1 = normalize_pose_features(value[:, PAIR_POSE1_SLICE], bounds)
    normal0 = np.asarray([
        twist_normal_to_feature_normal(pose, normal, bounds)
        for pose, normal in zip(value[:, PAIR_POSE0_SLICE], value[:, PAIR_TWIST_NORMAL0_SLICE])
    ])
    normal1 = np.asarray([
        twist_normal_to_feature_normal(pose, normal, bounds)
        for pose, normal in zip(value[:, PAIR_POSE1_SLICE], value[:, PAIR_TWIST_NORMAL1_SLICE])
    ])
    speed = value[:, [PAIR_SPEED0_COLUMN, PAIR_SPEED1_COLUMN]]
    return np.concatenate((pose0, pose1, speed, normal0, normal1), axis=1).astype(np.float32)


class SE3FieldModel:
    """Own an unchanged MNTFields-TB network configured for 9D pose features."""

    def __init__(self, model_dir: str | Path, bounds: np.ndarray, device: str = "cuda:0"):
        """Initialize the existing network without altering its architecture."""
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.bounds = np.asarray(bounds, dtype=np.float32).reshape(2, 3)
        self.model = Model(
            folder=str(self.model_dir),
            dim=SE3_FEATURE_WIDTH,
            B_scale=0.2,
            device=device,
            lr=5.0e-4,
            network_variant="mntfields_tb",
            factorized_arrival_time=False,
            td_loss_weight=0.01,
            speed_loss_weight=0.01,
            normal_loss_weight=0.0,
        )
        self.loss_history: list[float] = []

    def train_pairs(
        self,
        pairs: np.ndarray,
        epochs: int,
        batch_size: int,
        seed: int = 7,
        progress_callback=None,
    ) -> float:
        """Train for a fixed number of shuffled offline optimizer updates."""
        adapted = adapt_se3_pairs_for_model(pairs, self.bounds)
        rng = np.random.default_rng(seed)
        last_loss = float("nan")
        for epoch in range(max(0, int(epochs))):
            take = min(max(1, int(batch_size)), len(adapted))
            indices = rng.choice(len(adapted), size=take, replace=False)
            tensor = torch.from_numpy(adapted[indices])
            result = self.model.train_batch(tensor)
            if result is not None:
                last_loss = float(result)
                self.loss_history.append(last_loss)
            if progress_callback is not None:
                progress_callback(epoch + 1, last_loss)
        return last_loss

    def save_checkpoint(self, path: str | Path) -> Path:
        """Save network weights with SE(3)-specific compatibility metadata."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "architecture_version": SE3_ARCHITECTURE_VERSION,
                "feature_dim": SE3_FEATURE_WIDTH,
                "network_variant": "mntfields_tb",
                "position_bounds": self.bounds,
                "B": self.model.B.detach().cpu(),
                "network_state_dict": self.model.network.state_dict(),
                "optimizer_state_dict": self.model.optimizer.state_dict(),
                "epoch": self.model.epoch,
                "loss_history": self.loss_history,
            },
            target,
        )
        return target

    def load_checkpoint(self, path: str | Path) -> None:
        """Restore weights and the Fourier matrix that defines their inputs."""
        payload = torch.load(Path(path), map_location=self.model.device, weights_only=False)
        if payload.get("architecture_version") != SE3_ARCHITECTURE_VERSION:
            raise RuntimeError("Checkpoint is not compatible with the SE(3) pose field")
        if int(payload.get("feature_dim", -1)) != SE3_FEATURE_WIDTH:
            raise RuntimeError("Checkpoint has an incompatible SE(3) feature width")
        if "B" not in payload:
            raise RuntimeError("SE(3) checkpoint is missing its Fourier feature matrix B")
        self.bounds = np.asarray(payload["position_bounds"], dtype=np.float32).reshape(2, 3)
        self.model.B = payload["B"].to(self.model.device).float()
        self.model.network.B = self.model.B.T.to(self.model.device)
        self.model.network._fourier_w = 2.0 * np.pi * self.model.network.B
        self.model.network.load_state_dict(payload["network_state_dict"])
        if payload.get("optimizer_state_dict") is not None:
            self.model.optimizer.load_state_dict(payload["optimizer_state_dict"])
        self.model.epoch = int(payload.get("epoch", 0))
        self.loss_history = [float(item) for item in payload.get("loss_history", [])]
        self.model.network.eval()
