"""Versioned row definitions and file I/O for SE(3) pose samples."""
from __future__ import annotations

from enum import IntEnum
from pathlib import Path

import numpy as np


SE3_DATASET_VERSION = 1
SE3_STATE_WIDTH = 22
SE3_PAIR_WIDTH = 42
POSE_SLICE = slice(0, 9)
CLEARANCE_COLUMN = 9
SPEED_COLUMN = 10
TWIST_NORMAL_SLICE = slice(11, 17)
UNSAFE_COLUMN = 17
KNOWN_COLUMN = 18
SOURCE_COLUMN = 19
MAP_VERSION_COLUMN = 20
DATASET_VERSION_COLUMN = 21
PAIR_POSE0_SLICE = slice(0, 9)
PAIR_POSE1_SLICE = slice(9, 18)
PAIR_CLEARANCE0_COLUMN = 18
PAIR_CLEARANCE1_COLUMN = 19
PAIR_SPEED0_COLUMN = 20
PAIR_SPEED1_COLUMN = 21
PAIR_TWIST_NORMAL0_SLICE = slice(22, 28)
PAIR_TWIST_NORMAL1_SLICE = slice(28, 34)
PAIR_UNSAFE0_COLUMN = 34
PAIR_UNSAFE1_COLUMN = 35
PAIR_KNOWN0_COLUMN = 36
PAIR_KNOWN1_COLUMN = 37
PAIR_SOURCE0_COLUMN = 38
PAIR_SOURCE1_COLUMN = 39
PAIR_MAP_VERSION_COLUMN = 40
PAIR_DATASET_VERSION_COLUMN = 41


class SE3SampleSource(IntEnum):
    """Identify the map evidence used to propose a pose."""

    OBSERVED_FREE = 0
    OCCUPIED_NEARBY = 1
    UNIFORM_BOUNDS = 2


def validate_se3_rows(rows: np.ndarray) -> np.ndarray:
    """Validate and return a float32 SE(3) state table."""
    value = np.asarray(rows, dtype=np.float32)
    if value.ndim != 2 or value.shape[1] != SE3_STATE_WIDTH:
        raise ValueError(f"SE(3) rows must have shape (N, {SE3_STATE_WIDTH})")
    if not np.all(np.isfinite(value)):
        raise ValueError("SE(3) rows must contain only finite values")
    versions = np.rint(value[:, DATASET_VERSION_COLUMN]).astype(np.int64)
    if len(value) and np.any(versions != SE3_DATASET_VERSION):
        raise ValueError("Unsupported SE(3) dataset version")
    return value


def validate_se3_pairs(pairs: np.ndarray) -> np.ndarray:
    """Validate and return a float32 SE(3) pair table."""
    value = np.asarray(pairs, dtype=np.float32)
    if value.ndim != 2 or value.shape[1] != SE3_PAIR_WIDTH:
        raise ValueError(f"SE(3) pairs must have shape (N, {SE3_PAIR_WIDTH})")
    if not np.all(np.isfinite(value)):
        raise ValueError("SE(3) pairs must contain only finite values")
    versions = np.rint(value[:, PAIR_DATASET_VERSION_COLUMN]).astype(np.int64)
    if len(value) and np.any(versions != SE3_DATASET_VERSION):
        raise ValueError("Unsupported SE(3) pair dataset version")
    return value


def save_se3_dataset(
    path: str | Path,
    rows: np.ndarray,
    tool_spheres: np.ndarray,
    metadata: dict[str, np.ndarray | int | float | str] | None = None,
    pairs: np.ndarray | None = None,
) -> Path:
    """Save validated samples and the end-effector geometry that labelled them."""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, np.ndarray] = {
        "rows": validate_se3_rows(rows),
        "tool_spheres": np.asarray(tool_spheres, dtype=np.float32).reshape(-1, 4),
        "dataset_version": np.asarray([SE3_DATASET_VERSION], dtype=np.int32),
    }
    for key, item in (metadata or {}).items():
        payload[str(key)] = np.asarray(item)
    if pairs is not None:
        payload["pairs"] = validate_se3_pairs(pairs)
    np.savez_compressed(output, **payload)
    return output


def load_se3_dataset(path: str | Path) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Load samples, tool geometry, and additional metadata."""
    with np.load(Path(path), allow_pickle=False) as archive:
        rows = validate_se3_rows(archive["rows"])
        spheres = np.asarray(archive["tool_spheres"], dtype=np.float32).reshape(-1, 4)
        reserved = {"rows", "tool_spheres", "dataset_version", "pairs"}
        metadata = {key: archive[key].copy() for key in archive.files if key not in reserved}
    return rows, spheres, metadata


def load_se3_pairs(path: str | Path) -> np.ndarray:
    """Load the optional training-pair table from a dataset artifact."""
    with np.load(Path(path), allow_pickle=False) as archive:
        if "pairs" not in archive.files:
            return np.zeros((0, SE3_PAIR_WIDTH), dtype=np.float32)
        return validate_se3_pairs(archive["pairs"])
