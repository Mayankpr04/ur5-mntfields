"""Small, dependency-light helpers for representing poses in SE(3)."""
from __future__ import annotations

import numpy as np


SE3_FEATURE_WIDTH = 9


def normalize_vector(vector: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    """Return a unit vector, or a fixed fallback for a degenerate input."""
    value = np.asarray(vector, dtype=np.float64).reshape(3)
    norm = float(np.linalg.norm(value))
    if norm < 1.0e-12:
        return np.asarray(fallback, dtype=np.float64).reshape(3).copy()
    return value / norm


def rotation_to_6d(rotation: np.ndarray) -> np.ndarray:
    """Encode a rotation with its first two columns."""
    matrix = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
    return matrix[:, :2].T.reshape(6).astype(np.float32)


def rotation_from_6d(encoded: np.ndarray) -> np.ndarray:
    """Decode a continuous 6D rotation with Gram-Schmidt projection."""
    vectors = np.asarray(encoded, dtype=np.float64).reshape(2, 3)
    first = normalize_vector(vectors[0], np.array([1.0, 0.0, 0.0]))
    second_raw = vectors[1] - np.dot(first, vectors[1]) * first
    fallback = np.array([0.0, 1.0, 0.0])
    if abs(float(np.dot(first, fallback))) > 0.9:
        fallback = np.array([0.0, 0.0, 1.0])
    fallback -= np.dot(first, fallback) * first
    second = normalize_vector(second_raw, fallback)
    third = np.cross(first, second)
    return np.column_stack((first, second, third)).astype(np.float64)


def pose_to_features(position: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    """Encode one end-effector pose as xyz plus a 6D rotation."""
    xyz = np.asarray(position, dtype=np.float32).reshape(3)
    return np.concatenate((xyz, rotation_to_6d(rotation))).astype(np.float32)


def features_to_pose(features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Decode one pose feature vector into position and rotation."""
    value = np.asarray(features, dtype=np.float64).reshape(SE3_FEATURE_WIDTH)
    return value[:3].copy(), rotation_from_6d(value[3:])


def random_rotations(count: int, rng: np.random.Generator) -> np.ndarray:
    """Draw uniformly distributed rotations from SO(3)."""
    count = max(0, int(count))
    quaternion = rng.normal(size=(count, 4))
    quaternion /= np.linalg.norm(quaternion, axis=1, keepdims=True).clip(1.0e-12)
    x, y, z, w = quaternion.T
    rotations = np.empty((count, 3, 3), dtype=np.float64)
    rotations[:, 0, 0] = 1.0 - 2.0 * (y * y + z * z)
    rotations[:, 0, 1] = 2.0 * (x * y - z * w)
    rotations[:, 0, 2] = 2.0 * (x * z + y * w)
    rotations[:, 1, 0] = 2.0 * (x * y + z * w)
    rotations[:, 1, 1] = 1.0 - 2.0 * (x * x + z * z)
    rotations[:, 1, 2] = 2.0 * (y * z - x * w)
    rotations[:, 2, 0] = 2.0 * (x * z - y * w)
    rotations[:, 2, 1] = 2.0 * (y * z + x * w)
    rotations[:, 2, 2] = 1.0 - 2.0 * (x * x + y * y)
    return rotations


def skew(vector: np.ndarray) -> np.ndarray:
    """Return the skew-symmetric matrix of a three-vector."""
    x, y, z = np.asarray(vector, dtype=np.float64).reshape(3)
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def so3_exp(rotation_vector: np.ndarray) -> np.ndarray:
    """Map a rotation vector to SO(3) with Rodrigues' formula."""
    value = np.asarray(rotation_vector, dtype=np.float64).reshape(3)
    angle = float(np.linalg.norm(value))
    if angle < 1.0e-10:
        return np.eye(3) + skew(value)
    axis_skew = skew(value / angle)
    return np.eye(3) + np.sin(angle) * axis_skew + (1.0 - np.cos(angle)) * (axis_skew @ axis_skew)


def normalize_pose_features(features: np.ndarray, bounds: np.ndarray) -> np.ndarray:
    """Scale xyz and rotation features into the network's centered range."""
    value = np.asarray(features, dtype=np.float64).reshape(-1, SE3_FEATURE_WIDTH).copy()
    limits = np.asarray(bounds, dtype=np.float64).reshape(2, 3)
    span = (limits[1] - limits[0]).clip(1.0e-6)
    value[:, :3] = (value[:, :3] - limits[0]) / span - 0.5
    value[:, 3:] *= 0.5
    return value.astype(np.float32)


def twist_normal_to_feature_normal(
    features: np.ndarray,
    twist_normal: np.ndarray,
    bounds: np.ndarray,
) -> np.ndarray:
    """Map a six-dimensional pose normal into the 9D feature embedding."""
    pose = np.asarray(features, dtype=np.float64).reshape(SE3_FEATURE_WIDTH)
    twist = np.asarray(twist_normal, dtype=np.float64).reshape(6)
    limits = np.asarray(bounds, dtype=np.float64).reshape(2, 3)
    output = np.zeros(SE3_FEATURE_WIDTH, dtype=np.float64)
    output[:3] = twist[:3] * (limits[1] - limits[0])
    rotation = rotation_from_6d(pose[3:])
    epsilon = 1.0e-5
    jacobian = np.empty((6, 3), dtype=np.float64)
    base = 0.5 * rotation_to_6d(rotation).astype(np.float64)
    for axis in range(3):
        delta = np.zeros(3, dtype=np.float64)
        delta[axis] = epsilon
        perturbed = rotation @ so3_exp(delta)
        jacobian[:, axis] = (0.5 * rotation_to_6d(perturbed) - base) / epsilon
    output[3:] = np.linalg.pinv(jacobian.T) @ twist[3:]
    norm = float(np.linalg.norm(output))
    return (output / max(norm, 1.0e-12)).astype(np.float32)
