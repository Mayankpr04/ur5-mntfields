"""Check SE(3) pair adaptation without changing the NTFields network."""
import numpy as np

from ur_mntfields_arm.se3_dataset import SE3_PAIR_WIDTH
from ur_mntfields_arm.se3_field_model import (
    SE3FieldModel,
    adapt_se3_pairs_for_model,
    infer_position_bounds,
)


def synthetic_pairs() -> np.ndarray:
    """Create a small valid pair table for adapter tests."""
    pairs = np.zeros((4, SE3_PAIR_WIDTH), dtype=np.float32)
    pairs[:, 0:3] = [[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0], [0, 0, 0.1]]
    pairs[:, 3:9] = [1, 0, 0, 0, 1, 0]
    pairs[:, 9:12] = pairs[:, 0:3] + 0.05
    pairs[:, 12:18] = [1, 0, 0, 0, 1, 0]
    pairs[:, 20:22] = 0.5
    pairs[:, 22] = 1.0
    pairs[:, 28] = 1.0
    pairs[:, 36:38] = 1.0
    pairs[:, 41] = 1.0
    return pairs


def test_pair_adapter_matches_existing_model_layout():
    """Nine-dimensional endpoints produce the expected 38-column batch."""
    pairs = synthetic_pairs()
    bounds = infer_position_bounds(pairs)
    adapted = adapt_se3_pairs_for_model(pairs, bounds)
    assert adapted.shape == (4, 38)
    assert np.all(np.isfinite(adapted))
    assert np.max(np.abs(adapted[:, :18])) <= 0.5 + 1.0e-6


def test_checkpoint_preserves_fourier_features(tmp_path):
    """Saving and loading restores the random Fourier encoding exactly."""
    bounds = infer_position_bounds(synthetic_pairs())
    first = SE3FieldModel(tmp_path / "first", bounds, device="cpu")
    path = first.save_checkpoint(tmp_path / "field.pt")
    expected = first.model.B.detach().clone()
    second = SE3FieldModel(tmp_path / "second", bounds + 1.0, device="cpu")
    second.load_checkpoint(path)
    assert np.allclose(second.bounds, bounds)
    assert np.allclose(second.model.B.detach().cpu(), expected.cpu())
