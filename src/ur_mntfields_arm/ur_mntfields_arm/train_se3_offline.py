"""Train the unchanged NTFields network from a generated SE(3) dataset."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from ur_mntfields_arm.se3_dataset import load_se3_pairs
from ur_mntfields_arm.se3_field_model import SE3FieldModel, infer_position_bounds


def build_parser() -> argparse.ArgumentParser:
    """Define the isolated offline trainer arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--log-every", type=int, default=25)
    return parser


def train(args: argparse.Namespace) -> dict[str, float | int | str]:
    """Load pairs, train the field, and save one final checkpoint."""
    pairs = load_se3_pairs(args.dataset)
    if not len(pairs):
        raise ValueError("The SE(3) dataset contains no training pairs")
    bounds = infer_position_bounds(pairs)
    torch.manual_seed(int(args.seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(args.seed))
    field = SE3FieldModel(args.model_dir, bounds, device=args.device)
    started = time.perf_counter()

    def report(epoch: int, loss: float) -> None:
        """Print periodic loss and elapsed-time progress."""
        interval = max(1, int(args.log_every))
        if epoch == 1 or epoch == args.epochs or epoch % interval == 0:
            elapsed = time.perf_counter() - started
            print(
                f"SE3_TRAIN epoch={epoch}/{args.epochs} "
                f"loss={loss:.8f} elapsed_s={elapsed:.1f}",
                flush=True,
            )

    loss = field.train_pairs(
        pairs, args.epochs, args.batch_size, args.seed, progress_callback=report
    )
    checkpoint = field.save_checkpoint(args.model_dir / "se3_field_final.pt")
    return {
        "dataset": str(args.dataset.resolve()),
        "checkpoint": str(checkpoint.resolve()),
        "pairs": len(pairs),
        "epochs": args.epochs,
        "final_loss": float(loss),
        "elapsed_s": float(time.perf_counter() - started),
        "position_bounds": np.asarray(bounds).tolist(),
    }


def main() -> None:
    """Run training and print a machine-readable summary."""
    print(json.dumps(train(build_parser().parse_args()), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
