"""Build an offline SE(3) pose dataset from one saved voxel-map artifact."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ur_mntfields_arm.se3_dataset import save_se3_dataset
from ur_mntfields_arm.se3_pairs import make_se3_training_pairs, summarize_se3_pairs
from ur_mntfields_arm.se3_sampling import (
    default_end_effector_model,
    load_end_effector_model,
    sample_stratified_se3_training_rows,
    summarize_se3_rows,
)
from ur_mntfields_arm.voxel_map import SparseVoxelMap


def build_parser() -> argparse.ArgumentParser:
    """Define the offline dataset generator arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--voxel-map", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--count", type=int, default=100_000)
    parser.add_argument("--pair-count", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--clearance-scale-m", type=float, default=0.10)
    parser.add_argument("--near-free-max-m", type=float, default=0.04)
    parser.add_argument("--moderate-free-max-m", type=float, default=0.10)
    parser.add_argument("--proposal-multiplier", type=int, default=12)
    parser.add_argument("--pair-max-translation-m", type=float, default=0.20)
    parser.add_argument("--pair-max-rotation-deg", type=float, default=45.0)
    parser.add_argument("--tool-spheres", type=Path, default=None)
    return parser


def generate_dataset(args: argparse.Namespace) -> dict[str, float | int | str]:
    """Load a map, sample labelled poses, and save the resulting artifact."""
    voxel_map = SparseVoxelMap.load(args.voxel_map)
    model = (
        default_end_effector_model()
        if args.tool_spheres is None
        else load_end_effector_model(args.tool_spheres)
    )
    rows = sample_stratified_se3_training_rows(
        voxel_map,
        model,
        args.count,
        np.random.default_rng(args.seed),
        clearance_scale_m=args.clearance_scale_m,
        near_free_max_m=args.near_free_max_m,
        moderate_free_max_m=args.moderate_free_max_m,
        proposal_multiplier=args.proposal_multiplier,
    )
    pairs = make_se3_training_pairs(
        rows,
        args.pair_count,
        np.random.default_rng(args.seed + 1),
        max_translation_m=args.pair_max_translation_m,
        max_rotation_rad=np.deg2rad(args.pair_max_rotation_deg),
    )
    metadata = {
        "voxel_map": str(args.voxel_map.resolve()),
        "voxel_size": voxel_map.voxel_size,
        "seed": args.seed,
        "clearance_scale_m": args.clearance_scale_m,
        "near_free_max_m": args.near_free_max_m,
        "moderate_free_max_m": args.moderate_free_max_m,
    }
    save_se3_dataset(args.output, rows, model.spheres, metadata, pairs=pairs)
    summary: dict[str, float | int | str] = summarize_se3_rows(rows)
    summary.update(summarize_se3_pairs(pairs))
    summary.update(
        {
            "output": str(args.output.resolve()),
            "occupied_voxels": len(voxel_map.occupied),
            "observed_free_voxels": len(voxel_map.free),
            "tool_spheres": len(model.spheres),
        }
    )
    return summary


def main() -> None:
    """Generate the dataset and print machine-readable diagnostics."""
    summary = generate_dataset(build_parser().parse_args())
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
