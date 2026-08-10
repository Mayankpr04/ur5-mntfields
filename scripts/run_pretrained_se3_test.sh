#!/usr/bin/env bash
# Validate five sequential routes from the bundled SE(3) pose field.

set -euo pipefail

device="${1:-cpu}"
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
artifacts="${repo_root}/pretrained/obstacle_cabinet"
output="${repo_root}/offline_testing/pretrained_se3"

mkdir -p "${output}"
PYTHONPATH="${repo_root}/src/ur_mntfields_arm" python3 -m ur_mntfields_arm.test_se3_trajectories \
  --checkpoint "${artifacts}/se3_pose_field.pt" \
  --voxel-map "${artifacts}/voxel_map.npz" \
  --scene-config "${repo_root}/src/ur_mntfields_arm_sim/config/sim_scene_obstacles.yaml" \
  --output-dir "${output}" \
  --route-mode sequence \
  --rollout-candidates 24 \
  --required-clearance-m 0.005 \
  --device "${device}" \
  --no-show \
  --no-individual-plots

echo "SE(3) report: ${output}/se3_trajectory_report.json"
