#!/usr/bin/env bash
# Plot three sequential rollouts from the bundled 3-D workspace field.

set -euo pipefail

device="${1:-cpu}"
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
artifacts="${repo_root}/pretrained/obstacle_cabinet"
output="${repo_root}/workspace_pretrained_rollouts.png"

PYTHONPATH="${repo_root}/src/ur_mntfields_arm" python3 -m ur_mntfields_arm.view_workspace_field_trajectories_3d \
  --root "${artifacts}" \
  --checkpoint "${artifacts}/workspace_xyz_field.pt" \
  --voxel-map "${artifacts}/voxel_map.npz" \
  --scene-config "${repo_root}/src/ur_mntfields_arm_sim/config/sim_scene.yaml" \
  --device "${device}" \
  --rollout-candidates 16 \
  --verbose-routes \
  --output "${output}" \
  --no-show

echo "Workspace rollout figure: ${output}"
