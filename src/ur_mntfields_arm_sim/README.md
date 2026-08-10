# ur_mntfields_arm_sim

Synthetic testbed for `ur_mntfields_arm`.

## Depth-contact workspace field (experimental)

The configuration-space trainer remains the default. Select the independent
camera-center XYZ backend explicitly:

```bash
ros2 launch ur_mntfields_arm_sim ur_mntfields_arm_sim.launch.py \
  field_space_backend:=workspace clearance_backend:=sdf \
  output_dir:=/home/mayank/ur_ws/online_runs/workspace_scene_001
```

Workspace-v3 checkpoints are trained online from timestamp-aligned camera
rays, measured surface contacts, four stratified free-space bins per ray, and
metric surface offsets. The loop trains from the first initialized view, uses
the partial field for the next-view motion, collects throughout motion, and
repeats. Unknown voxels remain unsupported instead of becoming artificial
obstacles. Checkpoints are tagged `coordinate_space=workspace_xyz` and
`architecture_version=mntfields_tb_workspace_xyz_v3`. Workspace uses the
256-wide gated, Lipschitz-normalized metric architecture from `mntfields_tb`;
there is no auxiliary geometry/unsafe head. Planning follows the learned
travel-time gradient bidirectionally from start and goal using the complete
`-S²∇T` update. Route safety is gated by the speed implied by that same field
plus observed-space coverage. Supported hypotheses are lifted with parallel
continuous seeded IK, batch-checked with the full-arm collision model, and
ranked by length, smoothness, field cost, and exact clearance. The explorer
may use its explicitly configured RRT fallback while the partial workspace
field cannot yet support a route.

Optimizer batches use independent free/surface/shell/hard/trajectory source
reservoirs. Missing sources are redistributed proportionally across sources
that actually contain labelled data instead of being filled from the
shell-dominated global replay. Each training-cycle log reports the effective
`train_source_shares`.

It launches:

- UR5 fake hardware with controllers
- a URDF wrapper that adds a wrist RGB-D camera frame chain
- a custom depth simulator that raycasts against cabinet boxes
- the arm MNTFields explorer
- a trajectory executor that forwards planned joint trajectories to the fake UR controller
