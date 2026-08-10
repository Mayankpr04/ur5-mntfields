# UR5 MNTFields Online Exploration

ROS 2 workspace packages for online MNTFields/NTFields-style exploration with a UR5 arm and wrist-mounted RGB-D camera.

## Repository Layout

- `src/ur_mntfields_arm`: field model, sampler, planner, training loop, diagnostics, and offline viewers.
- `src/ur_mntfields_arm_sim`: Gazebo/RViz simulation launch files, URDF camera mount, cabinet worlds, scene configs, and trajectory utilities.
- `src/ur_mntfields_rgbd`: older RGB-D sampler/training utilities and cuRobo-related experiments.
- `curobo_configs`: small UR5 wrist-camera cuRobo configuration files.

Generated training outputs, checkpoints, point clouds, images, build products, and external reference repositories are intentionally ignored.

## Try the pretrained SE(3) pose field

This branch includes an obstacle-cabinet SE(3) tool-pose checkpoint and the
fused voxel map needed for collision validation. After installing the Python
dependencies, run its five-goal offline test directly from the source tree:

```bash
./scripts/run_pretrained_se3_test.sh cpu
```

Use `cuda:0` as the second argument on a CUDA-enabled machine:

```bash
./scripts/run_pretrained_se3_test.sh cuda:0
```

Reports are written to `offline_testing/pretrained_se3`. The test distinguishes raw
field convergence from IK and full robot/camera collision success; a research
checkpoint is not expected to achieve a 100% trajectory success rate. See
[`pretrained/obstacle_cabinet/README.md`](pretrained/obstacle_cabinet/README.md)
for artifact provenance and checksums.

## Branches

- `main`: empty-cabinet simulation and baseline online training stack.
- `obstacle-cabinet`: same stack, with additional cabinet objects for testing field learning/planning around obstacles.

## Baseline Empty Cabinet

```bash
colcon build --packages-select ur_mntfields_arm ur_mntfields_arm_sim ur_mntfields_rgbd --symlink-install
source install/setup.bash
ros2 launch ur_mntfields_arm_sim ur_mntfields_arm_gz.launch.py clearance_backend:=sdf
```

## Obstacle Cabinet

```bash
colcon build --packages-select ur_mntfields_arm ur_mntfields_arm_sim ur_mntfields_rgbd --symlink-install
source install/setup.bash
ros2 launch ur_mntfields_arm_sim ur_mntfields_arm_obstacles_gz.launch.py clearance_backend:=sdf
```

The obstacle-cabinet run writes artifacts to `src/ur5_sim_training_obstacles`.
