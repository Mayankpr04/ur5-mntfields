# ur_mntfields_arm

ROS 2 package for UR5 wrist-camera exploration with selectable 6D
configuration-space or 3D camera-workspace NTFields.

This package:

- fuses depth into a workspace voxel map
- keeps a persistent global frontier bank
- samples either full-arm configuration pairs or stratified depth-ray workspace pairs
- trains the factorized `mntfields_tb` architecture in `dim=6` or `dim=3`
- proposes camera view poses for frontiers, solves IK, and rolls out joint-space trajectories

The workspace backend learns camera-center XYZ routes from depth contacts and
uses continuous seeded IK plus exact full-arm checking to lift them into UR5
joint trajectories.
