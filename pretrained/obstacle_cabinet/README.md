# Pretrained SE(3) pose field

`se3_pose_field.pt` is the trained tool0 position-and-orientation field for the
obstacle-rich cabinet. `voxel_map.npz` is the fused map used by the included
collision-aware offline test.

```text
e66bc170f3f9bc606a9f5d3135ed41006bef932557cff961701d7e1796ff08bd  se3_pose_field.pt
8a1d397cd0484814324b3bf055889aad5885cbc0eb903dfa57574c6941772659  voxel_map.npz
```

This is a research checkpoint and is not expected to have a 100% trajectory
success rate. PyTorch checkpoints use Python-backed serialization; load only
artifacts from a repository and commit that you trust.
