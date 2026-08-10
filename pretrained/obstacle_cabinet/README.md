# Pretrained 3-D workspace field

`workspace_xyz_field.pt` is the trained camera/workspace XYZ field for the
obstacle-rich cabinet. `voxel_map.npz` is the fused map used by the included
offline rollout test.

```text
c23ccb608b2ad13e3c401d8f380c33d078ebaa8688809c0d5172bdb14a2b8751  workspace_xyz_field.pt
8a1d397cd0484814324b3bf055889aad5885cbc0eb903dfa57574c6941772659  voxel_map.npz
```

This is a research checkpoint and is not expected to have a 100% trajectory
success rate. PyTorch checkpoints use Python-backed serialization; load only
artifacts from a repository and commit that you trust.
