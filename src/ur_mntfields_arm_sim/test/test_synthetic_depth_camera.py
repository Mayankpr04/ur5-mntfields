import numpy as np

from ur_mntfields_arm_sim.synthetic_depth_camera import ray_distance_to_axial_depth


def test_ray_distance_conversion_reconstructs_a_planar_surface():
    # Three unit rays intersect the plane Z=1.2. Converting their travelled
    # distances to axial depth must recover the same Z for every image pixel.
    rays = np.asarray(
        [[-0.4, 0.0, 1.0], [0.0, 0.0, 1.0], [0.6, 0.2, 1.0]],
        dtype=np.float32,
    )
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    ray_distances = 1.2 / rays[:, 2]

    depth = ray_distance_to_axial_depth(ray_distances, rays)

    np.testing.assert_allclose(depth, 1.2, rtol=1.0e-6, atol=1.0e-6)
