import numpy as np
import torch

from ur_mntfields_arm.workspace_planner import WorkspaceFieldPlanner
from ur_mntfields_arm.workspace_field_model import WorkspaceFieldModel
from ur_mntfields_arm.tb_core.model_base import Model
from ur_mntfields_arm.ur5_kinematics import UR5Kinematics


class _FakeNetwork:
    training = False


class _FakeInnerModel:
    network = _FakeNetwork()


class _FakeField:
    def __init__(self):
        self.xyz_bounds = (np.zeros(3, dtype=np.float32), np.ones(3, dtype=np.float32))
        grid = np.stack(np.meshgrid(
            np.linspace(-0.5, 0.5, 11),
            np.linspace(-0.5, 0.5, 11),
            np.linspace(-0.5, 0.5, 11), indexing="ij",
        ), axis=-1).reshape(-1, 3).astype(np.float32)
        self.coverage_states = grid
        from scipy.spatial import cKDTree
        self.coverage_tree = cKDTree(grid)
        self.coverage_radius = 0.10
        self.model = _FakeInnerModel()

    def predict_normalized_state_geometry(self, xyz):
        count = len(np.asarray(xyz).reshape(-1, 3))
        return np.ones(count, np.float32), np.zeros(count, np.float32), np.ones(count, np.float32)

    def gradient_rollout(self, start, goal, **_kwargs):
        return np.linspace(start, goal, 8, dtype=np.float32)


class _CentralObstacleField(_FakeField):
    def predict_normalized_state_geometry(self, xyz):
        points = np.asarray(xyz, dtype=np.float32).reshape(-1, 3)
        blocked = np.linalg.norm(points, axis=1) < 0.11
        speed = np.where(blocked, 0.0, 1.0).astype(np.float32)
        unsafe = np.where(blocked, 1.0, 0.0).astype(np.float32)
        return speed, unsafe, speed


class _FakeKinematics:
    def fk(self, q):
        pose = np.eye(4)
        pose[:3, 3] = np.asarray(q)[:3]
        return pose

    def tool_to_camera_pose(self, tool, camera_in_tool):
        return tool @ camera_in_tool

    def camera_to_tool_pose(self, camera, camera_in_tool):
        return camera @ np.linalg.inv(camera_in_tool)

    def solve_ik_fast(self, pose, _seed):
        q = np.zeros(6)
        q[:3] = pose[:3, 3]
        return q

    def solve_ik_full(self, pose, seed):
        return self.solve_ik_fast(pose, seed)


class _Checker:
    def __init__(self, clearance):
        self.value = clearance
        self.calls = 0

    def clearance_batch(self, q):
        self.calls += 1
        return np.full(len(q), self.value, dtype=np.float32)


def _planner():
    return WorkspaceFieldPlanner(
        _FakeField(), _FakeKinematics(), np.eye(4),
        roi_focus_xyz=np.array([0.5, 0.5, 0.5]),
        workspace_step_m=0.10, planning_time_limit_s=0.5,
    )


def test_workspace_plan_converts_xyz_to_joint_trajectory():
    planner = _planner()
    q_start = np.array([0.1, 0.1, 0.1, 0.0, 0.0, 0.0])
    path = planner.plan(q_start, np.array([0.8, 0.8, 0.8]), _Checker(0.10))
    assert len(path) >= 2
    np.testing.assert_allclose(path[0], q_start, atol=1.0e-6)
    np.testing.assert_allclose(path[-1, :3], [0.8, 0.8, 0.8], atol=1.0e-5)
    assert planner.last_debug["status"] == "workspace_hybrid_reached"


def test_workspace_plan_preserves_requested_joint_goal_for_fixed_goal_tests():
    planner = _planner()
    q_start = np.array([0.1, 0.1, 0.1, 0.0, 0.0, 0.0])
    q_goal = np.array([0.8, 0.8, 0.8, 0.4, -0.3, 0.2])

    path = planner.plan(
        q_start, q_goal[:3], _Checker(0.10), q_goal=q_goal
    )

    assert len(path) >= 2
    np.testing.assert_allclose(path[-1], q_goal, atol=1.0e-6)


def test_full_arm_checker_can_reject_xyz_safe_route():
    planner = _planner()
    path = planner.plan(
        np.array([0.1, 0.1, 0.1, 0.0, 0.0, 0.0]),
        np.array([0.8, 0.8, 0.8]),
        _Checker(0.0),
    )
    assert path.shape == (0, 6)
    assert planner.last_debug["status"] == "workspace_hybrid_failed"


def test_workspace_plan_samples_detours_when_nominal_rollout_is_blocked():
    planner = WorkspaceFieldPlanner(
        _CentralObstacleField(), _FakeKinematics(), np.eye(4),
        workspace_step_m=0.02, planning_time_limit_s=1.0,
        rollout_candidate_count=32, rollout_ik_candidate_count=12,
    )
    start = np.array([0.1, 0.5, 0.5, 0.0, 0.0, 0.0])
    goal = np.array([0.9, 0.5, 0.5])
    path = planner.plan(start, goal, _Checker(0.10))
    assert len(path) >= 2
    assert planner.last_debug["field_candidates_supported"] > 0
    assert str(planner.last_debug["selected_route"]).startswith("field_detour_")
    assert planner.last_debug["collision_free_candidates"] > 0


def test_workspace_plan_batch_combines_exact_clearance_queries():
    planner = _planner()
    starts = np.asarray([
        [0.1, 0.1 + 0.02 * i, 0.1, 0.0, 0.0, 0.0] for i in range(4)
    ])
    goals = np.asarray([[0.8, 0.7 - 0.02 * i, 0.8] for i in range(4)])
    checker = _Checker(0.10)
    paths, times = planner.plan_batch(starts, goals, checker, max_workers=2)
    assert len(paths) == 4
    assert all(len(path) >= 2 for path in paths)
    assert len(times) == 4
    assert checker.calls == 1


def test_fixed_goal_orientation_interpolation_stays_on_continuous_ur5_branch():
    kinematics = UR5Kinematics("ur5")
    camera_in_tool = np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, -0.08],
        [0.0, 0.0, 1.0, 0.02],
        [0.0, 0.0, 0.0, 1.0],
    ])
    field = _FakeField()
    field.xyz_bounds = (np.array([-0.5, -1.0, -0.5]), np.array([1.5, 1.5, 2.0]))
    planner = WorkspaceFieldPlanner(field, kinematics, camera_in_tool)
    q_start = np.array([0.0, -2.748, 1.5, -1.72, -1.57, 0.033])
    q_goal = np.array([0.0, -1.208, 1.092, -2.819, -1.57, 0.033])
    x_start = kinematics.tool_to_camera_pose(kinematics.fk(q_start), camera_in_tool)[:3, 3]
    x_goal = kinematics.tool_to_camera_pose(kinematics.fk(q_goal), camera_in_tool)[:3, 3]
    path, failed = planner._convert_ik(np.stack((x_start, x_goal)), q_start, q_goal=q_goal)
    assert failed == -1
    assert len(path) > 2
    assert np.max(np.abs(np.diff(path, axis=0))) <= planner.max_ik_joint_step_rad
    assert np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1)) < 4.0
    np.testing.assert_allclose(path[-1], q_goal, atol=1.0e-5)


def test_workspace_uses_mntfields_tb_network_without_geometry_head(tmp_path):
    model = Model(
        str(tmp_path),
        dim=3,
        B_scale=4.0,
        device="cpu",
        network_variant="mntfields_tb",
        factorized_arrival_time=False,
    )
    assert model.network.hidden_dim == 256
    assert model.network.block_count == 2
    assert not hasattr(model.network, "state_geometry")
    assert not model.function.factorized_arrival_time


def test_workspace_gradient_rollout_updates_both_field_endpoints():
    class _Function:
        def __init__(self):
            self.pairs = []

        def Gradient(self, pair):
            self.pairs.append(pair.detach().cpu().numpy().copy())
            gradient = torch.zeros_like(pair)
            gradient[:, 0] = 1.0
            gradient[:, 3] = -1.0
            return gradient

    field = object.__new__(WorkspaceFieldModel)
    field.device = "cpu"
    field.model = type("_Model", (), {"function": _Function()})()
    route = field.gradient_rollout(
        np.array([0.0, 0.0, 0.0], dtype=np.float32),
        np.array([0.2, 0.0, 0.0], dtype=np.float32),
        step_size=0.05,
        max_steps=8,
        tol=1.0e-4,
    )
    np.testing.assert_allclose(route[0], [0.0, 0.0, 0.0])
    np.testing.assert_allclose(route[-1], [0.2, 0.0, 0.0])
    # On the second query the reverse endpoint must already have moved from
    # 0.20 to 0.15. A one-sided rollout would leave it fixed at 0.20.
    np.testing.assert_allclose(field.model.function.pairs[1][0, 3:], [0.15, 0.0, 0.0])
