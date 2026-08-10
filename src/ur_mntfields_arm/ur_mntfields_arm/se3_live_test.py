"""Preview or execute one SE(3) field trajectory using the custom UR5 IK solver."""
from __future__ import annotations

from pathlib import Path as FilePath

import numpy as np
import rclpy
from nav_msgs.msg import Path
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from ur_mntfields_arm.collision_checker import (
    UR5PointCloudCollisionChecker,
    wrist_camera_collision_spheres,
)
from ur_mntfields_arm.se3_field_model import SE3FieldModel
from ur_mntfields_arm.se3_rollout import plan_se3_route_candidates
from ur_mntfields_arm.test_se3_trajectories import OBSTACLE_FIVE_GOALS_Q, load_field
from ur_mntfields_arm.ur5_kinematics import JOINT_NAMES, UR5Kinematics
from ur_mntfields_arm.view_workspace_field_trajectories_3d import _load_scene
from ur_mntfields_arm.voxel_map import SparseVoxelMap


def rotation_to_quaternion(rotation: np.ndarray) -> np.ndarray:
    """Convert a rotation matrix to an xyzw quaternion."""
    matrix = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
    trace = float(np.trace(matrix))
    if trace > 0.0:
        scale = 2.0 * np.sqrt(trace + 1.0)
        return np.array([
            (matrix[2, 1] - matrix[1, 2]) / scale,
            (matrix[0, 2] - matrix[2, 0]) / scale,
            (matrix[1, 0] - matrix[0, 1]) / scale,
            0.25 * scale,
        ])
    axis = int(np.argmax(np.diag(matrix)))
    first, second = (axis + 1) % 3, (axis + 2) % 3
    scale = 2.0 * np.sqrt(max(1.0e-12, 1.0 + matrix[axis, axis] - matrix[first, first] - matrix[second, second]))
    quaternion = np.zeros(4, dtype=np.float64)
    quaternion[axis] = 0.25 * scale
    quaternion[3] = (matrix[second, first] - matrix[first, second]) / scale
    quaternion[first] = (matrix[first, axis] + matrix[axis, first]) / scale
    quaternion[second] = (matrix[second, axis] + matrix[axis, second]) / scale
    return quaternion


def densify_joint_path(path: np.ndarray, maximum_step_rad: float) -> np.ndarray:
    """Interpolate every joint edge below a maximum component step."""
    value = np.asarray(path, dtype=np.float64).reshape(-1, 6)
    if len(value) < 2:
        return value.copy()
    dense = [value[0]]
    for start, goal in zip(value[:-1], value[1:]):
        divisions = max(1, int(np.ceil(np.max(np.abs(goal - start)) / maximum_step_rad)))
        dense.extend(start + (goal - start) * (index / divisions) for index in range(1, divisions + 1))
    return np.asarray(dense, dtype=np.float64)


class SE3LiveTest(Node):
    """Generate, validate, visualize, and optionally execute one learned route."""

    def __init__(self) -> None:
        """Load field/map assets and wait for the simulated joint state."""
        super().__init__("se3_live_test")
        self.declare_parameter("checkpoint", "")
        self.declare_parameter("voxel_map", "")
        self.declare_parameter("scene_config", "")
        self.declare_parameter("world_from_base_xyz", [0.15, 0.35, 0.50])
        self.declare_parameter("goal_index", 1)
        self.declare_parameter("goal_sequence_enabled", True)
        self.declare_parameter("execute", False)
        self.declare_parameter("planning_delay_s", 3.0)
        self.declare_parameter("maximum_joint_step_rad", 0.04)
        self.declare_parameter("required_clearance_m", 0.005)
        self.declare_parameter("maximum_joint_speed_rad_s", 0.35)
        self.declare_parameter("goal_reached_tolerance_rad", 0.05)
        self.declare_parameter("between_goals_delay_s", 1.0)
        self.declare_parameter("rollout_candidates", 24)
        self.declare_parameter("rollout_direction_noise", 0.70)
        self.declare_parameter("rollout_seed", 41)
        self.declare_parameter("stop_on_first_safe", True)
        self.declare_parameter("ik_backend", "beam")
        self.declare_parameter("device", "cuda:0")
        self.kinematics = UR5Kinematics()
        self.field: SE3FieldModel = load_field(
            FilePath(self.get_parameter("checkpoint").value),
            str(self.get_parameter("device").value),
        )
        self.voxel_map = SparseVoxelMap.load(self.get_parameter("voxel_map").value)
        camera_in_tool, scene_boxes, support_boxes, boxes_frame = _load_scene(
            FilePath(self.get_parameter("scene_config").value)
        )
        if boxes_frame == "world":
            offset = np.asarray(
                self.get_parameter("world_from_base_xyz").value, dtype=np.float64
            )
            scene_boxes[:, :3] -= offset
            support_boxes[:, :3] -= offset
        self.checker = UR5PointCloudCollisionChecker(
            self.kinematics,
            self.voxel_map.occupied_points(),
            box_obstacles=np.vstack((scene_boxes, support_boxes)),
            support_box_count=len(support_boxes),
            attached_spheres_local=wrist_camera_collision_spheres(camera_in_tool),
        )
        self.current_q: np.ndarray | None = None
        self.started = False
        self.awaiting_goal_q: np.ndarray | None = None
        self.sequence_cursor = 0
        self.goal_indices = (
            list(range(1, len(OBSTACLE_FIVE_GOALS_Q) + 1))
            if bool(self.get_parameter("goal_sequence_enabled").value)
            else [int(self.get_parameter("goal_index").value)]
        )
        self.ready_time = self.get_clock().now().nanoseconds * 1.0e-9 + float(
            self.get_parameter("planning_delay_s").value
        )
        self.path_pub = self.create_publisher(Path, "/ur_mntfields_arm/planned_path", 5)
        self.trajectory_pub = self.create_publisher(
            JointTrajectory, "/ur_mntfields_arm/joint_trajectory", 5
        )
        self.create_subscription(JointState, "/joint_states", self._joint_state_callback, 20)
        self.create_timer(0.5, self._maybe_plan)

    def _joint_state_callback(self, message: JointState) -> None:
        """Store joints in the kinematics model's canonical order."""
        indices = {name: index for index, name in enumerate(message.name)}
        if all(name in indices for name in JOINT_NAMES):
            self.current_q = np.asarray([message.position[indices[name]] for name in JOINT_NAMES])
            self._check_goal_reached()

    def _check_goal_reached(self) -> None:
        """Advance the sequence after the controller reaches the lifted endpoint."""
        if self.current_q is None or self.awaiting_goal_q is None:
            return
        tolerance = float(self.get_parameter("goal_reached_tolerance_rad").value)
        error = float(np.max(np.abs(self.current_q - self.awaiting_goal_q)))
        if error > tolerance:
            return
        completed_goal = self.goal_indices[self.sequence_cursor]
        self.get_logger().info(
            f"Reached SE(3) goal {completed_goal} with max_joint_error_rad={error:.4f}"
        )
        self.awaiting_goal_q = None
        self.sequence_cursor += 1
        if self.sequence_cursor >= len(self.goal_indices):
            self.get_logger().info("Completed the requested SE(3) goal sequence")
            return
        self.started = False
        now = self.get_clock().now().nanoseconds * 1.0e-9
        self.ready_time = now + float(self.get_parameter("between_goals_delay_s").value)

    def _publish_pose_path(self, poses: np.ndarray) -> None:
        """Publish the complete pose path on the RViz configured topic."""
        message = Path()
        message.header.frame_id = "base_link"
        message.header.stamp = self.get_clock().now().to_msg()
        for pose in np.asarray(poses).reshape(-1, 4, 4):
            stamped = PoseStamped()
            stamped.header = message.header
            stamped.pose.position.x, stamped.pose.position.y, stamped.pose.position.z = pose[:3, 3]
            quaternion = rotation_to_quaternion(pose[:3, :3])
            stamped.pose.orientation.x, stamped.pose.orientation.y = quaternion[:2]
            stamped.pose.orientation.z, stamped.pose.orientation.w = quaternion[2:]
            message.poses.append(stamped)
        self.path_pub.publish(message)

    def _publish_trajectory(self, path: np.ndarray) -> None:
        """Publish a time-parameterized joint trajectory for the simulator."""
        message = JointTrajectory()
        message.joint_names = JOINT_NAMES
        elapsed = 0.5
        maximum_speed = max(1.0e-3, float(self.get_parameter("maximum_joint_speed_rad_s").value))
        previous = np.asarray(path[0], dtype=np.float64)
        for configuration in np.asarray(path, dtype=np.float64):
            elapsed += max(0.08, float(np.max(np.abs(configuration - previous))) / maximum_speed)
            point = JointTrajectoryPoint()
            point.positions = configuration.tolist()
            point.time_from_start.sec = int(elapsed)
            point.time_from_start.nanosec = int((elapsed - int(elapsed)) * 1.0e9)
            message.points.append(point)
            previous = configuration
        self.trajectory_pub.publish(message)

    def _maybe_plan(self) -> None:
        """Plan once after controllers and the first joint state are available."""
        now = self.get_clock().now().nanoseconds * 1.0e-9
        if (
            self.started
            or self.awaiting_goal_q is not None
            or self.sequence_cursor >= len(self.goal_indices)
            or self.current_q is None
            or now < self.ready_time
        ):
            return
        self.started = True
        goal_index = self.goal_indices[self.sequence_cursor]
        if goal_index < 1 or goal_index > len(OBSTACLE_FIVE_GOALS_Q):
            self.get_logger().error("goal_index must be between 1 and 5")
            return
        goal_q = OBSTACLE_FIVE_GOALS_Q[goal_index - 1]
        plan = plan_se3_route_candidates(
            self.field, self.kinematics.fk(self.current_q), self.kinematics.fk(goal_q),
            self.current_q, self.kinematics, self.checker,
            candidate_count=int(self.get_parameter("rollout_candidates").value),
            direction_noise=float(self.get_parameter("rollout_direction_noise").value),
            random_seed=int(self.get_parameter("rollout_seed").value) + 1000 * goal_index,
            ik_backend=str(self.get_parameter("ik_backend").value),
            stop_on_first_safe=bool(self.get_parameter("stop_on_first_safe").value),
            clearance_margin_m=float(self.get_parameter("required_clearance_m").value),
        )
        rollout = plan.rollout
        self._publish_pose_path(rollout.poses)
        joint_path, failed_waypoint, ik_trace = (
            plan.joint_path, plan.failed_waypoint, plan.ik_trace
        )
        if not rollout.reached or failed_waypoint >= 0:
            self.get_logger().error(
                f"Route rejected: reached={rollout.reached} ik_failed_waypoint={failed_waypoint}"
                f" reason={ik_trace['failure_reason']} "
                f"collision_pruned={ik_trace['collision_pruned_branches']} "
                f"candidate={plan.candidate_index + 1}/{plan.candidates_tested}"
            )
            return
        dense = densify_joint_path(
            joint_path, float(self.get_parameter("maximum_joint_step_rad").value)
        )
        clearance = self.checker.clearance_batch(dense)
        minimum = float(np.min(clearance)) if len(clearance) else float("-inf")
        required = float(self.get_parameter("required_clearance_m").value)
        valid = bool(len(clearance) and np.all(clearance >= required))
        self.get_logger().info(
            f"SE(3) route goal={goal_index} poses={len(rollout.poses)} joints={len(dense)} "
            f"min_clearance_m={minimum:.4f} valid={valid} "
            f"candidate={plan.candidate_index + 1}/{plan.candidates_tested} "
            f"safe_candidates={plan.safe_candidates} execute={self.get_parameter('execute').value}"
        )
        if not valid:
            self.get_logger().error("Route is not collision-free; execution is blocked")
            return
        if bool(self.get_parameter("execute").value):
            self._publish_trajectory(dense)
            self.awaiting_goal_q = dense[-1].copy()
        else:
            self.get_logger().info("Preview-only mode: trajectory was not sent to Gazebo")


def main() -> None:
    """Run the SE(3) live-test node."""
    rclpy.init()
    node = SE3LiveTest()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
