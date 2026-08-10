"""Launch Gazebo/RViz and test one SE(3) field route with custom IK."""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description() -> LaunchDescription:
    """Compose the simulator base launch with the delayed SE(3) test node."""
    sim_package = FindPackageShare("ur_mntfields_arm_sim")
    base = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution([sim_package, "launch", "ur5_box_teleop_gz.launch.py"])
        ),
        launch_arguments={
            "sim_launch_rviz": LaunchConfiguration("sim_launch_rviz"),
            "scene_variant": LaunchConfiguration("scene_variant"),
        }.items(),
    )
    tester = Node(
        package="ur_mntfields_arm",
        executable="se3_live_test",
        name="se3_live_test",
        output="screen",
        parameters=[{
            "use_sim_time": True,
            "checkpoint": LaunchConfiguration("checkpoint"),
            "voxel_map": LaunchConfiguration("voxel_map"),
            "scene_config": LaunchConfiguration("scene_config"),
            "goal_index": LaunchConfiguration("goal_index"),
            "goal_sequence_enabled": LaunchConfiguration("goal_sequence_enabled"),
            "execute": LaunchConfiguration("execute"),
            "device": LaunchConfiguration("device"),
            "rollout_candidates": LaunchConfiguration("rollout_candidates"),
            "rollout_direction_noise": LaunchConfiguration("rollout_direction_noise"),
            "rollout_seed": LaunchConfiguration("rollout_seed"),
            "stop_on_first_safe": LaunchConfiguration("stop_on_first_safe"),
            "required_clearance_m": LaunchConfiguration("required_clearance_m"),
            "ik_backend": LaunchConfiguration("ik_backend"),
        }],
    )
    return LaunchDescription([
        DeclareLaunchArgument("sim_launch_rviz", default_value="true"),
        DeclareLaunchArgument(
            "scene_variant", default_value="obstacles", choices=["free", "obstacles"]
        ),
        DeclareLaunchArgument("execute", default_value="false"),
        DeclareLaunchArgument("goal_index", default_value="1"),
        DeclareLaunchArgument("goal_sequence_enabled", default_value="true"),
        DeclareLaunchArgument("device", default_value="cuda:0"),
        DeclareLaunchArgument("rollout_candidates", default_value="24"),
        DeclareLaunchArgument("rollout_direction_noise", default_value="0.70"),
        DeclareLaunchArgument("rollout_seed", default_value="41"),
        DeclareLaunchArgument("stop_on_first_safe", default_value="true"),
        DeclareLaunchArgument("required_clearance_m", default_value="0.005"),
        DeclareLaunchArgument("ik_backend", default_value="beam"),
        DeclareLaunchArgument(
            "checkpoint",
            default_value="/home/mayank/ur_ws/offline_testing/se3_workspace_objects/model/se3_field_final.pt",
        ),
        DeclareLaunchArgument(
            "voxel_map",
            default_value="/home/mayank/ur_ws/online_runs/workspace_objects_v1_001/model/voxel_map_final.npz",
        ),
        DeclareLaunchArgument(
            "scene_config",
            default_value=PathJoinSubstitution([sim_package, "config", "sim_scene_obstacles.yaml"]),
        ),
        base,
        TimerAction(period=10.0, actions=[tester]),
    ])
