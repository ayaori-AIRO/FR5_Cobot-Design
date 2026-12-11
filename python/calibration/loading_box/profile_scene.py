"""Use the collision geometry already registered in the active MoveIt scene."""
from handeye_motion import JOINTS, Replay
from moveit_msgs.msg import PlanningSceneComponents
from moveit_msgs.srv import GetPlanningScene, GetStateValidity


class ProfileAwareReplay(Replay):
    def __init__(self, node, feedback):
        super().__init__(node, feedback)
        self.scene = node.create_client(GetPlanningScene, "/get_planning_scene")
        self.validity = node.create_client(GetStateValidity, "/check_state_validity")

    def visit(self, target, **kwargs):
        if not self.scene.wait_for_service(timeout_sec=2.) or not self.validity.wait_for_service(timeout_sec=2.):
            raise ValueError("MoveIt planning scene unavailable")
        request = GetPlanningScene.Request()
        request.components.components = (PlanningSceneComponents.WORLD_OBJECT_GEOMETRY |
                                         PlanningSceneComponents.ROBOT_STATE_ATTACHED_OBJECTS |
                                         PlanningSceneComponents.OCTOMAP)
        scene = self.wait(self.scene.call_async(request), 3.).scene
        world_ids = {obj.id for obj in scene.world.collision_objects if obj.primitives or obj.meshes}
        required = {"loading_box_calibration_lower_profile", "loading_box_calibration_camera_post"}
        if not required.issubset(world_ids) and not scene.world.octomap.octomap.data:
            raise ValueError("MoveIt needs the measured workspace obstacles (lower profile and camera post) "
                             "or a registered workspace occupancy map before automatic motion")
        if not any(a.link_name in ("fairino_flange", "wrist3_link") and
                   a.object.id == "loading_box_calibration_tool_envelope" and
                   (a.object.primitives or a.object.meshes)
                   for a in scene.robot_state.attached_collision_objects):
            raise ValueError("Attach the gripper and board collision envelope to fairino_flange in MoveIt "
                             "with ID loading_box_calibration_tool_envelope")
        for label, joints in (("current", self.measured()), ("target", target)):
            check = GetStateValidity.Request()
            check.robot_state.is_diff = True
            check.robot_state.joint_state.name = JOINTS
            check.robot_state.joint_state.position = joints.tolist()
            if not self.wait(self.validity.call_async(check), 3.).valid:
                raise ValueError(f"Invalid {label} pose in MoveIt scene")
        super().visit(target, **kwargs)
