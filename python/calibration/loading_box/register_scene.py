"""Register measured AABBs in MoveIt without commanding robot motion."""
import argparse
import json
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import Pose
from moveit_msgs.msg import AttachedCollisionObject, CollisionObject, PlanningScene
from moveit_msgs.srv import ApplyPlanningScene
from shape_msgs.msg import SolidPrimitive


def build_scene(bounds):
    scene = PlanningScene(is_diff=True)
    scene.robot_state.is_diff = True
    for key in ("lower_profile", "camera_post", "tool_envelope"):
        attached = key == "tool_envelope"
        frame = "fairino_flange" if attached else "base_link"
        limits = np.asarray(bounds.get(key), dtype=float)
        if (limits.shape != (2, 3) or not np.isfinite(limits).all()
                or np.any(limits[0] >= limits[1])):
            raise ValueError(f"{key}: enter minimum and maximum XYZ in {frame}, in mm")
        obj = CollisionObject(id=f"loading_box_calibration_{key}", operation=CollisionObject.ADD)
        obj.header.frame_id = frame
        obj.pose.orientation.w = 1.0
        pose = Pose()
        pose.orientation.w = 1.0
        pose.position.x, pose.position.y, pose.position.z = (limits[0] + limits[1]) / 2000
        size = ((limits[1] - limits[0]) / 1000).tolist()
        obj.primitives = [SolidPrimitive(type=SolidPrimitive.BOX, dimensions=size)]
        obj.primitive_poses = [pose]
        if attached:
            scene.robot_state.attached_collision_objects.append(AttachedCollisionObject(
                link_name=frame, object=obj,
                touch_links=[frame, "wrist3_link", "wrist_link", "wrist_bottom_screw_frame"]))
        else:
            scene.world.collision_objects.append(obj)
    return scene


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bounds", type=Path, help="JSON with measured min/max XYZ in mm, including clearance")
    args = parser.parse_args()
    try:
        scene = build_scene(json.loads(args.bounds.read_text()))
    except (OSError, ValueError, TypeError, AttributeError) as error:
        parser.error(str(error))
    rclpy.init()
    node = rclpy.create_node("register_loading_box_geometry")
    try:
        client = node.create_client(ApplyPlanningScene, "/apply_planning_scene")
        if not client.wait_for_service(timeout_sec=4):
            raise SystemExit("MoveIt /apply_planning_scene unavailable")
        future = client.call_async(ApplyPlanningScene.Request(scene=scene))
        rclpy.spin_until_future_complete(node, future, timeout_sec=5)
        if not future.done() or not future.result().success:
            raise SystemExit("MoveIt scene registration unconfirmed")
        print("Geometry registered. Check placement in RViz before calibration.")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
