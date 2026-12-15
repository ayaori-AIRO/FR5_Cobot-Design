"""OpenCV workspace selection and Open3D point-cloud display."""
import colorsys

import cv2
import numpy as np
import open3d as o3d


WINDOW = "Worktable | Click corners - Right undo - S save - R reset - Q quit"


def color(number):
    return colorsys.hsv_to_rgb((number * .618) % 1, .8, 1)


def draw(frame, corners, objects, status):
    image = frame.copy()
    if corners:
        cv2.polylines(image, [np.int32(corners)], len(corners) == 4, (40, 230, 255), 2)
        for i, point in enumerate(corners, 1):
            cv2.circle(image, tuple(point), 4, (10, 220, 255), -1)
            cv2.putText(image, str(i), tuple(point), 0, .55, (0, 0, 255), 2)
    lines = [status]
    for obj in sorted(objects, key=lambda item: item.number):
        bgr = tuple(int(255*x) for x in color(obj.number)[::-1])
        rows, cols = obj.pixels
        hull = cv2.convexHull(np.column_stack((cols, rows)).astype(np.int32))
        cv2.polylines(image, [hull], True, bgr, 2)
        anchor = (int(cols.mean()), int(rows.mean()))
        cv2.putText(image, f"#{obj.number}", anchor, 0, .6, (0, 0, 0), 4)
        cv2.putText(image, f"#{obj.number}", anchor, 0, .6, bgr, 2)
        x, y, z = obj.center * 1000
        w, length = obj.size * 1000
        lines.append(f"#{obj.number}  top XYZ {x:.0f} {y:.0f} {z:.0f}   {w:.0f} x {length:.0f}   H {obj.height*1000:.0f} mm")
    if objects:
        lines.append("Grasp: not evaluated | Pick: pending")
    for i, line in enumerate(lines):
        cv2.putText(image, line, (10, 21+i*21), 0, .48, (0, 0, 0), 3)
        cv2.putText(image, line, (10, 21+i*21), 0, .48, (255, 255, 255), 1)
    cv2.imshow(WINDOW, image)


class Cloud:
    def __init__(self):
        self.view = o3d.visualization.Visualizer()
        if not self.view.create_window("Worktable 3D | RGB / Object IDs", 760, 540, 720, 80):
            raise RuntimeError("Open3D 창을 열 수 없습니다.")
        self.cloud = o3d.geometry.PointCloud()
        self.added = False
        self.view.get_render_option().point_size = 3

    def update(self, points, frame, objects, by_id):
        if not objects:
            if self.added:
                self.view.clear_geometries()
                self.added = False
            return
        xyz, colors = [], []
        for obj in objects:
            surface = points[obj.pixels]
            xyz.append(surface)
            if by_id:
                colors.append(np.tile(color(obj.number), (len(surface), 1)))
            else:
                colors.append(frame[obj.pixels][:, ::-1]/255.)
        self.cloud.points = o3d.utility.Vector3dVector(np.vstack(xyz))
        self.cloud.colors = o3d.utility.Vector3dVector(np.vstack(colors))
        if not self.added:
            self.view.add_geometry(self.cloud)
            self.added = True
            control = self.view.get_view_control()
            control.set_front([1, 0, 1])
            control.set_up([0, 0, 1])
        else:
            self.view.update_geometry(self.cloud)
        self.view.update_renderer()
