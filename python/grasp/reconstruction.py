"""Reconstruct the most recent complete FR5 scan without ROS or robot motion."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import open3d as o3d
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from segmentation import segment
from grasp_planning import markers, plan

RESULTS = Path(__file__).resolve().parent / "result"
VIEWS = {
    "worktable": (.75, .35, 1.),
    "front": (1., .25, .2),
    "right": (.15, .55, 1.),
    "left": (.25, .9, .45),
    "top": (1., .8, .12),
}


def latest():
    for top in sorted(RESULTS.glob("scan_*/top.npz"), key=lambda p: p.stat().st_mtime, reverse=True):
        folder = top.parent
        if all((folder / f"{name}.npz").is_file() for name in VIEWS) and (folder / "workspace.json").exists():
            return folder
    raise ValueError("다섯 시점이 저장된 촬영 폴더가 없습니다.")


def read_view(folder, name, config):
    with np.load(folder / f"{name}.npz") as data:
        depth = data["depth_m"]
        rgb = cv2.cvtColor(data["bgr"], cv2.COLOR_BGR2RGB)
        pose = data["base_T_optical"]
        k = data["k"].reshape(3, 3)
        distortion = data["d"]
    h, w = depth.shape
    # Use the same pinhole image for TSDF projection and point extraction.
    if np.any(distortion):
        maps = cv2.initUndistortRectifyMap(k, distortion, None, k, (w, h), cv2.CV_32FC1)
        depth = cv2.remap(depth, *maps, cv2.INTER_NEAREST)
        rgb = cv2.remap(rgb, *maps, cv2.INTER_LINEAR)
    v, u = np.indices(depth.shape)
    rays = np.stack(((u-k[0, 2])/k[0, 0], (v-k[1, 2])/k[1, 1], np.ones_like(u)), axis=-1)
    camera = SimpleNamespace(origin=pose[:3, 3], rays=rays @ pose[:3, :3].T)
    points, objects = segment(camera, depth, config)
    intrinsic = o3d.camera.PinholeCameraIntrinsic(w, h, k[0, 0], k[1, 1], k[0, 2], k[1, 2])
    return points, objects, rgb, depth, intrinsic, pose


def match(reference, objects):
    """Estimate one translation per view, never move objects independently."""
    if not objects:
        return {}, np.zeros(3), []
    centers = np.array([obj.center for obj in objects])
    costs = cdist(reference, centers)
    pairs = [(i, j) for i, j in zip(*linear_sum_assignment(costs)) if costs[i, j] < .025]
    if not pairs:
        return {}, np.zeros(3), []
    offsets = np.array([reference[i]-centers[j] for i, j in pairs])
    shift = np.median(offsets, axis=0) if len(pairs) >= 2 else np.zeros(3)
    if np.linalg.norm(shift) > .015:
        return {}, np.zeros(3), []
    residuals = np.linalg.norm(offsets-shift, axis=1)
    matched = {int(i): objects[j] for (i, j), err in zip(pairs, residuals) if err <= .012}
    errors = [[round(float(before*1000), 2), round(float(after*1000), 2)]
              for before, after in zip(np.linalg.norm(offsets, axis=1), residuals)]
    return matched, shift, errors


def integrate(volume, rgb, depth, pixels, intrinsic, pose):
    masked = np.zeros_like(depth, dtype=np.float32)
    masked[pixels] = depth[pixels]
    image = o3d.geometry.RGBDImage.create_from_color_and_depth(
        o3d.geometry.Image(rgb), o3d.geometry.Image(masked),
        depth_scale=1., depth_trunc=3., convert_rgb_to_intensity=False)
    volume.integrate(image, intrinsic, np.linalg.inv(pose))


def write_cloud(path, cloud):
    if not o3d.io.write_point_cloud(str(path), cloud):
        raise OSError(f"점군 저장 실패 {path}")


def reconstruct(folder):
    config = json.loads((folder / "workspace.json").read_text())
    print(folder, flush=True)
    output = folder / "objects"
    output.mkdir(exist_ok=True)
    report = {"frame": "base_link", "units": "m", "views": {}, "objects": []}
    integration = o3d.pipelines.integration
    by_view = o3d.geometry.PointCloud()
    for name, color in VIEWS.items():
        points, objects, rgb, depth, intrinsic, pose = read_view(folder, name, config)
        if name == "worktable":
            if not objects:
                raise ValueError("기준 작업대 영상에서 물체가 검출되지 않았습니다.")
            reference = np.array([obj.center for obj in objects])
            clouds = [o3d.geometry.PointCloud() for _ in objects]
            volumes = [integration.ScalableTSDFVolume(
                voxel_length=.002, sdf_trunc=.008,
                color_type=integration.TSDFVolumeColorType.RGB8,
                depth_sampling_stride=1) for _ in objects]
        matched, shift, errors = match(reference, objects)
        pose[:3, 3] += shift
        counts = {}
        for index, obj in matched.items():
            pixels = obj.pixels
            part = o3d.geometry.PointCloud()
            part.points = o3d.utility.Vector3dVector(points[pixels]+shift)
            part.colors = o3d.utility.Vector3dVector(rgb[pixels]/255.)
            clouds[index] += part
            by_view += part.voxel_down_sample(.002).paint_uniform_color(color)
            integrate(volumes[index], rgb, depth, pixels, intrinsic, pose)
            counts[str(index+1)] = len(part.points)
        report["views"][name] = dict(translation_m=shift.tolist(), points_by_id=counts,
                                     center_error_before_after_mm=errors)
        print(f"{name:11} {len(matched)}/{len(reference)}  보정량(mm) {np.round(shift*1000, 1)}")
    merged = o3d.geometry.PointCloud()
    surface = o3d.geometry.TriangleMesh()
    for index, (cloud, volume) in enumerate(zip(clouds, volumes), 1):
        cloud = cloud.voxel_down_sample(.002)
        cloud, _ = cloud.remove_radius_outlier(nb_points=5, radius=.006)
        mesh = volume.extract_triangle_mesh()
        if not len(mesh.triangles):
            raise ValueError(f"물체 {index} 표면 복원에 필요한 깊이점이 부족합니다.")
        labels, sizes, _ = mesh.cluster_connected_triangles()
        mesh.remove_triangles_by_mask(np.asarray(sizes)[np.asarray(labels)] < 25)
        mesh.remove_unreferenced_vertices()
        mesh.compute_vertex_normals()
        write_cloud(output / f"object_{index:02}.ply", cloud)
        if not o3d.io.write_triangle_mesh(str(output / f"object_{index:02}_mesh.ply"), mesh):
            raise OSError("물체 메시 저장 실패")
        clouds[index-1] = cloud
        merged += cloud
        surface += mesh
        report["objects"].append(dict(id=index, points=len(cloud.points), triangles=len(mesh.triangles)))
        print(f"물체 {index} | {len(cloud.points)}점, 삼각형 {len(mesh.triangles)}개")
    write_cloud(folder / "merged.ply", merged)
    if not o3d.io.write_triangle_mesh(str(folder / "mesh.ply"), surface):
        raise OSError("통합 메시 저장 실패")
    (folder / "reconstruction.json").write_text(json.dumps(report, indent=2))
    objects = plan(folder, clouds, config)
    preview = [merged.voxel_down_sample(.005).paint_uniform_color([.55, .67, .78])]
    preview.extend(markers(objects))
    return [by_view], [merged], [surface], preview


def show(geometries):
    view = o3d.visualization.VisualizerWithKeyCallback()
    if not view.create_window("FR5 | 1 Views   2 RGB   3 Mesh   4 Grasp   Q Close", 1080, 720):
        raise RuntimeError("Open3D 창을 열 수 없습니다.")
    try:
        options = view.get_render_option()
        options.background_color = np.array([.10, .12, .15])
        options.mesh_show_back_face = True
        options.point_size = 3
        # Neutral shading makes the black surfaces and unobserved gaps visible.
        geometries[2][0].paint_uniform_color([.65, .78, .85])
        view.add_geometry(geometries[2][0])
        control = view.get_view_control()
        control.set_front([1., -.25, .65])
        control.set_up([0., 0., 1.])
        control.set_zoom(.48)

        def select(window, index):
            window.clear_geometries()
            options.point_size = 2 if index == 3 else 3
            for geometry in geometries[index]:
                window.add_geometry(geometry, reset_bounding_box=False)
            return False

        select(view, 3)
        for index in range(4):
            view.register_key_callback(ord("1")+index, lambda win, i=index: select(win, i))
        view.run()
    finally:
        view.destroy_window()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path)
    parser.add_argument("--no-view", action="store_true")
    args = parser.parse_args()
    try:
        geometries = reconstruct(args.folder or latest())
        if not args.no_view:
            show(geometries)
    except (OSError, ValueError, RuntimeError) as exc:
        raise SystemExit(str(exc))
