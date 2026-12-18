"""Reconstruct the most recent complete FR5 scan without ROS or robot motion."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import open3d as o3d
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from segmentation import segment
from silhouette import outline, filter_pixels, depth_evidence, project, FREE_SPACE_MARGIN
from grasp_planning import markers, plan

RESULTS = Path(__file__).resolve().parent / "result"
VIEWS = {
    "worktable": (.75, .35, 1.),
    "front": (1., .25, .2),
    "right": (.15, .55, 1.),
    "left": (.25, .9, .45),
    "top": (1., .8, .12),
}


def newest_scan():
    files = list(RESULTS.glob("scan_*/workspace.json"))
    if not files:
        raise ValueError("촬영 폴더가 없습니다.")
    return max(files, key=lambda p: p.stat().st_mtime_ns).parent


def missing_views(folder):
    return [name for name in VIEWS if not (folder/f"{name}.npz").is_file()]


def latest():
    folder = newest_scan()
    missing = missing_views(folder)
    if missing:
        raise ValueError(f"{folder.name} 촬영 미완료 ({', '.join(missing)} 누락). 다시 스캔하세요.")
    return folder


def empty_mask(xyz, views):
    """Only remove individual points contradicted by three registered views."""
    votes = np.zeros(len(xyz), dtype=int)
    for nearest, k, pose in views:
        valid, uv, z = project(xyz, k, pose, nearest.shape)
        votes[valid] += nearest[uv] > z + FREE_SPACE_MARGIN
    return votes >= 3


def read_view(folder, name, config, *, obstacles=None):
    """Keep the same object ordering for reconstruction and downstream picks."""
    frame = _read_view(folder, name, config)
    points, objects = frame[:2]
    if name != 'worktable':
        return frame
    expected = config.get('expected_count')
    if len(objects) > (expected or 3):
        verify_excess(folder, config, points, objects, expected or 3, obstacles)
    if expected is not None and len(objects) != expected:
        raise CountMismatch(f'작업대 수량 불일치 | 공급 {expected}개, 교차 검증 후 {len(objects)}개')
    return frame


class CountMismatch(ValueError):
    pass


def verify_excess(folder, config, points, objects, expected, obstacles):
    """Size sets inspection order only. A candidate cannot register its own views."""
    wrist = []
    for name in VIEWS:
        if name == 'worktable' or not (folder/f'{name}.npz').is_file():
            continue
        _, detections, _, depth, intrinsic, pose = _read_view(folder,name,config)
        wrist.append((detections,depth_evidence(depth)[1],intrinsic.intrinsic_matrix,pose))
    if len(wrist) < 3:
        return
    removed = set()
    for i in sorted(range(len(objects)),key=lambda j:len(objects[j].pixels[0])):
        anchors = np.array([obj.center for j,obj in enumerate(objects) if j != i and j not in removed])
        if len(anchors) < expected:
            break
        views = []
        for detections,nearest,k,pose in wrist:
            matched,shift,_ = match(anchors,detections)
            if any(np.linalg.norm(obj.center+shift-objects[i].center)<.025 for obj in detections):
                break
            # match() uses zero shift when only one anchor is available.
            if len(matched) >= min(2,expected):
                aligned = pose.copy()
                aligned[:3,3] += shift
                views.append((nearest,k,aligned))
        else:
            if len(views) < 3:
                continue
            xyz = points[objects[i].pixels]
            empty = empty_mask(xyz,views)
            if empty.mean() < .95:
                continue
            remaining = xyz[~empty]
            if obstacles is not None:
                obstacles.extend(remaining.tolist())
            print(f'작업대 분리 영역 {len(xyz)}점 | 3시점 빈 공간 {empty.sum()}점 제외, '
                  f'미확인 {len(remaining)}점 충돌 검사 유지')
            removed.add(i)
    objects[:] = [obj for i,obj in enumerate(objects) if i not in removed]


def _read_view(folder, name, config):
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


def recover_right(reference, objects, points, frames):
    """Recover a shared translation only with three independent object matches."""
    if len(reference) != 3 or len(objects) != 3:
        return None
    centers = np.array([obj.center for obj in objects])
    costs = cdist(reference, centers)
    rows, cols = linear_sum_assignment(costs)
    offsets = reference[rows] - centers[cols]
    shift = np.median(offsets, axis=0)
    if not (.015 < np.linalg.norm(shift) <= .035 and abs(shift[2]) <= .008):
        return None
    initial = shift.copy()
    residual = np.linalg.norm(offsets-initial,axis=1)
    # A partial face biases the segmented centre. Try one shared step toward
    # the least-squares translation, bounded by one 2 mm reconstruction voxel.
    if np.any(residual > .012):
        step = offsets.mean(axis=0)-initial
        shift = initial + step / max(1.,np.linalg.norm(step)/.002)
        if not (.015 < np.linalg.norm(shift) <= .035 and abs(shift[2]) <= .008):
            return None
    corrected = cdist(reference, centers+shift)
    if (np.any(costs[rows,cols] > .040) or np.any(corrected[rows,cols] > .012)
            or np.any((corrected < .025).sum(axis=1) != 1)):
        return None
    errors = []
    for i,j in zip(rows,cols):
        # Use other registered surfaces, never this camera's own points.
        sources = [xyz[matched[i].pixels] for name,(xyz,matched,*_) in frames.items()
                   if name != 'right' and i in matched]
        sample = points[objects[j].pixels]
        if len(sources) < 2 or len(sample) < 180:
            return None
        tree = cKDTree(np.vstack(sources))
        sample = sample[::max(1,len(sample)//1000)]
        before = np.median(tree.query(sample)[0])
        after = np.median(tree.query(sample+shift)[0])
        if residual[i] > .012 and not after < np.median(tree.query(sample+initial)[0]):
            return None
        if not (after <= .006 and after < before):
            return None
        errors.append([round(float(costs[i,j]*1000),2),round(float(corrected[i,j]*1000),2)])
    return {int(i):objects[j] for i,j in zip(rows,cols)}, shift, errors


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


def saved_obstacles(folder):
    report = json.loads((folder/'reconstruction.json').read_text())
    points = np.asarray(report.get('obstacles_m', []), dtype=float).reshape(-1, 3)
    if not np.isfinite(points).all():
        raise ValueError('저장된 미확인 점 좌표 오류')
    return points


def load_shapes(folder):
    """Load the same filtered per-object points as the RGB view, in metres."""
    report = json.loads((folder/'reconstruction.json').read_text())
    items = report.get('objects', [])
    if (report.get('frame') != 'base_link' or report.get('units') != 'm'
            or report.get('missing_views') or not items
            or [item.get('id') for item in items] != list(range(1, len(items)+1))):
        raise ValueError('복원 좌표계, 시점 또는 물체 번호 오류. 다시 복원하세요.')
    shapes = []
    for item in items:
        number = item['id']
        path = folder/'objects'/f'object_{number:02}_shape.ply'
        if not path.is_file() or not item.get('shape_points'):
            raise ValueError(f'물체 {number} 정제 점군 누락. reconstruction.py --no-view로 다시 복원하세요.')
        cloud = o3d.io.read_point_cloud(str(path))
        xyz = np.asarray(cloud.points).copy()
        if len(xyz) != item['shape_points'] or not np.isfinite(xyz).all():
            raise ValueError(f'물체 {number} 정제 점군 오류. 다시 복원하세요.')
        shapes.append(xyz)
        print(f'물체 {number} | 충돌 검사에 복원 정제 점군 {len(xyz)}점 사용')
    return shapes


def reconstruct(folder, *, on_planning=None):
    config = json.loads((folder / "workspace.json").read_text())
    print(folder, flush=True)
    missing = missing_views(folder)
    if "worktable" in missing or len(VIEWS)-len(missing) < 2:
        raise ValueError("작업대 영상과 손목 영상이 필요합니다.")
    if missing:
        print(f"미완료 스캔 | {', '.join(missing)} 누락 | 복원 미리보기 전용, 파지점 생성 안 함")
        folder_out = folder / "partial"
    else:
        folder_out = folder
    output = folder_out / "objects"
    output.mkdir(parents=True, exist_ok=True)
    report = {"frame": "base_link", "units": "m", "views": {}, "objects": []}
    integration = o3d.pipelines.integration
    by_view = o3d.geometry.PointCloud()
    frames = {}
    evidence = {}
    report["obstacles_m"] = []
    # Process the right camera last so its fallback can check all other views.
    for name in sorted(VIEWS, key=lambda n: n == 'right'):
        if name in missing:
            continue
        points, objects, rgb, depth, intrinsic, pose = read_view(folder, name, config, obstacles=report["obstacles_m"])
        if name == "worktable":
            if not objects:
                raise ValueError("기준 작업대 영상에서 물체가 검출되지 않았습니다.")
            reference = np.array([obj.center for obj in objects])
            clouds = [o3d.geometry.PointCloud() for _ in objects]
            raw = [o3d.geometry.PointCloud() for _ in objects]
            outlines = [{} for _ in objects]
            volumes = [integration.ScalableTSDFVolume(
                voxel_length=.002, sdf_trunc=.008,
                color_type=integration.TSDFVolumeColorType.RGB8,
                depth_sampling_stride=1) for _ in objects]
        matched, shift, errors = match(reference, objects)
        if name == 'right' and not matched:
            recovered = recover_right(reference, objects, points, frames)
            if recovered is not None:
                matched, shift, errors = recovered
                print(f'우측 공통 보정 검증 통과 | 중심 오차 전후(mm) {errors}')
        pose[:3, 3] += shift
        evidence[name] = depth_evidence(depth)
        frames[name] = (points+shift, matched, rgb, depth, intrinsic, pose, errors, shift)
        for index, obj in matched.items():
            outlines[index][name] = (outline(rgb, obj.pixels), intrinsic.intrinsic_matrix, pose)
    for name, (points, matched, rgb, depth, intrinsic, pose, errors, shift) in frames.items():
        counts = {}
        rejected = {}
        depth_rejected = {}
        for index, obj in matched.items():
            original = o3d.geometry.PointCloud()
            original.points = o3d.utility.Vector3dVector(points[obj.pixels])
            original.colors = o3d.utility.Vector3dVector(rgb[obj.pixels]/255.)
            raw[index] += original
            stats = {}
            pixels = filter_pixels(points, obj.pixels, name, outlines[index], evidence, stats)
            depth_rejected[str(index+1)] = stats
            rejected[str(index+1)] = len(original.points)-len(pixels[0])
            part = o3d.geometry.PointCloud()
            part.points = o3d.utility.Vector3dVector(points[pixels])
            part.colors = o3d.utility.Vector3dVector(rgb[pixels]/255.)
            clouds[index] += part
            by_view += part.voxel_down_sample(.002).paint_uniform_color(VIEWS[name])
            integrate(volumes[index], rgb, depth, pixels, intrinsic, pose)
            counts[str(index+1)] = len(part.points)
        report["views"][name] = dict(translation_m=shift.tolist(), points_by_id=counts, rejected_by_id=rejected,
                                     depth_rejected_by_id=depth_rejected, center_error_before_after_mm=errors)
        removed = sum(sum(stats.values()) for stats in depth_rejected.values())
        print(f"{name:11} {len(matched)}/{len(reference)}  보정량(mm) {np.round(shift*1000, 1)}"
              f"  깊이 교차 검증 제외 {removed}점")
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
        if not len(mesh.triangles):
            raise ValueError(f"물체 {index}의 작은 표면 조각 제거 후 메시가 비었습니다. "
                             f"정제 점군 {len(cloud.points)}점, 스캔을 확인하세요.")
        mesh.compute_vertex_normals()
        # Archive unfiltered observations separately for offline diagnostics.
        obstacle = raw[index-1].voxel_down_sample(.002)
        obstacle, _ = obstacle.remove_radius_outlier(nb_points=5, radius=.006)
        raw[index-1] = obstacle
        write_cloud(output / f"object_{index:02}.ply", obstacle)
        write_cloud(output / f"object_{index:02}_shape.ply", cloud)
        if not o3d.io.write_triangle_mesh(str(output / f"object_{index:02}_mesh.ply"), mesh):
            raise OSError("물체 메시 저장 실패")
        clouds[index-1] = cloud
        merged += cloud
        surface += mesh
        from packing import measure
        dims = measure(np.asarray(cloud.points)*1000, np.asarray(config['plane']))
        report["objects"].append(dict(id=index, points=len(obstacle.points), shape_points=len(cloud.points),
                                      triangles=len(mesh.triangles), spec=dims))
        print(f"물체 {index} | 실측 {dims['shape']} | {np.round(dims['size_mm'],1)} mm")
        print(f"물체 {index} | {len(cloud.points)}점, 삼각형 {len(mesh.triangles)}개")
    folder = folder_out
    report["missing_views"] = missing
    write_cloud(folder / "merged.ply", merged)
    if not o3d.io.write_triangle_mesh(str(folder / "mesh.ply"), surface):
        raise OSError("통합 메시 저장 실패")
    (folder / "reconstruction.json").write_text(json.dumps(report, indent=2))
    if missing:
        return [by_view], [merged], [surface]
    if on_planning is not None:
        on_planning()
    extra = np.asarray(report["obstacles_m"]).reshape(-1, 3)*1000
    from scan_labels import save_labels
    save_labels(folder, frames, clouds)
    objects = plan(folder, clouds, config, extra=extra)
    preview = [merged.voxel_down_sample(.005).paint_uniform_color([.55, .67, .78])]
    preview.extend(markers(objects, clouds, np.asarray(config["plane"]), extra=extra))
    return [by_view], [merged], [surface], preview


def show(geometries, folder, inspector=None):
    view = o3d.visualization.VisualizerWithKeyCallback()
    mode = "4 Grasp   5 Check" if len(geometries) == 4 else "Partial scan"
    title = f"FR5 | 1 Views   2 RGB   3 Mesh   {mode}" if geometries else "FR5 | Check"
    if not geometries or len(geometries) == 4:
        title += "   N Object   T Angle   [ ] Step   G Peak   X Hide"
    if not view.create_window(title+"   Q Close", 1080, 720):
        raise RuntimeError("Open3D 창을 열 수 없습니다.")
    try:
        options = view.get_render_option()
        options.background_color = np.array([.10, .12, .15])
        options.mesh_show_back_face = True
        options.point_size = 3
        checking = False

        def draw(window, items, reset):
            window.clear_geometries()
            for geometry in items:
                window.add_geometry(geometry, reset_bounding_box=reset)
            if reset:
                control = window.get_view_control()
                control.set_front([1., -.25, .65])
                control.set_up([0., 0., 1.])
                control.set_zoom(.68 if checking else .48)
            return False

        def select(window, index):
            nonlocal checking
            reset = checking
            checking = False
            options.point_size = 2 if index == 3 else 3
            return draw(window, geometries[index], reset)

        def inspect(window, key):
            nonlocal inspector, checking
            if key != '5' and not checking:
                return False
            if inspector is None:
                from grasp_inspection import Inspector
                try:
                    inspector = Inspector(folder, load_shapes(folder))
                except (ValueError, OSError) as exc:
                    print(exc, flush=True)
                    return False
            reset = not checking or key in '5NT'
            checking = True
            inspector.change(key)
            options.point_size = 3
            return draw(window, inspector.render(), reset)

        if geometries:
            geometries[2][0].paint_uniform_color([.65, .78, .85])
            draw(view, geometries[2], True)
            select(view, 3 if len(geometries) == 4 else 1)
            for index in range(len(geometries)):
                view.register_key_callback(ord("1")+index, lambda win, i=index: select(win, i))
        if not geometries or len(geometries) == 4:
            for key in '5NT[]GX':
                view.register_key_callback(ord(key), lambda win, k=key: inspect(win, k))
            if inspector is not None:
                inspect(view, '5')
        view.run()
    finally:
        view.destroy_window()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path)
    parser.add_argument("--no-view", action="store_true")
    parser.add_argument("--inspect", type=int, metavar="ID", help="재복원 없이 저장한 물체의 AG95 간섭 자세 확인")
    args = parser.parse_args()
    try:
        folder = args.folder or newest_scan()
        if args.inspect is not None:
            from grasp_inspection import Inspector
            inspector = Inspector(folder, load_shapes(folder), args.inspect)
            if args.no_view:
                for direction in range(len(inspector.options[args.inspect])):
                    if direction:
                        inspector.change('T')
                    list(inspector.render())
            else:
                show([], folder, inspector)
        else:
            geometries = reconstruct(folder)
            if not args.no_view:
                show(geometries, folder)
    except (OSError, ValueError, RuntimeError) as exc:
        raise SystemExit(str(exc))
