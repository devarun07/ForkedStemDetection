import numpy as np
import open3d as o3d
import matplotlib.pyplot as plt



def visualize_superpoints_side_by_side(points1, points2, superpoint_labels1, superpoint_labels2):
    """
    Visualize two superpoint segmentations side-by-side in Open3D
    with consistent, deterministic colors for each label.
    """
    vis_objects = []

    # Deterministic color from label ID (same label -> same color)
    def color_from_label(label):
        rng = np.random.RandomState(label)   # seed by label
        return rng.rand(3)                  # always same color for same label

    # --- FIRST SEGMENTATION ---
    if superpoint_labels1 is not None:
        labels = np.asarray(superpoint_labels1)
        colors = np.array([color_from_label(lbl) for lbl in labels])

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points1)
        pcd.colors = o3d.utility.Vector3dVector(colors)
        vis_objects.append(pcd)

    # --- SECOND SEGMENTATION ---
    if superpoint_labels2 is not None:
        labels = np.asarray(superpoint_labels2)
        colors = np.array([color_from_label(lbl) for lbl in labels])

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points2)
        pcd.colors = o3d.utility.Vector3dVector(colors)
        vis_objects.append(pcd)

    # --- DRAW ---
    o3d.visualization.draw_geometries(vis_objects)





def visualize_points_and_skeleton(
    points,
    skeleton_points,
    skeleton_edges=None,
    point_size=2.0
):
    """
    Visualize original points together with a skeleton in Open3D.

    Args:
        points (np.ndarray): (N, 3) original point cloud.
        skeleton_points (np.ndarray): (M, 3) skeleton nodes/points.
        skeleton_edges (np.ndarray | list[tuple[int,int]] | None):
            Optional connectivity for the skeleton as edges over skeleton_points indices.
            If provided, displayed as a LineSet.
        point_size (float): Render size for original points.
        skeleton_point_size (float): Render size for skeleton points.
        show_axes (bool): If True, adds a coordinate frame.

    Notes:
        - If skeleton_edges is None, the skeleton is shown as red points only.
        - If skeleton_edges is provided, the skeleton is shown as red points + red lines.
        - Uses deterministic colors (original points gray, skeleton red).
    """

    # --- Validate inputs ---
    points = np.asarray(points, dtype=np.float64)
    skeleton_points = np.asarray(skeleton_points, dtype=np.float64)

    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"`points` must be (N,3), got {points.shape}")
    if skeleton_points.ndim != 2 or skeleton_points.shape[1] != 3:
        raise ValueError(f"`skeleton_points` must be (M,3), got {skeleton_points.shape}")

    geometries = []

    # --- Original points (gray) ---
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    gray = np.full((points.shape[0], 3), 0.65, dtype=np.float64)
    pcd.colors = o3d.utility.Vector3dVector(gray)
    geometries.append(pcd)

    # --- Skeleton points (red) ---
    skel_pcd = o3d.geometry.PointCloud()
    skel_pcd.points = o3d.utility.Vector3dVector(skeleton_points)
    red = np.tile(np.array([[1.0, 0.0, 0.0]], dtype=np.float64), (skeleton_points.shape[0], 1))
    skel_pcd.colors = o3d.utility.Vector3dVector(red)
    geometries.append(skel_pcd)

    # --- Skeleton edges as LineSet (optional) ---
    if skeleton_edges is not None:
        edges = np.asarray(skeleton_edges, dtype=np.int32)
        if edges.ndim != 2 or edges.shape[1] != 2:
            raise ValueError(f"`skeleton_edges` must be (E,2), got {edges.shape}")

        lineset = o3d.geometry.LineSet()
        lineset.points = o3d.utility.Vector3dVector(skeleton_points)
        lineset.lines = o3d.utility.Vector2iVector(edges)
        line_colors = np.tile(np.array([[1.0, 0.0, 0.0]], dtype=np.float64), (edges.shape[0], 1))
        lineset.colors = o3d.utility.Vector3dVector(line_colors)
        geometries.append(lineset)

    # --- Render with adjustable point sizes ---
    def _draw(vis):
        opt = vis.get_render_option()
        opt.point_size = float(point_size)
        opt.background_color = np.array([0.0, 0.0, 0.0])
        # You can’t set separate point sizes per-geometry in classic Open3D draw_geometries.
        # If you need that, use the O3DVisualizer (GUI) path.
        return False

    o3d.visualization.draw_geometries_with_animation_callback(geometries, _draw)




