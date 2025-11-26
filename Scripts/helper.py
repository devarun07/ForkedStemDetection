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
