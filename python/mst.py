import numpy as np
import open3d as o3d

from scipy.spatial.distance import pdist, squareform
from scipy.sparse.csgraph import minimum_spanning_tree


def mst_complete_graph(skeleton_points: np.ndarray) -> np.ndarray:
    """
    Minimum Spanning Tree (MST) on the complete graph of skeleton points
    (i.e., every pair is a candidate edge; weight = Euclidean distance).

    Args:
        skeleton_points (np.ndarray): (M,3) skeleton node coordinates.

    Returns:
        edges (np.ndarray): (M-1,2) undirected edge list (i<j) over node indices.

    Notes:
        - Time/Memory: O(M^2). This becomes heavy quickly.
          Rough guidance:
            M=2,000 -> dist matrix ~ 32 MB (float64) but compute time noticeable
            M=10,000 -> dist matrix ~ 800 MB (float64) and likely to crash
    """
    X = np.asarray(skeleton_points, dtype=np.float64)
    if X.ndim != 2 or X.shape[1] != 3:
        raise ValueError(f"skeleton_points must be (M,3), got {X.shape}")
    M = X.shape[0]
    if M < 2:
        return np.empty((0, 2), dtype=np.int32)

    # Build full pairwise distance matrix
    D = squareform(pdist(X, metric="euclidean"))

    # Compute MST (SciPy returns a sparse directed representation)
    T = minimum_spanning_tree(D).tocoo()

    # Extract edges
    edges = np.vstack([T.row, T.col]).T.astype(np.int32)
    edges = np.sort(edges, axis=1)
    edges = np.unique(edges, axis=0)
    return edges


def visualize_points_with_skeleton_mst(
    points: np.ndarray,
    skeleton_points: np.ndarray,
    mst_edges: np.ndarray,
    point_size: float = 2.0,
    white_background: bool = True,
    show_axes: bool = True,
):
    """
    Visualize raw points (gray) + skeleton points (red) + MST edges (red lines) in Open3D.
    """
    points = np.asarray(points, dtype=np.float64)
    skel = np.asarray(skeleton_points, dtype=np.float64)
    edges = np.asarray(mst_edges, dtype=np.int32)

    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"`points` must be (N,3), got {points.shape}")
    if skel.ndim != 2 or skel.shape[1] != 3:
        raise ValueError(f"`skeleton_points` must be (M,3), got {skel.shape}")
    if edges.ndim != 2 or edges.shape[1] != 2:
        raise ValueError(f"`mst_edges` must be (E,2), got {edges.shape}")

    geoms = []

    # Raw points in light gray
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(np.full((points.shape[0], 3), 0.75))
    geoms.append(pcd)

    # Skeleton points in red
    skel_pcd = o3d.geometry.PointCloud()
    skel_pcd.points = o3d.utility.Vector3dVector(skel)
    skel_pcd.colors = o3d.utility.Vector3dVector(np.tile([1.0, 0.0, 0.0], (skel.shape[0], 1)))
    geoms.append(skel_pcd)

    # MST edges as red lines
    if edges.shape[0] > 0:
        lineset = o3d.geometry.LineSet()
        lineset.points = o3d.utility.Vector3dVector(skel)
        lineset.lines = o3d.utility.Vector2iVector(edges)
        lineset.colors = o3d.utility.Vector3dVector(np.tile([1.0, 0.0, 0.0], (edges.shape[0], 1)))
        geoms.append(lineset)

    if show_axes:
        extent = np.linalg.norm(points.max(axis=0) - points.min(axis=0))
        axis_size = max(0.25, 0.15 * extent) if np.isfinite(extent) and extent > 0 else 1.0
        geoms.append(o3d.geometry.TriangleMesh.create_coordinate_frame(size=axis_size))

    def _cb(vis):
        opt = vis.get_render_option()
        opt.point_size = float(point_size)
        if white_background:
            opt.background_color = np.array([1.0, 1.0, 1.0])  # remove black background
        return False

    o3d.visualization.draw_geometries_with_animation_callback(geoms, _cb)


# ------------------------
# Example usage (your case)
# ------------------------
# mst_edges = mst_complete_graph(skeleton_points)
# visualize_points_with_skeleton_mst(points, skeleton_points, mst_edges, point_size=2.0)
