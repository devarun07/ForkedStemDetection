import numpy as np
from collections import defaultdict, Counter
from scipy.spatial import cKDTree
from L1_medial_helper import *


def merge_small_superpoints_regions(points, labels, min_size=30, k_neighbors=10):
    """
    Merge small superpoints into nearby larger ones using a stable region-growing strategy.
    Performs one merge per iteration to avoid oscillations.
    """
    labels = np.asarray(labels)
    tree = cKDTree(points)

    while True:
        merged_this_round = False
        unique_labels = np.unique(labels)

        # Compute sizes
        label_sizes = {lbl: np.sum(labels == lbl) for lbl in unique_labels}

        # Try merging each small superpoint
        for lbl in unique_labels:
            size = label_sizes[lbl]
            if size >= min_size:
                continue  # this label is big enough

            # Get points belonging to this small superpoint
            idxs = np.where(labels == lbl)[0]

            neighbor_labels = []

            # Collect neighbor labels
            for idx in idxs:
                # Query k+1 neighbors to remove self
                _, neigh_idx = tree.query(points[idx], k=k_neighbors + 1)
                neigh_idx = neigh_idx[1:]   # remove self

                neigh_lbls = labels[neigh_idx]
                neigh_lbls = neigh_lbls[neigh_lbls != lbl]  # remove same label
                neighbor_labels.extend(neigh_lbls)

            if len(neighbor_labels) == 0:
                # No valid neighbors; skip
                continue

            # Choose the most frequent neighboring label
            target_lbl = Counter(neighbor_labels).most_common(1)[0][0]

            # Only merge small → larger or equal-size labels to avoid oscillation
            if label_sizes[target_lbl] >= size:
                labels[idxs] = target_lbl
                merged_this_round = True
                break  # restart main loop with updated labels

        if not merged_this_round:
            break  # no more merges possible

    return labels


def create_voxel_wireframe_3d(center, voxel_size):
    """
    Creates the 8 corners of a voxel cube for 3D visualization or bounding box representation.
    
    Args:
        center (np.ndarray): shape (3,), center of the voxel.
        voxel_size (float): size of the voxel cube.
    
    Returns:
        np.ndarray: shape (8, 3), coordinates of the cube corners.
    """
    half = voxel_size / 2
    offsets = np.array([
        [-half, -half, -half],
        [-half, -half,  half],
        [-half,  half, -half],
        [-half,  half,  half],
        [ half, -half, -half],
        [ half, -half,  half],
        [ half,  half, -half],
        [ half,  half,  half]
    ])
    return center + offsets


def uniform_voxelization_3d(points, voxel_size, min_points_per_voxel=4):
    """
    3D version of voxelization.

    Args:
        points (np.ndarray): shape (N, 3) — x, y, z.
        voxel_size (float): size of the voxel cube.
        min_points_per_voxel (int): minimum number of points to keep the voxel.

    Returns:
        voxel_centroids: ndarray of centroids for valid voxels.
        voxel_boxes: list of corner coordinates of each valid voxel.
        voxel_dict: dict of voxel_idx -> list of points (filtered by min_points_per_voxel).
    """
    voxel_dict_all = defaultdict(list)
    voxel_boxes = []
    voxel_centroids = []
    voxel_dict = {}

    # Origin = minimum corner of the bounding box
    voxel_origin = np.min(points, axis=0)

    for pt in points:
        voxel_idx = tuple(np.floor((pt - voxel_origin) / voxel_size).astype(int))
        voxel_dict_all[voxel_idx].append(pt)

    for voxel_idx, pts in voxel_dict_all.items():
        if len(pts) >= min_points_per_voxel:
            pts_np = np.array(pts)
            centroid = pts_np.mean(axis=0)
            voxel_centroids.append(centroid)

            voxel_center = np.array(voxel_idx) * voxel_size + voxel_origin + voxel_size / 2
            wireframe = create_voxel_wireframe_3d(voxel_center, voxel_size)
            voxel_boxes.append(wireframe)

            voxel_dict[voxel_idx] = pts

    return np.array(voxel_centroids), voxel_boxes, voxel_dict
