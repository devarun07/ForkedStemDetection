import numpy as np
from collections import defaultdict
from sklearn.neighbors import NearestNeighbors



def find_superpoint_boundaries(points, superpoint_labels, k=12, frac_thresh=0.3):
    """
    Detect boundary regions between superpoints using kNN neighbor voting.

    Args:
        points (np.ndarray): Nx3 array of point coordinates.
        superpoint_labels (np.ndarray): length-N array of superpoint labels.
        k (int): number of neighbors for kNN search.
        frac_thresh (float): threshold fraction of neighbors from another superpoint.

    Returns:
        boundary_mask (np.ndarray): boolean mask of boundary points (length N).
        boundary_pairs (dict): mapping (sp1, sp2) -> list of boundary point indices.
    """
    N = len(points)
    boundary_mask = np.zeros(N, dtype=bool)
    boundary_pairs = defaultdict(list)

    # Build kNN search
    nbrs = NearestNeighbors(n_neighbors=k+1, algorithm='kd_tree').fit(points)
    distances, indices = nbrs.kneighbors(points)

    for i in range(N):
        sp_i = superpoint_labels[i]
        neigh_labels = superpoint_labels[indices[i, 1:]]  # exclude self (first idx)

        # count neighbors from different SPs
        diff_mask = neigh_labels != sp_i
        frac_diff = diff_mask.sum() / k

        if frac_diff >= frac_thresh:
            boundary_mask[i] = True

            # Which SPs are present in neighborhood?
            neighbor_sps = np.unique(neigh_labels[diff_mask])
            for sp_j in neighbor_sps:
                key = tuple(sorted((sp_i, sp_j)))
                boundary_pairs[key].append(i)

    return boundary_mask, boundary_pairs


def extract_boundary_region(points, superpoint_labels, boundary_pairs, pair, k=20):
    """
    Extract a small region around the boundary between sp1 and sp2 using kNN.
    """
    sp1, sp2 = pair
    indices_boundary = boundary_pairs[pair]

    boundary_points = points[indices_boundary]
    nbrs = NearestNeighbors(n_neighbors=k).fit(points)
    _, indices = nbrs.kneighbors(boundary_points)

    region_idx = set()
    for neigh in indices:
        for i in neigh:
            if superpoint_labels[i] in (sp1, sp2):
                region_idx.add(i)

    region_idx = np.array(list(region_idx))
    region_points = points[region_idx]
    return region_points, region_idx


def get_all_boundary_regions(points, superpoint_labels, k_boundary=12, frac_thresh=0.3, k_region=20):
    """
    Identify all boundary regions and extract the local point sets for each boundary pair.

    Args:
        points (ndarray): Nx3 point cloud.
        superpoint_labels (ndarray): length-N labels for superpoints.
        k_boundary (int): k for detecting boundary points.
        frac_thresh (float): threshold for boundary detection.
        k_region (int): k for expanding each boundary region.

    Returns:
        dict: mapping (sp1, sp2) -> (region_points, region_indices)
    """
    boundary_mask, boundary_pairs = find_superpoint_boundaries(
        points, superpoint_labels, k=k_boundary, frac_thresh=frac_thresh
    )

    boundary_regions = {}
    for pair in boundary_pairs.keys():
        region_points, region_idx = extract_boundary_region(
            points, superpoint_labels, boundary_pairs, pair, k=k_region
        )
        boundary_regions[pair] = (region_points, region_idx)

    return boundary_regions