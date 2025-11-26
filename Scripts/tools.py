import numpy as np
from collections import defaultdict, Counter
from scipy.spatial import cKDTree
from Scripts.L1_medial_helper import *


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
