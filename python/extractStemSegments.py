import numpy as np
import laspy
from sklearn.cluster import DBSCAN
import networkx as nx


def crop_segment_points(trunk_paths, node_positions, original_points, radius=0.1):
    """
    Crop points near each trunk polyline path.

    For each trunk path (a list of node IDs), treat consecutive node pairs as line segments.
    A point is kept if its shortest distance to ANY segment in the path is < radius.

    Notes:
      - Uses a boolean mask per path, so points are NOT duplicated even if they fall near multiple segments.
      - This is still O(num_segments * num_points), but avoids repeated vstack and duplicate points.

    Args:
        trunk_paths (list[list[int]]): list of paths, each path is a sequence of node IDs
        node_positions (dict[int, array-like]): {node_id: (x, y, z)}
        original_points (np.ndarray): (N,3) point cloud
        radius (float): distance threshold (meters) around the path

    Returns:
        list[np.ndarray]: list of (Mi,3) arrays; one cropped point set per trunk path
    """
    import numpy as np

    trunk_pointclouds = []
    original_points = np.asarray(original_points, dtype=float)

    for path in trunk_paths:
        # Convert node IDs -> coordinates for this path (K,3)
        path_coords = np.array([node_positions[n] for n in path], dtype=float)

        # Accumulate membership for this entire path (prevents duplicate points)
        path_mask = np.zeros(len(original_points), dtype=bool)

        # Iterate over consecutive node pairs (segments)
        for j in range(len(path_coords) - 1):
            p1, p2 = path_coords[j], path_coords[j + 1]

            # Segment direction/length
            seg_vec = p2 - p1
            seg_len = np.linalg.norm(seg_vec)
            if seg_len < 1e-6:
                continue  # skip degenerate segments

            seg_dir = seg_vec / seg_len  # unit direction

            # Project every point onto the segment:
            # t = (p - p1) dot seg_dir gives distance along the segment axis (in meters)
            diff = original_points - p1
            t = diff @ seg_dir

            # Clamp projection to the finite segment endpoints [0, seg_len]
            t = np.clip(t, 0.0, seg_len)

            # Closest point on the segment for each point: p1 + t * seg_dir
            proj = p1 + t[:, None] * seg_dir

            # Distance from each point to its closest point on the segment
            dist = np.linalg.norm(original_points - proj, axis=1)

            # Keep points within radius of this segment (union across segments) , union here to combine from all the loops
            path_mask |= (dist < radius)

        # Collect cropped points for this path
        if np.any(path_mask):
            trunk_pointclouds.append(original_points[path_mask])

    return trunk_pointclouds



def find_trunk_paths(G, node_positions, top_representatives, base_node, fork_nodes):
    """
    Compute correct trunk segments for both single and forked trees.
    Returns a list of trunk paths (each as list of nodes).
    
    There is a possibility of bug as the code is connecting based on only z-coordinates, chances of interbranch connections possible
    """

    trunk_paths = []

    # If there are no forks → just connect tops directly to base
    if not fork_nodes:
        for top in top_representatives:
            try:
                path = nx.shortest_path(G, source=top, target=base_node, weight='weight')
                trunk_paths.append(path)
            except nx.NetworkXNoPath:
                continue
        return trunk_paths

    # --- Handle forked trees ---
    fork_nodes_sorted = sorted(fork_nodes, key=lambda n: node_positions[n][2], reverse=True)

    # Step 1: Connect each top to its closest (highest) fork
    for top in top_representatives:
        # Find fork below this top (closest in z, but lower)
        top_z = node_positions[top][2]
        below_forks = [f for f in fork_nodes_sorted if node_positions[f][2] < top_z]
        if below_forks:
            nearest_fork = below_forks[0]  # highest fork below this top
        else:
            nearest_fork = base_node  # fallback if no fork

        try:
            path = nx.shortest_path(G, source=top, target=nearest_fork, weight='weight')
            trunk_paths.append(path)
        except nx.NetworkXNoPath:
            continue

    # Step 2: Connect forks downward (fork→fork→base)
    for i, fork in enumerate(fork_nodes_sorted):
        lower_forks = [f for f in fork_nodes_sorted if node_positions[f][2] < node_positions[fork][2]]
        if lower_forks:
            next_fork = lower_forks[0]
        else:
            next_fork = base_node
        try:
            path = nx.shortest_path(G, source=fork, target=next_fork, weight='weight')
            trunk_paths.append(path)
        except nx.NetworkXNoPath:
            continue

    return trunk_paths



def find_top_nodes(node_positions, z_percentile=0.9, eps=0.2, min_samples=3):
    """
    Find representative "top" skeleton nodes (potential trunk tops).

    Logic:
      1) Take only nodes in the top Z-percentile (e.g., 0.9 => top 10% by height).
      2) Cluster those top nodes in XY using DBSCAN (ignores Z to separate nearby tops).
      3) For each cluster, return the node with the highest Z.

    Args:
        node_positions (dict[int, array-like]): {node_id: (x, y, z)}
        z_percentile (float): quantile for selecting top region (0..1)
        eps (float): DBSCAN radius in XY units
        min_samples (int): DBSCAN minimum cluster size

    Returns:
        list[int]: node IDs (one per detected top cluster)
    """

    nodes = np.array(list(node_positions.keys()))
    coords = np.asarray(list(node_positions.values()), dtype=float)  # (N,3)

    # Select only the "top" region by height
    z_vals = coords[:, 2]
    z_thresh = np.quantile(z_vals, z_percentile)

    top_mask = z_vals >= z_thresh
    top_nodes = nodes[top_mask]
    top_coords = coords[top_mask]

    # Cluster tops in XY to separate multiple trunks
    xy = top_coords[:, :2]
    labels = DBSCAN(eps=eps, min_samples=min_samples).fit(xy).labels_

    # For each non-noise cluster, take the node with the highest Z
    top_representatives = []
    for label in set(labels):
        if label == -1:
            continue  # ignore noise points
        idx = np.where(labels == label)[0]
        top_idx = idx[np.argmax(top_coords[idx, 2])]
        top_representatives.append(int(top_nodes[top_idx]))

    return top_representatives


def extract_trunk(skeleton_graph, real_forks, original_points, z_percentile, eps, min_samples, radius):
    """
    Pipeline to extract trunks and the corressponding points from the skeleton graph
    """

    G, node_positions = skeleton_graph.G, skeleton_graph.node_positions

    # --- 1. Identify the base node (lowest z) ---
    z_values = {n: pos[2] for n, pos in node_positions.items()}
    base_node = min(z_values, key=z_values.get)
    
    # --- 2. Identify potential top nodes (local maxima in z) ---
    top_representatives = find_top_nodes(node_positions, z_percentile=z_percentile, eps=eps, min_samples=min_samples)
    
    # --- 3. Find shortest paths from each top node to the base ---
    trunk_paths = find_trunk_paths(G, node_positions, top_representatives, base_node, real_forks)

    # --- 4. Crop the points around the trunk paths ---
    trunk_pointclouds = crop_segment_points(trunk_paths, node_positions, original_points=original_points, radius=radius)

    return trunk_pointclouds