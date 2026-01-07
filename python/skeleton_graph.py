import numpy as np
import networkx as nx


class SkeletonGraph:
    def __init__(self, G, node_positions):
        self.G = G
        self.node_positions = node_positions
        

    def find_fork_nodes(self, n_child_nodes_needed_for_fork, min_path_length_threshold):

        graph = self.G
        node_positions = self.node_positions
        real_forks = []

        for node in graph.nodes:
            if graph.in_degree(node) >= 2:  # your fork criterion
                child_paths = []

                for child in graph.predecessors(node):
                    # start with distance from fork node to this incoming branch node
                    start_len = np.linalg.norm(node_positions[node] - node_positions[child])

                    total_length = 0.0
                    visited = set()
                    stack = [(child, start_len, node)]  # (current, cum_length, prev)

                    while stack:
                        current, cum_length, prev = stack.pop()
                        if current in visited:
                            continue
                        visited.add(current)

                        total_length = max(total_length, cum_length)

                        # go “deeper” along same direction you used before
                        for succ in graph.predecessors(current):
                            edge_len = np.linalg.norm(node_positions[current] - node_positions[succ])
                            stack.append((succ, cum_length + edge_len, current))

                    if total_length >= min_path_length_threshold:
                        child_paths.append(total_length)

                if len(child_paths) >= n_child_nodes_needed_for_fork:
                    real_forks.append(node)

        return real_forks
    
    def find_real_fork_nodes_with_longest_two_paths(self,
                                                n_child_nodes_needed_for_fork=2,
                                                min_path_length_threshold=4
                                            ):
        """
        - fork candidate: in_degree(node) >= 2
        - for each predecessor ("branch"), walk further via predecessors()
        - compute max reachable length for that branch
        - keep node if >= n_child_nodes_needed_for_fork branches exceed threshold
        - additionally: store the two longest branch paths per fork node

        Returns:
            real_forks (list[int])
            fork_paths (dict[int, list[dict]]): node -> top2 [{"length": float, "path": [node_ids...]}]
        """

        graph = self.G
        node_positions = self.node_positions

        real_forks = []
        fork_paths = {}

        for node in graph.nodes:
            if graph.in_degree(node) >= 2:
                child_paths = []

                for child in graph.predecessors(node):
                    # include the fork->child edge length, consistent with the "fixed" find_fork_nodes
                    start_len = float(np.linalg.norm(node_positions[node] - node_positions[child]))

                    total_length = 0.0
                    longest_path = [node, child]

                    visited = set()
                    stack = [(child, start_len, [node, child])]  # (current, cum_length, path)

                    while stack:
                        current, cum_length, path = stack.pop()
                        if current in visited:
                            continue
                        visited.add(current)

                        # update max length/path (mirrors: total_length = max(total_length, cum_length))
                        if cum_length > total_length:
                            total_length = cum_length
                            longest_path = path

                        # traverse deeper (same direction as before)
                        for succ in graph.predecessors(current):
                            edge_len = float(np.linalg.norm(node_positions[current] - node_positions[succ]))
                            stack.append((succ, cum_length + edge_len, path + [succ]))

                    if total_length >= min_path_length_threshold:
                        child_paths.append({"length": total_length, "path": longest_path})

                if len(child_paths) >= n_child_nodes_needed_for_fork:
                    child_paths_sorted = sorted(child_paths, key=lambda x: x["length"], reverse=True)
                    fork_paths[node] = child_paths_sorted[:2]
                    real_forks.append(node)

        return real_forks, fork_paths


def support_along_segment(pt1, pt2, points, radius=0.05, segment_frac=0.4, min_support=5):
    """
    Check if the central fraction of a segment (pt1->pt2) has enough supporting points
    within a cylindrical radius.

    Args:
        pt1, pt2 (np.ndarray): endpoints (3,)
        points (np.ndarray): candidate support points (N,3)
        radius (float): cylinder radius (meters)
        segment_frac (float): fraction of the segment to keep (e.g., 0.8 -> central 80%)
        min_support (int): minimum number of support points required

    Returns:
        bool: True if the segment has enough support
        int: number of supporting points
    """
    pt1 = np.asarray(pt1)
    pt2 = np.asarray(pt2)


    seg_vec = pt2 - pt1
    seg_len2 = np.dot(seg_vec, seg_vec)
    if seg_len2 == 0.0:
        return False, 0  # degenerate segment
    
    if seg_len2 < (0.05 ** 2): # seg_len2 is squared distance
        return True, 0 # Dont test if the points are close 

    # projection scalar t for each point onto infinite line
    ap = points - pt1  # (N,3)
    t = (ap @ seg_vec) / seg_len2
    t_clamped = np.clip(t, 0.0, 1.0)

    # restrict to central portion
    margin = (1.0 - segment_frac) / 2.0
    central_mask = (t_clamped >= margin) & (t_clamped <= 1.0 - margin)

    if not np.any(central_mask):
        return False, 0

    # projection points onto the segment
    projections = pt1 + t_clamped[:, None] * seg_vec

    # distances to segment
    dists_to_seg = np.linalg.norm(points - projections, axis=1)

    # supporting points: inside radius & central part
    support_mask = (dists_to_seg < radius) & central_mask
    support_count = int(np.sum(support_mask))

    return support_count >= min_support, support_count



def build_skeleton_graph(skeleton_points, scale=False,
                         max_edge_length=1.2, support_radius=0.2, segment_frac=0.6, min_support=1, original_points=None):
    """
    Build a directed skeleton graph connecting points downward along Z-axis.

    Args:
        skeleton_points (np.ndarray): Nx3 skeleton points
        scale (bool): if True, apply weighted Euclidean distance (penalize XY more than Z)
        max_edge_length (float): maximum allowed edge length
        support_radius (float): radius around edge midpoint to check for support points
        min_support (int): minimum number of supporting points required to keep an edge

    Returns:
        G (nx.DiGraph), node_positions (dict)
    """
    G = nx.DiGraph()
    node_positions = {i: pt for i, pt in enumerate(skeleton_points)}
    G.add_nodes_from(node_positions.keys())

    # Sort nodes by Z descending (top to bottom)
    idx_sorted = np.argsort(-skeleton_points[:, 2])
    points_sorted = skeleton_points[idx_sorted]

    for i_sorted, orig_idx in enumerate(idx_sorted):
        pt = points_sorted[i_sorted]

        # Candidate points below this point
        below_mask = skeleton_points[:, 2] < pt[2]
        if not np.any(below_mask):
            continue

        below_points = skeleton_points[below_mask]
        below_idxs = np.arange(len(skeleton_points))[below_mask]

        # Compute distances
        if scale:
            s = np.array([1.5, 1.5, 1.0], dtype=float)  # linear scale factors
            diffs = below_points - pt
            dists = np.linalg.norm(diffs * s, axis=1)
        else:
            dists = np.linalg.norm(below_points - pt, axis=1)

        nearest_idx = below_idxs[np.argmin(dists)]
        nearest_dist = dists[np.argmin(dists)]
        pt2 = skeleton_points[nearest_idx]

        ok, count = support_along_segment(pt, pt2, original_points, 
                                          radius=support_radius, 
                                          segment_frac=segment_frac,
                                           min_support=min_support)
        
        if ok and nearest_dist < max_edge_length:
            G.add_edge(orig_idx, nearest_idx, weight=nearest_dist)

    return G, node_positions



if __name__ == "__main__":


    class GraphTraversalTest:
        """
        Minimal graph:

                   0
                 /   \ 
                1     2
               /       \
              3         4
                       / \
                      6   5
                     /
                    7
                   /
                  8
        """

        def __init__(self):
            self.G = nx.DiGraph()
            self.G.add_edge(1, 0)
            self.G.add_edge(2, 0)
            self.G.add_edge(3, 1)
            self.G.add_edge(4, 2)
            self.G.add_edge(5, 4)
            self.G.add_edge(6, 4)
            self.G.add_edge(7, 6)
            self.G.add_edge(8, 7)


            # simple coordinates so each edge length is exactly 1
            self.node_positions = {
                0: np.array([0.0, 0.0, 0.0]),
                1: np.array([1.0, 0.0, 0.0]),
                2: np.array([1.0, 0.0, 0.0]),
                3: np.array([2.0, 0.0, 0.0]),
                4: np.array([2.0, 0.0, 0.0]),
                5: np.array([3.0, 0.0, 0.0]),
                6: np.array([3.0, 0.0, 0.0]),
                7: np.array([4.0, 0.0, 0.0]),
                8: np.array([5.0, 0.0, 0.0]),
            }


        def run(self):
            skel_graph = SkeletonGraph(self.G, self.node_positions)
            print("in-degrees:", {n: self.G.in_degree(n) for n in self.G.nodes})

            # print("threshold=1 -> :",
            #     skel_graph.find_fork_nodes(n_child_nodes_needed_for_fork=2,
            #                            min_path_length_threshold=1))

            # print("threshold=2 -> :",
            #     skel_graph.find_fork_nodes(n_child_nodes_needed_for_fork=2,
            #                            min_path_length_threshold=2))

            # print("threshold=3 -> :",
            #     skel_graph.find_fork_nodes(n_child_nodes_needed_for_fork=2,
            #                            min_path_length_threshold=3))
            
            print("threshold=1 -> :",
                skel_graph.find_real_fork_nodes_with_longest_two_paths(n_child_nodes_needed_for_fork=2,
                                       min_path_length_threshold=1))

            print("threshold=2 -> :",
                skel_graph.find_real_fork_nodes_with_longest_two_paths(n_child_nodes_needed_for_fork=2,
                                       min_path_length_threshold=2))

            print("threshold=3 -> :",
                skel_graph.find_real_fork_nodes_with_longest_two_paths(n_child_nodes_needed_for_fork=2,
                                       min_path_length_threshold=3))
            

    
    # Test case 
    GraphTraversalTest().run()