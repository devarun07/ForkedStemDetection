import sys
sys.path.append('/home/arun/PointClouds/GBSeparation/GrowSP-ForMS/preprocess')


import laspy
from test_cutpursuit import *
import sys
import networkx as nx
import open3d as o3d
import numpy as np
import matplotlib.pyplot as plt
import os
from pathlib import Path
import random
random.seed(10)
np.random.seed(10)
import subprocess
from scipy.spatial import KDTree
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import defaultdict


def merge_superpoints(superpoint_graphs, superpoint_node_positions):
    """
    Merge superpoint graphs into a single global graph without adding
    any new inter-superpoint connections.
    """

    global_G = nx.DiGraph()
    global_node_positions = {}
    node_to_sp = {}
    sp_nodes_global = []

    node_offset = 0

    for sp_idx, (G, node_pos) in enumerate(zip(superpoint_graphs, superpoint_node_positions)):
        # Relabel nodes to avoid collisions
        mapping = {n: n + node_offset for n in G.nodes()}
        G_global = nx.relabel_nodes(G, mapping)
        global_G = nx.compose(global_G, G_global)

        # Store node positions & mapping to superpoint
        sp_nodes = []
        for local_n, global_n in mapping.items():
            global_node_positions[global_n] = node_pos[local_n]
            node_to_sp[global_n] = sp_idx
            sp_nodes.append(global_n)
        sp_nodes_global.append(sp_nodes)

        node_offset += len(G)

    return global_G, global_node_positions, node_to_sp, sp_nodes_global



def normalize_unit_sphere(points):
    """
    Normalize a point cloud to fit into a unit sphere centered at origin.

    Parameters:
        points (numpy.ndarray): Nx3 array of XYZ points.

    Returns:
        normalized_points (numpy.ndarray): Nx3 array of normalized points.
        center
        scale
    """
    # Compute the centroid (center)
    center = np.mean(points, axis=0)
    # Translate points to center at origin
    centered_points = points - center
    # Compute the maximum distance from center
    scale = np.max(np.linalg.norm(centered_points, axis=1))
    # Normalize points to fit inside a unit sphere
    normalized_points = centered_points / scale
    return normalized_points, center, scale


def denormalize_unit_sphere(normalized_points, center, scale):
    """
    Transform normalized points back to original coordinate system.
    """
    return normalized_points * scale + center


def save_pointcloud_vcglib(points: np.ndarray, filename: str):
    """
    Save point cloud as VCGLib-compatible PLY:
    - vertices in float
    - includes a dummy face
    - header mimics VCGLib sample
    """
    points = points.astype(np.float32)

    with open(filename, "w") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write("comment VCGLIB generated\n")
        f.write(f"element vertex {len(points)}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("element face 1\n")  # dummy face for VCGLib
        f.write("property list uchar int vertex_indices\n")
        f.write("end_header\n")

        # Write all points
        for p in points:
            f.write(f"{p[0]} {p[1]} {p[2]}\n")

        # Dummy face using first 3 points (if >=3)
        if len(points) >= 3:
            f.write("3 0 1 2\n")
        else:
            f.write("0\n")  # fallback if <3 points

def ply_bytes_to_xyz(fileid):

    with open(f"/home/arun/PointClouds/PointCloudProcessing/build/{fileid}_out_sample.ply", 'rb') as f:
        ply_bytes = f.read()

        """Parse ASCII PLY bytes and return Nx3 NumPy array of XYZ coords."""
        lines = ply_bytes.decode("utf-8").splitlines()
        
        # Find header end
        header_end = lines.index("end_header")
        
        # Get vertex count
        vertex_count = 0
        for line in lines:
            if line.startswith("element vertex"):
                vertex_count = int(line.split()[-1])
                break
        
        # Extract only vertex lines
        vertex_lines = lines[header_end+1 : header_end+1+vertex_count]
        
        # Parse x, y, z (first 3 columns)
        xyz = []
        for l in vertex_lines:
            parts = l.split()
            xyz.append([float(parts[0]), float(parts[1]), float(parts[2])])
        
        return np.array(xyz, dtype=np.float32)
    

def L1_medial_skeletonization(filename):
    container = "L1_medial"
    binary = "/workspace/build/PointCloud"
    #input_file = "/workspace/build/input.ply"
    fileid = str(filename.split("/")[-1].split(".ply")[0])
    input_file = f"/workspace/build/{fileid}.ply"
    output_file = f"/workspace/build/{fileid}_out.ply"

    result = subprocess.run(
    ["docker", "exec", container, binary, input_file, output_file],
    capture_output=True, text=True)

    if result.returncode != 0:
        # print("Error running process:", result.stderr)
        pass
    else:
        #print("Process finished successfully")
        pass
        # print(result.stdout)
        #print(result.stderr)

    if "Failed reading mesh: 1" in result.stdout:
        return None
    # Read the skeleton points
    skeleton = ply_bytes_to_xyz(fileid)
    return skeleton


def support_along_segment(pt1, pt2, points, radius=0.05, segment_frac=0.4, min_support=5):
    """
    Check if the central fraction of a segment (pt1->pt2) has enough supporting points
    within a cylindrical radius.

    Args:
        pt1, pt2 (np.ndarray): endpoints (3,)
        points (np.ndarray): candidate support points (N,3)
        radius (float): cylinder radius (meters)
        segment_frac (float): fraction of the segment to keep (default 0.8 -> central 80%)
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
    
    if seg_len2 < 0.05:
        return True, "undefined" # Dont test if the points are close 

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



def build_skeleton_graph_edge_criteria(skeleton_points, scale=False,
                         max_edge_length=1.2, support_radius=0.2, min_support=1, original_points=None):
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
            w = np.array([1.5, 1.5, 1.0])  # weights for X, Y, Z
            diffs = below_points - pt
            dists = np.sqrt(np.sum(w * diffs**2, axis=1))
        else:
            dists = np.linalg.norm(below_points - pt, axis=1)

        nearest_idx = below_idxs[np.argmin(dists)]
        nearest_dist = dists[np.argmin(dists)]
        pt2 = skeleton_points[nearest_idx]

        # --- edge acceptance criteria ---
        # if nearest_dist < max_edge_length:
        #     # support check: count nearby points around midpoint
        #     midpoint = (pt + pt2) / 2.0
        #     diffs_mid = skeleton_points - midpoint
        #     support_dists = np.linalg.norm(diffs_mid, axis=1)
        #     support_count = np.sum(support_dists < support_radius)

        #     if support_count >= min_support:
        #         G.add_edge(orig_idx, nearest_idx, weight=nearest_dist)

        ok, count = support_along_segment(pt, pt2, original_points, 
                                          radius=support_radius, 
                                          segment_frac=0.6,
                                           min_support=min_support)
        if ok and nearest_dist < max_edge_length:
            G.add_edge(orig_idx, nearest_idx, weight=nearest_dist)

        # if nearest_dist < max_edge_length:
        #     G.add_edge(orig_idx, nearest_idx, weight=nearest_dist)

    return G, node_positions



def build_skeleton_graph(skeleton_points):
    """
    Build a directed skeleton graph connecting points downward along Z-axis.

    Args:
        skeleton_points (np.ndarray): Nx3 skeleton points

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

        # Find nearest point below
        distances = np.linalg.norm(below_points - pt, axis=1)
        nearest_idx = below_idxs[np.argmin(distances)]

        # Add edge from current point to nearest lower point
        # Add a condition to check distance:
        if distances[np.argmin(distances)] < 0.3:
            G.add_edge(orig_idx, nearest_idx)

    return G, node_positions

def visualize_voxel_boxes(region_points, voxel_boxes, voxel_centroids):
    # Convert points to Open3D format

    def voxel_wireframe_to_lines(corners, color=(0,0,0)):
        """
        Turns 8 cube corners into Open3D LineSet (wireframe cube).
        """
        # 12 edges of a cube (pairs of vertex indices)
        edges = [
            [0,1], [0,2], [0,4],
            [1,3], [1,5],
            [2,3], [2,6],
            [3,7],
            [4,5], [4,6],
            [5,7],
            [6,7]
        ]
        
        line_set = o3d.geometry.LineSet()
        line_set.points = o3d.utility.Vector3dVector(corners)
        line_set.lines = o3d.utility.Vector2iVector(edges)
        line_set.colors = o3d.utility.Vector3dVector([color for _ in edges])
        return line_set


    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(region_points)
    pcd.paint_uniform_color([0.6, 0.6, 0.6])  # gray points

    # Create voxel wireframes
    voxel_size = 0.5
    wireframes = []
    for centroid in voxel_centroids:
        corners = create_voxel_wireframe_3d(centroid, voxel_size)
        wireframe = voxel_wireframe_to_lines(corners, color=(0,0,0))  # black
        wireframes.append(wireframe)

    # Visualize
    o3d.visualization.draw_geometries([pcd, *wireframes])

def visualize_points_ppt(original_points, superpoint_labels=None):
    vis_objects = []

    if superpoint_labels is None:
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(original_points)
        pcd.paint_uniform_color([0.7, 0.7, 0.7])
        vis_objects.append(pcd)

    # Original points
    if superpoint_labels is not None:
            # change color of each point
            labels = np.asarray(superpoint_labels)
            unique_labels = np.unique(labels)
            cmap = plt.get_cmap("tab20", len(unique_labels))
            colors = np.zeros((labels.shape[0], 3))

            label_to_color = {label: cmap(i)[:3] for i, label in enumerate(unique_labels)}
            for i, label in enumerate(labels):
                colors[i] = label_to_color[label]

            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(original_points)
            pcd.colors = o3d.utility.Vector3dVector(colors)
            vis_objects.append(pcd)

    o3d.visualization.draw_geometries(vis_objects)


def draw_superpoint_skeleton():
    pass


def show_voxels(points=None, voxel_dict=None, voxel_size=1.0, superpoint_labels=None,
                          real_fork_nodes=[], twig_nodes=set()):
    vis_objects = []

    def voxel_wireframe_to_lines(corners, color=(1,0,0)):
        edges = [
            [0,1], [0,2], [0,4],
            [1,3], [1,5],
            [2,3], [2,6],
            [3,7],
            [4,5], [4,6],
            [5,7],
            [6,7]
        ]
        line_set = o3d.geometry.LineSet()
        line_set.points = o3d.utility.Vector3dVector(corners)
        line_set.lines = o3d.utility.Vector2iVector(edges)
        line_set.colors = o3d.utility.Vector3dVector([color for _ in edges])
        return line_set

    # 0. Original point cloud (no projection — use full 3D)
    if superpoint_labels is not None:
            # change color of each point
            labels = np.asarray(superpoint_labels)
            unique_labels = np.unique(labels)
            cmap = plt.get_cmap("tab20", len(unique_labels))
            colors = np.zeros((labels.shape[0], 3))

            label_to_color = {label: cmap(i)[:3] for i, label in enumerate(unique_labels)}
            for i, label in enumerate(labels):
                colors[i] = label_to_color[label]

            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(points)
            pcd.colors = o3d.utility.Vector3dVector(colors)
            vis_objects.append(pcd)

    # 1. Voxel wireframes + centroids
    if points is not None and voxel_dict is not None:
        voxel_origin = np.min(points, axis=0)
        for voxel_idx, voxel_points in voxel_dict.items():
            voxel_center = np.array(voxel_idx) * voxel_size + voxel_origin + voxel_size / 2

            # Add voxel wireframe
            corners = create_voxel_wireframe_3d(voxel_center, voxel_size)
            wire = voxel_wireframe_to_lines(corners, color=(0,0,0))
            vis_objects.append(wire)

            # Compute centroid of voxel points
            centroid = np.mean(voxel_points, axis=0)

            # Create red sphere at centroid
            sphere = o3d.geometry.TriangleMesh.create_sphere(radius=voxel_size*0.1)
            sphere.paint_uniform_color([1, 0, 0])  # red
            sphere.translate(centroid)
            vis_objects.append(sphere)

    # 4. Visualize
    o3d.visualization.draw_geometries(vis_objects)


def visualize_skeleton_only(node_positions, G, original_points=None, superpoint_labels=None, new_edges=None):
    vis_objects = []

    # pcd = o3d.geometry.PointCloud()
    # pcd.points = o3d.utility.Vector3dVector(original_points)
    # pcd.paint_uniform_color([0.7, 0.7, 0.7])
    # vis_objects.append(pcd)
            
    # Skeleton nodes
    for idx, pt in node_positions.items():
        sphere = o3d.geometry.TriangleMesh.create_sphere(radius=0.04)
        sphere.translate(pt)
        sphere.paint_uniform_color([1, 0, 0])  # red nodes
        vis_objects.append(sphere)

    # Skeleton edges
    lines = []
    line_points = []
    colors = []
    counter = 0
    for edge in G.edges():
        if new_edges and edge not in new_edges:
            u, v = edge
            line_points.extend([node_positions[u], node_positions[v]])
            lines.append([counter, counter + 1])
            colors.append([0, 0, 1])  # blue edges
            counter += 2

        else:
            u, v = edge
            line_points.extend([node_positions[u], node_positions[v]])
            lines.append([counter, counter + 1])
            colors.append([0, 1, 0])  # green edges
            counter += 2


    if lines:
        line_set = o3d.geometry.LineSet(
            points=o3d.utility.Vector3dVector(line_points),
            lines=o3d.utility.Vector2iVector(lines)
        )
        line_set.colors = o3d.utility.Vector3dVector(colors)
        vis_objects.append(line_set)

    o3d.visualization.draw_geometries(vis_objects)


def visualize_skeleton_ppt(node_positions, G, height_range=(159, 162), arrow_size=0.07, sphere_radius=0.02, line_width=3.0):
    vis_objects = []

    # Filter nodes by height range
    filtered_nodes = {idx: pt for idx, pt in node_positions.items() if height_range[0] <= pt[2] <= height_range[1]}

    # Skeleton nodes (smaller spheres)
    for idx, pt in filtered_nodes.items():
        sphere = o3d.geometry.TriangleMesh.create_sphere(radius=sphere_radius)
        sphere.translate(pt)
        sphere.paint_uniform_color([1, 0, 0])  # red nodes
        vis_objects.append(sphere)

    # Skeleton edges with directional arrows
    for u, v in G.edges():
        if u not in filtered_nodes or v not in filtered_nodes:
            continue  # skip edges outside the height range

        start = np.array(node_positions[u])
        end = np.array(node_positions[v])
        direction = end - start
        length = np.linalg.norm(direction)
        if length == 0:
            continue

        # Thicker line using cylinders
        cylinder = o3d.geometry.TriangleMesh.create_cylinder(radius=line_width * 0.005, height=length)
        cylinder.paint_uniform_color([0, 0, 1])  # blue line
        # Align cylinder along edge
        z_axis = np.array([0, 0, 1])
        v = np.cross(z_axis, direction / length)
        s = np.linalg.norm(v)
        if s != 0:
            c = np.dot(z_axis, direction / length)
            vx = np.array([[0, -v[2], v[1]],
                           [v[2], 0, -v[0]],
                           [-v[1], v[0], 0]])
            R = np.eye(3) + vx + vx @ vx * ((1 - c) / (s**2))
            cylinder.rotate(R, center=(0, 0, 0))
        cylinder.translate(start)
        vis_objects.append(cylinder)

        # Arrow (cone) at end
        mesh_arrow = o3d.geometry.TriangleMesh.create_cone(radius=arrow_size * 0.3, height=arrow_size)
        mesh_arrow.paint_uniform_color([0, 1, 0])  # green arrow

        # Align arrow along edge
        arrow_dir = direction / length
        v = np.cross(z_axis, arrow_dir)
        s = np.linalg.norm(v)
        if s != 0:
            c = np.dot(z_axis, arrow_dir)
            vx = np.array([[0, -v[2], v[1]],
                           [v[2], 0, -v[0]],
                           [-v[1], v[0], 0]])
            R = np.eye(3) + vx + vx @ vx * ((1 - c) / (s**2))
            mesh_arrow.rotate(R, center=(0, 0, 0))

        mesh_arrow.translate(end - arrow_size * arrow_dir)  # place arrow at end
        vis_objects.append(mesh_arrow)

    o3d.visualization.draw_geometries(vis_objects)


def visualize_skeleton_with_points(node_positions, G, original_points=None, superpoint_labels=None, new_edges=None):
    """
    Visualize skeleton graph and optionally original points in Open3D.
    """
    vis_objects = []

    # Original points
    if superpoint_labels is not None:
            # change color of each point
            labels = np.asarray(superpoint_labels)
            unique_labels = np.unique(labels)
            cmap = plt.get_cmap("tab20", len(unique_labels))
            colors = np.zeros((labels.shape[0], 3))

            label_to_color = {label: cmap(i)[:3] for i, label in enumerate(unique_labels)}
            for i, label in enumerate(labels):
                colors[i] = label_to_color[label]

            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(original_points)
            pcd.colors = o3d.utility.Vector3dVector(colors)
            vis_objects.append(pcd)
            
    else:
        if original_points is not None:
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(original_points)
            pcd.paint_uniform_color([0.7, 0.7, 0.7])
            vis_objects.append(pcd)

    # Skeleton nodes
    for idx, pt in node_positions.items():
        sphere = o3d.geometry.TriangleMesh.create_sphere(radius=0.02)
        sphere.translate(pt)
        sphere.paint_uniform_color([1, 0, 0])  # red nodes
        vis_objects.append(sphere)

    # Skeleton edges
    lines = []
    line_points = []
    colors = []
    counter = 0
    for edge in G.edges():
        if new_edges and edge not in new_edges:
            u, v = edge
            line_points.extend([node_positions[u], node_positions[v]])
            lines.append([counter, counter + 1])
            colors.append([0, 0, 1])  # blue edges
            counter += 2

        else:
            u, v = edge
            line_points.extend([node_positions[u], node_positions[v]])
            lines.append([counter, counter + 1])
            colors.append([0, 1, 0])  # green edges
            counter += 2


    if lines:
        line_set = o3d.geometry.LineSet(
            points=o3d.utility.Vector3dVector(line_points),
            lines=o3d.utility.Vector2iVector(lines)
        )
        line_set.colors = o3d.utility.Vector3dVector(colors)
        vis_objects.append(line_set)

    o3d.visualization.draw_geometries(vis_objects)


def connect_superpoints(global_G, global_node_positions, sp_nodes_global):
    """
    Connect superpoints into a single directed skeleton graph.
    Uses the same 'nearest below in Z' logic across different superpoints.
    
    Args:
        global_G (nx.DiGraph): merged graph of all superpoints (disconnected).
        global_node_positions (dict): {node_id: (x,y,z)} for all nodes.
        sp_nodes_global (list of list): list of node lists per superpoint.

    Returns:
        nx.DiGraph: connected global skeleton graph.
    """
    # Work on a copy
    G_connected = global_G.copy()
    
    # Flatten nodes
    all_nodes = list(global_node_positions.keys())
    all_points = np.array([global_node_positions[n] for n in all_nodes])

    # Sort by Z descending
    idx_sorted = np.argsort(-all_points[:, 2])
    nodes_sorted = np.array(all_nodes)[idx_sorted]
    points_sorted = all_points[idx_sorted]

    for i, node in enumerate(nodes_sorted):
        pt = points_sorted[i]

        # Candidate nodes below this point
        below_mask = all_points[:, 2] < pt[2]
        if not np.any(below_mask):
            continue

        below_nodes = np.array(all_nodes)[below_mask]
        below_points = all_points[below_mask]

        # Skip if already connected inside its own superpoint
        if any(G_connected.successors(node)):
            continue

        # Find nearest point below
        distances = np.linalg.norm(below_points - pt, axis=1)
        nearest_idx = np.argmin(distances)
        nearest_node = below_nodes[nearest_idx]

        # Add edge (cross-superpoint if needed)
        if not G_connected.has_edge(node, nearest_node):
            G_connected.add_edge(node, nearest_node)

    return G_connected


import numpy as np

def cubic_hermite_curve(P0, P1, T0, T1, n_points=20):
    """
    Generate cubic Hermite curve between two points with tangents.

    Args:
        P0 (np.ndarray): Start point (3,)
        P1 (np.ndarray): End point (3,)
        T0 (np.ndarray): Tangent at P0 (3,)
        T1 (np.ndarray): Tangent at P1 (3,)
        n_points (int): Number of sampled points along the curve

    Returns:
        np.ndarray: (n_points, 3) sampled Hermite curve
    """
    t = np.linspace(0, 1, n_points)
    t2 = t**2
    t3 = t**3

    h00 = 2*t3 - 3*t2 + 1
    h10 = t3 - 2*t2 + t
    h01 = -2*t3 + 3*t2
    h11 = t3 - t2

    curve = (h00[:, None] * P0 +
             h10[:, None] * T0 +
             h01[:, None] * P1 +
             h11[:, None] * T1)
    return curve


def process_superpoint(sp, pc, min_points_per_superpoint=30, superpoint_labels=None):
    point_mask = superpoint_labels == sp
    points_sp = pc.xyz[point_mask]

    if len(points_sp) < min_points_per_superpoint:
        return None, None

    normalized_points, center, scale = normalize_unit_sphere(points_sp)
    filename = f"/home/arun/PointClouds/PointCloudProcessing/build/sp_{sp}.ply"
    save_pointcloud_vcglib(normalized_points, filename)

    skeleton = L1_medial_skeletonization(filename)
    if skeleton is None:
        return None, None

    skeleton = denormalize_unit_sphere(skeleton, center, scale)
    G_sp, node_positions_sp = build_skeleton_graph(skeleton)

    return G_sp, node_positions_sp


def get_skeleton_thread(sp, pc, superpoint_labels, min_points_per_superpoint=30):
    point_mask = superpoint_labels == sp
    points_sp = pc.xyz[point_mask]

    if len(points_sp) < min_points_per_superpoint:
        return None, None

    normalized_points, center, scale = normalize_unit_sphere(points_sp)
    filename = f"/home/arun/PointClouds/PointCloudProcessing/build/sp_{sp}.ply"
    save_pointcloud_vcglib(normalized_points, filename)

    skeleton = L1_medial_skeletonization(filename)
    if skeleton is None:
        return None, None

    skeleton = denormalize_unit_sphere(skeleton, center, scale)

    return skeleton, sp


def process_boundary_region(pair, region_points, min_points=30):
    """
    Skeletonize a boundary region between two superpoints.
    """
    if len(region_points) < min_points:
        return None, None, pair

    normalized_points, center, scale = normalize_unit_sphere(region_points)
    filename = f"/home/arun/PointClouds/PointCloudProcessing/build/boundary_{pair[0]}_{pair[1]}.ply"
    save_pointcloud_vcglib(normalized_points, filename)

    skeleton = L1_medial_skeletonization(filename)
    if skeleton is None:
        return None, None, pair

    skeleton = denormalize_unit_sphere(skeleton, center, scale)
    G, node_positions = build_skeleton_graph(skeleton)

    return G, node_positions, pair


def uniform_voxelization_3d_with_original_indices(points, voxel_size, min_points_per_voxel=4):
    """
    3D version of voxelization.

    Args:
        points (np.ndarray): shape (N, 3) — x, y, z.
        voxel_size (float): size of the voxel cube.
        min_points_per_voxel (int): minimum number of points to keep the voxel.

    Returns:
        voxel_centroids: ndarray of centroids for valid voxels.
        voxel_boxes: list of corner coordinates of each valid voxel.
        voxel_dict: dict of voxel_idx -> list of point indices (not raw points!)
    """
    voxel_dict_all = defaultdict(list)
    voxel_boxes = []
    voxel_centroids = []
    voxel_dict = {}

    # Origin = minimum corner of the bounding box
    voxel_origin = np.min(points, axis=0)

    # fill voxel_dict_all with point indices instead of coordinates
    for i, pt in enumerate(points):
        voxel_idx = tuple(np.floor((pt - voxel_origin) / voxel_size).astype(int))
        voxel_dict_all[voxel_idx].append(i)

    # keep only voxels that pass min_points_per_voxel
    for voxel_idx, pt_indices in voxel_dict_all.items():
        if len(pt_indices) >= min_points_per_voxel:
            pts_np = points[pt_indices]
            centroid = pts_np.mean(axis=0)
            voxel_centroids.append(centroid)

            voxel_center = np.array(voxel_idx) * voxel_size + voxel_origin + voxel_size / 2
            wireframe = create_voxel_wireframe_3d(voxel_center, voxel_size)
            voxel_boxes.append(wireframe)

            voxel_dict[voxel_idx] = pt_indices  # store indices

    return np.array(voxel_centroids), voxel_boxes, voxel_dict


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

def find_real_fork_nodes(graph, node_positions, n_child_nodes_needed_for_fork=2, min_path_length_threshold=4):
    real_forks = []

    for node in graph.nodes:
        # Junctions: nodes with in-degree >= 2
        if graph.in_degree(node) >= 2:
            child_paths = []

            for child in graph.predecessors(node):
                total_length = 0
                visited = set()
                stack = [(child, 0.0)]

                while stack:
                    current, cum_length = stack.pop()
                    if current in visited:
                        continue
                    visited.add(current)

                    # Add distance
                    parent_pos = node_positions[current]
                    if current != child:
                        prev_pos = node_positions[prev]
                        cum_length += np.linalg.norm(parent_pos - prev_pos)

                    # Update length
                    total_length = max(total_length, cum_length)

                    # Traverse deeper
                    for succ in graph.predecessors(current):
                        stack.append((succ, cum_length))
                    prev = current

                if total_length >= min_path_length_threshold:
                    child_paths.append(total_length)

            if len(child_paths) >= n_child_nodes_needed_for_fork:
                real_forks.append(node)

    return real_forks


def find_real_fork_nodes_with_paths_included(graph, node_positions, n_child_nodes_needed_for_fork=2, min_path_length_threshold=4):
    real_forks = []
    fork_paths = {}  # store paths for each fork node

    for node in graph.nodes:
        # Junctions: nodes with in-degree >= 2
        if graph.in_degree(node) >= 2:
            child_paths = []

            for child in graph.predecessors(node):
                total_length = 0
                visited = set()
                stack = [(child, 0.0, [node, child])]  # store path sequence

                while stack:
                    current, cum_length, path = stack.pop()
                    if current in visited:
                        continue
                    visited.add(current)

                    # Add distance
                    parent_pos = node_positions[current]
                    if len(path) > 2:  # not first step
                        prev_pos = node_positions[path[-2]]
                        cum_length += np.linalg.norm(parent_pos - prev_pos)

                    # Update total length
                    total_length = max(total_length, cum_length)

                    # Traverse deeper
                    for succ in graph.predecessors(current):
                        stack.append((succ, cum_length, path + [succ]))

                if total_length >= min_path_length_threshold:
                    child_paths.append({"length": total_length, "path": path})

            if len(child_paths) >= n_child_nodes_needed_for_fork:
                real_forks.append(node)
                fork_paths[node] = child_paths  # save lengths + paths

    return real_forks, fork_paths


def find_real_fork_nodes_with_longest_two_paths_old(graph, node_positions, n_child_nodes_needed_for_fork=2, min_path_length_threshold=4):
    real_forks = []
    fork_paths = {}  # store paths for each fork node

    for node in graph.nodes:
        # Junctions: nodes with in-degree >= 2
        if graph.in_degree(node) >= 2:
            child_paths = []

            for child in graph.predecessors(node):
                total_length = 0
                visited = set()
                stack = [(child, 0.0, [node, child])]  # store path sequence

                while stack:
                    current, cum_length, path = stack.pop()
                    if current in visited:
                        continue
                    visited.add(current)

                    # Add distance
                    parent_pos = node_positions[current]
                    if len(path) > 2:
                        prev_pos = node_positions[path[-2]]
                        cum_length += np.linalg.norm(parent_pos - prev_pos)

                    # Update total length
                    total_length = max(total_length, cum_length)

                    # Traverse deeper
                    for succ in graph.predecessors(current):
                        stack.append((succ, cum_length, path + [succ]))

                # Only keep paths longer than threshold
                if total_length >= min_path_length_threshold:
                    child_paths.append({"length": total_length, "path": path})

            # If enough child paths, keep fork
            if len(child_paths) >= n_child_nodes_needed_for_fork:
                # Sort by length descending and take top 2
                child_paths_sorted = sorted(child_paths, key=lambda x: x["length"], reverse=True)
                fork_paths[node] = child_paths_sorted[:2]

                real_forks.append(node)

    return real_forks, fork_paths


def find_real_fork_nodes_with_longest_two_paths(graph, node_positions, n_child_nodes_needed_for_fork=2, min_path_length_threshold=4):
    import numpy as np
    real_forks = []
    fork_paths = {}

    for node in graph.nodes:
        # Junctions: nodes with multiple incoming branches
        if graph.in_degree(node) >= 2:
            child_paths = []

            for parent in graph.predecessors(node):  # assuming edges go upward
                longest_length = 0.0
                longest_path = [node, parent]

                stack = [(parent, 0.0, [node, parent])]
                visited = set()

                while stack:
                    current, cum_length, path = stack.pop()
                    if current in visited:
                        continue
                    visited.add(current)

                    # Explore upstream
                    for prev in graph.predecessors(current):
                        seg_length = np.linalg.norm(
                            node_positions[current] - node_positions[prev]
                        )
                        new_length = cum_length + seg_length
                        new_path = path + [prev]

                        if new_length > longest_length:
                            longest_length = new_length
                            longest_path = new_path

                        stack.append((prev, new_length, new_path))

                if longest_length >= min_path_length_threshold:
                    child_paths.append({"length": longest_length, "path": longest_path})

            if len(child_paths) >= n_child_nodes_needed_for_fork:
                child_paths_sorted = sorted(child_paths, key=lambda x: x["length"], reverse=True)
                fork_paths[node] = child_paths_sorted[:2]
                real_forks.append(node)

    return real_forks, fork_paths


def visualize_fork_segments_with_points(node_positions, fork_paths, original_points,
                                        point_size=2.0, line_width=5.0):
    """
    Loop over fork nodes and visualize each fork's child paths + original point cloud.
    Keeps node IDs consistent with node_positions (no re-sorting).
    """
    # Build mapping directly from node_positions
    node_list = list(node_positions.keys())
    points = np.array([node_positions[node] for node in node_list])
    node_to_idx = {node: i for i, node in enumerate(node_list)}

    # Original point cloud (gray, shown every time)
    base_pcd = o3d.geometry.PointCloud()
    base_pcd.points = o3d.utility.Vector3dVector(original_points)
    base_pcd.paint_uniform_color([0.6, 0.6, 0.6])  # light gray

    colormap = cm.get_cmap("tab20")

    for fork, paths in fork_paths.items():
        all_lines = []
        all_colors = []

        for seg_idx, seg in enumerate(paths):
            path = seg["path"]
            color = colormap(seg_idx % 20)[:3]  # pick distinct color
            for i in range(len(path) - 1):
                if path[i] in node_to_idx and path[i+1] in node_to_idx:
                    all_lines.append([node_to_idx[path[i]], node_to_idx[path[i+1]]])
                    all_colors.append(color)

        line_set = o3d.geometry.LineSet(
            points=o3d.utility.Vector3dVector(points),
            lines=o3d.utility.Vector2iVector(all_lines)
        )
        line_set.colors = o3d.utility.Vector3dVector(all_colors)

        # Create visualizer per fork
        vis = o3d.visualization.Visualizer()
        vis.create_window(window_name=f"Fork at node {fork}")
        vis.add_geometry(base_pcd)
        vis.add_geometry(line_set)

        opt = vis.get_render_option()
        opt.point_size = point_size
        opt.line_width = line_width
        opt.background_color = np.array([1, 1, 1])  # white background

        vis.run()
        vis.destroy_window()


def extract_fork_segments(graph, node_positions, fork_nodes):
    segments = []

    for fork in fork_nodes:
        # Find all child paths
        for child in graph.predecessors(fork):
            path = [fork]
            current = child
            while True:
                path.append(current)
                preds = list(graph.predecessors(current))
                if not preds:
                    break
                current = preds[0]
            segments.append(path[::-1])  # fork -> leaf
    return segments

import matplotlib.cm as cm

def visualize_colored_segments_with_points(node_positions, segments, original_points,
                                           point_size=1.0, line_width=15):
    # Prepare skeleton points
    sorted_nodes = sorted(node_positions.keys())
    points = np.array([node_positions[node] for node in sorted_nodes])
    node_to_idx = {node: i for i, node in enumerate(sorted_nodes)}

    all_lines = []
    all_colors = []

    # Generate distinct colors
    colormap = cm.get_cmap("tab20", len(segments))

    for seg_idx, seg in enumerate(segments):
        color = colormap(seg_idx)[:3]  # RGB
        for i in range(len(seg) - 1):
            all_lines.append([node_to_idx[seg[i]], node_to_idx[seg[i + 1]]])
            all_colors.append(color)

    # Skeleton as colored LineSet
    line_set = o3d.geometry.LineSet(
        points=o3d.utility.Vector3dVector(points),
        lines=o3d.utility.Vector2iVector(all_lines)
    )
    line_set.colors = o3d.utility.Vector3dVector(all_colors)

    # Original point cloud (in gray)
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(original_points)
    pcd.paint_uniform_color([0.6, 0.6, 0.6])  # light gray

    # Use Visualizer for better control
    vis = o3d.visualization.Visualizer()
    vis.create_window()
    vis.add_geometry(pcd)
    vis.add_geometry(line_set)

    opt = vis.get_render_option()
    opt.point_size = point_size    # smaller points
    opt.line_width = line_width    # thicker lines
    opt.background_color = np.array([1, 1, 1])  # white background (optional)

    vis.run()
    vis.destroy_window()


from regionGrowingSuperpoints import merge_small_superpoints_region_grow
from identifyNearbySuperpoints import get_all_boundary_regions


def determine_boundary_points_superpoint(pair, superpoint_labels, voxel_dict):
    """
    Decide which superpoint (sp1 or sp2) each voxel centroid belongs to 
    based on majority voting of points inside the voxel.
    
    Args:
        pair: tuple (sp1, sp2)
        region_points: np.ndarray (subset of points in the boundary region) [unused here]
        tree_points: np.ndarray of all tree points (N,3) [unused here]
        superpoint_labels: np.ndarray of shape (N,), superpoint IDs for each tree point
        voxel_dict: dict {voxel_idx: list of point indices into tree_points}
    
    Returns:
        voxel_superpoint_labels: (M,1) array of assigned superpoint IDs for each voxel
    """
    sp1, sp2 = pair
    voxel_superpoint_labels = []

    for voxel_idx, pt_indices in voxel_dict.items():
        voxel_labels = superpoint_labels[pt_indices]

        count_sp1 = np.sum(voxel_labels == sp1)
        count_sp2 = np.sum(voxel_labels == sp2)

        if count_sp1 >= count_sp2:
            voxel_superpoint_labels.append(sp1)
        else:
            voxel_superpoint_labels.append(sp2)

    voxel_superpoint_labels = np.array(voxel_superpoint_labels).reshape(-1, 1)
    return voxel_superpoint_labels

def visualize_problematic_paths_o3d(G, node_positions, paths, percentile=99):
    """
    Visualize shortest paths for problematic nodes in Open3D.
    Shows one path at a time in a loop.

    Args:
        G (nx.DiGraph): skeleton graph
        node_positions (dict): node -> np.array([x,y,z])
        paths (dict): node -> shortest path to base
        percentile (float): percentile threshold for problematic edges
    """
    # --- 1. find high-weight edges ---
    weights = [d["weight"] for _, _, d in G.edges(data=True)]
    if not weights:
        print("No edges in graph.")
        return
    
    threshold = np.percentile(weights, percentile)
    problematic_edges = [(u, v) for u, v, d in G.edges(data=True) if d["weight"] >= threshold]
    problematic_nodes = set([u for u, _ in problematic_edges] + [v for _, v in problematic_edges])

    # --- 2. find base node (lowest Z) ---
    base_node = min(node_positions, key=lambda n: node_positions[n][2])

    # --- 3. plot all skeleton points (light gray) ---
    all_pts = np.array(list(node_positions.values()))
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(all_pts)
    pcd.paint_uniform_color([0.7, 0.7, 0.7])

    # --- 4. loop over problematic nodes ---
    for node in problematic_nodes:
        if node not in paths or paths[node] is None:
            continue
        path = paths[node]
        path_pts = np.array([node_positions[n] for n in path])

        geometries = [pcd]

        # path as black line
        lines = [[i, i+1] for i in range(len(path_pts)-1)]
        line_set = o3d.geometry.LineSet()
        line_set.points = o3d.utility.Vector3dVector(path_pts)
        line_set.lines = o3d.utility.Vector2iVector(lines)
        line_set.colors = o3d.utility.Vector3dVector([[0, 0, 0]] * len(lines))
        geometries.append(line_set)

        # path nodes as black spheres
        for pt in path_pts:
            sphere = o3d.geometry.TriangleMesh.create_sphere(radius=0.05)
            sphere.translate(pt)
            sphere.paint_uniform_color([0, 0, 0])
            geometries.append(sphere)

        # ego node = green
        ego_pt = node_positions[node]
        sphere_ego = o3d.geometry.TriangleMesh.create_sphere(radius=0.07)
        sphere_ego.translate(ego_pt)
        sphere_ego.paint_uniform_color([0, 1, 0])
        geometries.append(sphere_ego)

        # base node = purple
        base_pt = node_positions[base_node]
        sphere_base = o3d.geometry.TriangleMesh.create_sphere(radius=0.1)
        sphere_base.translate(base_pt)
        sphere_base.paint_uniform_color([0.6, 0, 0.6])
        geometries.append(sphere_base)

        # show per node
        print(f"Showing path for problematic node {node}")
        o3d.visualization.draw_geometries(geometries)
        

def weightededgetrailfunction(points, visualization=False, default_config=None):
    pc = PointCloud(points)

    superpoint_labels = create_cutpursuit_superpoints(
    pc=pc,
    rgb=None,
    feature_names=["verticality", "linearity"],
    n_neighbors=10,
    search_radius=0.35,
    min_points=5,
    cp_lambda=0.08,
    w_rgb=8.0,
    w_geof=10.0,
    return_n_sp=False,
    apply_merging=True,
    )

    # print(f"Total superpoints: {len(set(superpoint_labels))}")
    
    superpoint_labels = merge_small_superpoints_region_grow(pc.xyz, superpoint_labels)
    # print(f"After region growing superpoints: {len(set(superpoint_labels))}")


    min_points_per_superpoint = 30

    # Run in parallel
    skeleton_list = []
    super_point_list = []

    with ThreadPoolExecutor(max_workers=8) as executor:  # adjust workers
        futures = {executor.submit(get_skeleton_thread, sp, pc, superpoint_labels, min_points_per_superpoint): sp for sp in set(superpoint_labels)}
        
        for future in as_completed(futures):
            result = future.result()
            if result[0] is not None:
                skeleton_list.append(result[0])
                skeleton_sp = np.full((len(result[0]), 1), result[1], dtype='int')
                super_point_list.append(skeleton_sp)

    # Concatenate once at the end
    if skeleton_list:
        skeleton_points = np.vstack(skeleton_list)
        skeleton_superpoint_labels = np.vstack(super_point_list)
    else:
        skeleton_points = np.empty((0, 3))

    # Run the boundary region extraction between the superpoints
    boundary_regions = get_all_boundary_regions(points, superpoint_labels, k_boundary=12, frac_thresh=0.3, k_region=20)

    for pair, (region_points, _) in boundary_regions.items():
        voxel_centroids, voxel_boxes, voxel_dict = uniform_voxelization_3d_with_original_indices(region_points, voxel_size=0.5, min_points_per_voxel=2)
        skeleton_points = np.concatenate([skeleton_points, voxel_centroids], axis=0)

        # TODO add a code to check if the points around voxel centroid is more sp1 or sp2 (pair variable)
        boundary_superpoint_labels = determine_boundary_points_superpoint(pair, superpoint_labels, voxel_dict)
        skeleton_superpoint_labels = np.concatenate([skeleton_superpoint_labels, boundary_superpoint_labels], axis=0)

    #G, node_positions = build_skeleton_graph(skeleton_points)

    # Test the shortest path to root logic
    print(points.shape)
    print(skeleton_points.shape)
    from shortestPathEndtoEndfromSkeleton import find_path_end_to_end
    find_path_end_to_end(points)
    return

    # Edge handling
    from graphWeightedEdgeOptimizedPath import build_skeleton_graph_edge_criteria, visualize_skeleton_with_weights, get_paths_to_lowest, prune_to_shortest_paths, prune_cycles_by_weight_directed
    G, node_positions = build_skeleton_graph_edge_criteria(skeleton_points, skeleton_superpoint_labels, scale=True)

    if visualization:
        visualize_skeleton_with_weights(node_positions, G, original_points=points, 
                                        superpoint_labels=superpoint_labels, percentile=90)

    # Pruning by short path to root
    lowest, paths, lengths = get_paths_to_lowest(G, node_positions)
    #G_shortest = prune_to_shortest_paths(G, paths) # only edges removed 
    G_pruned = prune_cycles_by_weight_directed(G, node_positions)

    #visualize_problematic_paths_o3d(G, node_positions, paths, percentile=99)

    if visualization:
        visualize_skeleton_with_weights(node_positions, G_pruned, original_points=points, 
                                        superpoint_labels=superpoint_labels, percentile=90)
        
     # Find forks
    real_forks = find_real_fork_nodes(G, node_positions)
    return real_forks


def gravityGraphLineFittingAPIforPPT(points, visualization=False, default_config=None):
    pc = PointCloud(points)

    superpoint_labels = create_cutpursuit_superpoints(
    pc=pc,
    rgb=None,
    feature_names=["verticality", "linearity"],
    n_neighbors=10,
    search_radius=0.35,
    min_points=5,
    cp_lambda=0.08,
    w_rgb=8.0,
    w_geof=10.0,
    return_n_sp=False,
    apply_merging=True,
    )

    # print(f"Total superpoints: {len(set(superpoint_labels))}")

    # Display the pointcloud stem before any processing
    #visualize_points_ppt(original_points=points, superpoint_labels=None)

    # Display the initial superpoint labels (before  region growing stratergy)
    #visualize_points_ppt(original_points=points, superpoint_labels=superpoint_labels)
    
    superpoint_labels = merge_small_superpoints_region_grow(pc.xyz, superpoint_labels)
    # print(f"After region growing superpoints: {len(set(superpoint_labels))}")

    # Show uniform voxelization of the point cloud
    voxel_centroids, voxel_boxes, voxel_dict = uniform_voxelization_3d(points, voxel_size=0.5, min_points_per_voxel=2)
    #show_voxels(points=points, voxel_dict=voxel_dict, voxel_size=0.5, superpoint_labels=superpoint_labels)

    
    min_points_per_superpoint = 30

    # Run in parallel
    skeleton_list = []

    with ThreadPoolExecutor(max_workers=8) as executor:  # adjust workers
        futures = {executor.submit(get_skeleton_thread, sp, pc, superpoint_labels, min_points_per_superpoint): sp for sp in set(superpoint_labels)}
        
        for future in as_completed(futures):
            result = future.result()
            if result[0] is not None:
                skeleton_list.append(result[0])

                # Draw the superpoint skeleton
                draw_superpoint_skeleton()

    # Concatenate once at the end
    if skeleton_list:
        skeleton_points = np.vstack(skeleton_list)
    else:
        skeleton_points = np.empty((0, 3))


    # Draw the biggest superpoint skeleton




    # Run the boundary region extraction between the superpoints
    boundary_regions = get_all_boundary_regions(points, superpoint_labels, k_boundary=12, frac_thresh=0.3, k_region=20)

    for pair, (region_points, _) in boundary_regions.items():
        voxel_centroids, voxel_boxes, voxel_dict = uniform_voxelization_3d(region_points, voxel_size=0.5, min_points_per_voxel=2)

        skeleton_points = np.concatenate([skeleton_points, voxel_centroids], axis=0)


    #G, node_positions = build_skeleton_graph(skeleton_points)

    # Edge handling
    G, node_positions = build_skeleton_graph_edge_criteria(skeleton_points, scale=True, original_points=points)

    # if visualization:
    #     visualize_skeleton_with_points(node_positions, G, original_points=points, 
    #                                     superpoint_labels=superpoint_labels, new_edges=None)
        
    # Visualize the skeleton only
    #visualize_skeleton_only(node_positions, G, original_points=points)
    visualize_skeleton_ppt(node_positions, G, height_range=(6, 9))
    exit()
        
     # Find forks
    fork_nodes, fork_paths = find_real_fork_nodes_with_longest_two_paths(G, node_positions)
    from open3dtest import visualize_forks
    #visualize_fork_segments_with_points(node_positions, fork_paths, points)
    visualize_forks(points, node_positions, fork_paths)
    return fork_nodes



def gravityGraphLineFittingAPI(points, visualization=False, default_config=None):
    pc = PointCloud(points)

    superpoint_labels = create_cutpursuit_superpoints(
    pc=pc,
    rgb=None,
    feature_names=["verticality", "linearity"],
    n_neighbors=10,
    search_radius=0.35,
    min_points=5,
    cp_lambda=0.08,
    w_rgb=8.0,
    w_geof=10.0,
    return_n_sp=False,
    apply_merging=True,
    )

    # print(f"Total superpoints: {len(set(superpoint_labels))}")
    
    superpoint_labels = merge_small_superpoints_region_grow(pc.xyz, superpoint_labels)
    # print(f"After region growing superpoints: {len(set(superpoint_labels))}")


    min_points_per_superpoint = 30

    # Run in parallel
    skeleton_list = []

    with ThreadPoolExecutor(max_workers=8) as executor:  # adjust workers
        futures = {executor.submit(get_skeleton_thread, sp, pc, superpoint_labels, min_points_per_superpoint): sp for sp in set(superpoint_labels)}
        
        for future in as_completed(futures):
            result = future.result()
            if result[0] is not None:
                skeleton_list.append(result[0])

    # Concatenate once at the end
    if skeleton_list:
        skeleton_points = np.vstack(skeleton_list)
    else:
        skeleton_points = np.empty((0, 3))

    # Run the boundary region extraction between the superpoints
    boundary_regions = get_all_boundary_regions(points, superpoint_labels, k_boundary=12, frac_thresh=0.3, k_region=20)

    for pair, (region_points, _) in boundary_regions.items():
        voxel_centroids, voxel_boxes, voxel_dict = uniform_voxelization_3d(region_points, voxel_size=0.5, min_points_per_voxel=2)
        skeleton_points = np.concatenate([skeleton_points, voxel_centroids], axis=0)

    #G, node_positions = build_skeleton_graph(skeleton_points)

    # Edge handling
    G, node_positions = build_skeleton_graph_edge_criteria(skeleton_points, scale=True, original_points=points)

    if visualization: # TODO: undo change below
        # visualize_skeleton_with_points(node_positions, G, original_points=points, 
        #                                 superpoint_labels=superpoint_labels, new_edges=None)
        visualize_skeleton_with_points(node_positions, G, original_points=points, 
                                        superpoint_labels=None, new_edges=None)
        
     # Find forks
    real_forks = find_real_fork_nodes(G, node_positions)
    
    
    #from open3dtest import visualize_forks
    real_forks, fork_paths = find_real_fork_nodes_with_longest_two_paths(G, node_positions)
    #visualize_forks(points, node_positions, fork_paths)
    
    
    return real_forks


def gravityGraphReturnGraph(points, visualization=False, default_config=None):
    pc = PointCloud(points)

    superpoint_labels = create_cutpursuit_superpoints(
    pc=pc,
    rgb=None,
    feature_names=["verticality", "linearity"],
    n_neighbors=10,
    search_radius=0.35,
    min_points=5,
    cp_lambda=0.08,
    w_rgb=8.0,
    w_geof=10.0,
    return_n_sp=False,
    apply_merging=True,
    )

    # print(f"Total superpoints: {len(set(superpoint_labels))}")
    
    superpoint_labels = merge_small_superpoints_region_grow(pc.xyz, superpoint_labels)
    # print(f"After region growing superpoints: {len(set(superpoint_labels))}")


    min_points_per_superpoint = 30

    # Run in parallel
    skeleton_list = []

    with ThreadPoolExecutor(max_workers=8) as executor:  # adjust workers
        futures = {executor.submit(get_skeleton_thread, sp, pc, superpoint_labels, min_points_per_superpoint): sp for sp in set(superpoint_labels)}
        
        for future in as_completed(futures):
            result = future.result()
            if result[0] is not None:
                skeleton_list.append(result[0])

    # Concatenate once at the end
    if skeleton_list:
        skeleton_points = np.vstack(skeleton_list)
    else:
        skeleton_points = np.empty((0, 3))

    # Run the boundary region extraction between the superpoints
    boundary_regions = get_all_boundary_regions(points, superpoint_labels, k_boundary=12, frac_thresh=0.3, k_region=20)

    for pair, (region_points, _) in boundary_regions.items():
        voxel_centroids, voxel_boxes, voxel_dict = uniform_voxelization_3d(region_points, voxel_size=0.5, min_points_per_voxel=2)
        skeleton_points = np.concatenate([skeleton_points, voxel_centroids], axis=0)

    #G, node_positions = build_skeleton_graph(skeleton_points)

    # Edge handling
    G, node_positions = build_skeleton_graph_edge_criteria(skeleton_points, scale=True, original_points=points)

    if visualization: # TODO: undo change below
        # visualize_skeleton_with_points(node_positions, G, original_points=points, 
        #                                 superpoint_labels=superpoint_labels, new_edges=None)
        visualize_skeleton_with_points(node_positions, G, original_points=points, 
                                        superpoint_labels=None, new_edges=None)
        
     # Find forks
    real_forks = find_real_fork_nodes(G, node_positions)
    
    
    #from open3dtest import visualize_forks
    real_forks, fork_paths = find_real_fork_nodes_with_longest_two_paths(G, node_positions)
    #visualize_forks(points, node_positions, fork_paths)
    
    
    return G, node_positions, real_forks, fork_paths


def visualize_twigs(points, superpoint_skeletons, superpoint_labels, twig_results, sphere_radius=0.02):
    """
    Visualize original point cloud + all skeletons + twigs in different color.

    Args:
        points (np.ndarray): (N,3) original point cloud
        superpoint_skeletons (list): [(points_sp, G_sp, node_positions_sp), ...]
        superpoint_labels (np.ndarray): (N, 3) superpoint label for each point
        twig_results (list of dict): list of boolean values whether superpoint is a twig or not
        sphere_radius (float): radius for node spheres
    """
    vis_objs = []

    # --- Add raw point cloud in grey ---
    # pc_o3d = o3d.geometry.PointCloud()
    # pc_o3d.points = o3d.utility.Vector3dVector(points)
    # pc_o3d.paint_uniform_color([0.7, 0.7, 0.7])
    # vis_objs.append(pc_o3d)

    if superpoint_labels is not None:
        # change color of each point
        labels = np.asarray(superpoint_labels)
        unique_labels = np.unique(labels)
        cmap = plt.get_cmap("tab20", len(unique_labels))
        colors = np.zeros((labels.shape[0], 3))

        print(twig_results)
        label_to_color = {label: cmap(i)[:3] for i, label in enumerate(unique_labels)}
        for i, label in enumerate(labels):
            if label in twig_results.keys() and twig_results[label]:
                colors[i] = label_to_color[label]
            else:
                colors[i] = [0.7, 0.7, 0.7]

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        pcd.colors = o3d.utility.Vector3dVector(colors)
        vis_objs.append(pcd)


    # --- Loop over superpoint skeletons ---
    # for sp_idx, (sk_pts, G_sp, node_pos) in enumerate(superpoint_skeletons):
    #     res = twig_results[sp_idx]
    #     twig_edges = res["twig_edges"]
    #     twig_nodes = res["twig_nodes"]

    #     # --- Nodes: spheres (red if twig, grey otherwise) ---
    #     for nid, xyz in node_pos.items():
    #         s = o3d.geometry.TriangleMesh.create_sphere(radius=sphere_radius)
    #         s.translate(xyz)
    #         if nid in twig_nodes:
    #             s.paint_uniform_color([1.0, 0.0, 0.0])  # red twig node
    #         else:
    #             s.paint_uniform_color([0.6, 0.6, 0.6])  # grey
    #         vis_objs.append(s)

    #     # --- Edges: LineSet ---
    #     if len(G_sp.edges()) > 0:
    #         lines = []
    #         pts = []
    #         colors = []
    #         counter = 0
    #         for (u, v) in G_sp.edges():
    #             pu, pv = node_pos[u], node_pos[v]
    #             pts.extend([pu, pv])
    #             lines.append([counter, counter + 1])
    #             if (u, v) in twig_edges or (v, u) in twig_edges:
    #                 colors.append([1, 0, 0])  # red twig edge
    #             else:
    #                 colors.append([0, 0, 1])  # blue normal edge
    #             counter += 2

    #         ls = o3d.geometry.LineSet(
    #             points=o3d.utility.Vector3dVector(pts),
    #             lines=o3d.utility.Vector2iVector(lines)
    #         )
    #         ls.colors = o3d.utility.Vector3dVector(colors)
    #         vis_objs.append(ls)

    o3d.visualization.draw_geometries(vis_objs)




if __name__ == "__main__":

    folders = Path("/home/arun/PointClouds/forkDetection/Dataset/forked_stemclassified_results")
    sample_folders = random.sample(list(folders.iterdir()), 5)

    for idx, folder in enumerate(sample_folders):

        file = os.path.join(folder, 'plot_1003_cylinder_0.las')


        # Temp code
        file = "/home/arun/PointClouds/GBSeparation/testDataFolder/false/grid_file_16_1_tree_151.las"

        las = laspy.read(file)
        print(file)
        mask = las.pred == 1
        points = np.asarray([las.x[mask], las.y[mask], las.z[mask]]).T
        points -= points.min(axis=0)
        pc = PointCloud(points)

        superpoint_labels = create_cutpursuit_superpoints(
        pc=pc,
        rgb=None,
        feature_names=["verticality", "linearity"],
        n_neighbors=10,
        search_radius=0.35,
        min_points=5,
        cp_lambda=0.08,
        w_rgb=8.0,
        w_geof=10.0,
        return_n_sp=False,
        apply_merging=True,
        )

        print(f"Total superpoints: {len(set(superpoint_labels))}")

        from regionGrowingSuperpoints import merge_small_superpoints_region_grow
        superpoint_labels = merge_small_superpoints_region_grow(pc.xyz, superpoint_labels)
        print(f"After region growing superpoints: {len(set(superpoint_labels))}")


        min_points_per_superpoint = 30
        all_voxel_centers = []

        # Run in parallel
        superpoint_graphs = []
        superpoint_node_positions = []
        skeleton_list = []
        superpoint_skeletons = []

        with ThreadPoolExecutor(max_workers=15) as executor:  # adjust workers
            futures = {executor.submit(get_skeleton_thread, sp, pc, superpoint_labels, min_points_per_superpoint): sp for sp in set(superpoint_labels)}
            
            for future in as_completed(futures):
                result = future.result()
                if result[0] is not None:
                    skeleton_list.append(result)
                    # For twig detection
                    G_sp, node_positions_sp = build_skeleton_graph(result[0])
                    superpoint_skeletons.append((
                        result[0],
                        G_sp,
                        node_positions_sp,
                        result[1]
                    ))

        # from identifyTwigBranches import detect_twigs_contextual
        # twig_results = detect_twigs_contextual(superpoint_skeletons,
        #                           k_neighbors=5,
        #                           anisotropic_weights=(2.5,2.5,0.4),
        #                           angle_threshold_deg=55.0,
        #                           max_twig_length=0.5)
       
        # from identifyTwigOwn import detect_twigs_all_skeletons
        # twig_results = detect_twigs_all_skeletons(points, superpoint_skeletons)

        from identifyTwigchatgpt import detect_twigs_all_skeletons
        twig_results = detect_twigs_all_skeletons(points, superpoint_skeletons)

        # Visualize twig branches
        visualize_twigs(points, superpoint_skeletons, superpoint_labels,  twig_results)



        break

        
        # from copy import deepcopy
        # skeleton_list_copy = deepcopy(skeleton_list)

        # Concatenate once at the end
        if skeleton_list:
            skeleton_points = np.vstack(skeleton_list)
        else:
            skeleton_points = np.empty((0, 3))

        # Run the boundary region extraction between the superpoints
        from identifyNearbySuperpoints import get_all_boundary_regions
        boundary_regions = get_all_boundary_regions(points, superpoint_labels, k_boundary=12, frac_thresh=0.3, k_region=20)

        for pair, (region_points, _) in boundary_regions.items():
            voxel_centroids, voxel_boxes, voxel_dict = uniform_voxelization_3d(region_points, voxel_size=0.5, min_points_per_voxel=2)
            skeleton_points = np.concatenate([skeleton_points, voxel_centroids], axis=0)

        G, node_positions = build_skeleton_graph(skeleton_points)

        visualize_skeleton_with_points(node_positions, G, original_points=points, 
                                       superpoint_labels=superpoint_labels, new_edges=None)



        # break
