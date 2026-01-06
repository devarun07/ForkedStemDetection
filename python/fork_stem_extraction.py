import sys
import os
import laspy
from tools import *
from helper import *
from concurrent.futures import ThreadPoolExecutor, as_completed
import yaml
from pathlib import Path
from idenfity_nearby_superpoints import get_all_boundary_regions
from skeleton_graph import build_skeleton_graph, SkeletonGraph


sys.path.append(os.path.abspath('../Paper/Ext/GrowSP-ForMS/preprocess'))
from test_cutpursuit import *


def load_config(path="../params.yaml"):
    base_dir = Path(__file__).resolve().parent  # directory containing this .py file
    config_path = (base_dir / path).resolve()

    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config


# Load the configurations
config = load_config()


def testAPI(points, visualization=False, default_config=None):
    """
    Detects if a tree stem is forked or not, and returns forking status
    Args:
        points (nd.array): Stem points of the tree (N, 3)

    Returns:
        real_forks (list): List containing all the forking nodes
    """

    pc = PointCloud(points)
    
    # Explanation of paramters still a question !!! Their effect on results is a question still
    cp = config["cutpursuit"]
    superpoint_labels = create_cutpursuit_superpoints(
                                                pc=pc,
                                                rgb=None,
                                                feature_names=cp["feature_names"],
                                                n_neighbors=cp["n_neighbors"],
                                                search_radius=cp["search_radius"],
                                                min_points=cp["min_points"],
                                                cp_lambda=cp["cp_lambda"],
                                                w_rgb=cp["w_rgb"],
                                                w_geof=cp["w_geof"],
                                                return_n_sp=cp["return_n_sp"],
                                                apply_merging=cp["apply_merging"],
                                            )
    
    print(f"total superpoints: {len(set(superpoint_labels))}")

    ms = config["merge_superpoints"]
    new_superpoint_labels = merge_small_superpoints_regions(pc.xyz, superpoint_labels.copy(), min_size=ms["min_size"], k_neighbors=ms["k_neighbors"])
    print(f"After region growing superpoints: {len(set(new_superpoint_labels))}")
    # visualize_superpoints_side_by_side(points, points + np.array([6,0,0]), superpoint_labels, new_superpoint_labels)


    l1 = config["L1_medial"]
    # Run in parallel
    skeleton_list = []

    with ThreadPoolExecutor(max_workers=8) as executor:  # adjust workers
        futures = {executor.submit(get_skeleton_thread, sp, pc, new_superpoint_labels, l1["min_points_per_superpoint"]): sp for sp in set(new_superpoint_labels)}
        for future in as_completed(futures):
            result = future.result()
            if result[0] is not None:
                skeleton_list.append(result[0])

    # Concatenate once at the end
    skeleton_points = np.vstack(skeleton_list) if skeleton_list else np.empty((0, 3))

    # Region Adjacency  (TODO : try alternative chatgpt suggested)
    rag = config["region_adjacency_graph"]
    boundary_regions = get_all_boundary_regions(points, superpoint_labels, k_boundary=rag["k_boundary"], frac_thresh=rag["frac_thresh"], 
                                                k_region=rag["k_region"])
    
    # Unfiform voxelization
    uni_voxel = config["uniform_voxelization"]
    for pair, (region_points, _) in boundary_regions.items():
        voxel_centroids, voxel_boxes, voxel_dict = uniform_voxelization_3d(region_points, voxel_size=uni_voxel["voxel_size"], 
                                                                           min_points_per_voxel=uni_voxel["min_points_per_voxel"])
        skeleton_points = np.concatenate([skeleton_points, voxel_centroids], axis=0)

    # Build the stem skeleton graph
    skel_graph_cg = config["skeleton_graph"]
    G, node_positions = build_skeleton_graph(skeleton_points, scale=skel_graph_cg["scale"],
                         max_edge_length=skel_graph_cg["max_edge_length"], support_radius=skel_graph_cg["support_radius"],
                           segment_frac=skel_graph_cg["segment_frac"], min_support=skel_graph_cg["min_support"], 
                           original_points=points)
    

    # Create an object of Skeleton Graph (to unify approaches like TreeQSM, AdTree etc.)
    skeleton_graph = SkeletonGraph(G, node_positions)
    forks, fork_paths = skeleton_graph.find_real_fork_nodes_with_longest_two_paths(n_child_nodes_needed_for_fork=skel_graph_cg["n_child_nodes_needed_for_fork"],
                                   min_path_length_threshold=skel_graph_cg["min_path_length_threshold"])
    return


if __name__ == "__main__":

    file = "/home/arun/PointClouds/GBSeparation/testDataFolder/false/grid_file_16_1_tree_151.las"
    las = laspy.read(file)

    points = np.vstack([las.x, las.y, las.z]).T
    stem_mask = las.pred == 1
    points = points[stem_mask]
    points -= np.mean(points, axis=0)
    testAPI(points)