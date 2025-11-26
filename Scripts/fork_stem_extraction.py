import sys
import os
import laspy
from tools import *
from helper import *
from concurrent.futures import ThreadPoolExecutor, as_completed
import yaml

sys.path.append(os.path.abspath('../Paper/Ext/GrowSP-ForMS/preprocess'))
from test_cutpursuit import *


def load_config(path="../params.yaml"):
    with open(path, "r") as f:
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
    # visualize_superpoints(points, points + np.array([6,0,0]), superpoint_labels, new_superpoint_labels)


    l1 = config["L1_medial"]
    # Run in parallel
    skeleton_list = []

    with ThreadPoolExecutor(max_workers=8) as executor:  # adjust workers
        futures = {executor.submit(get_skeleton_thread, sp, pc, superpoint_labels, l1["min_points_per_superpoint"]): sp for sp in set(superpoint_labels)}
        for future in as_completed(futures):
            result = future.result()
            if result[0] is not None:
                skeleton_list.append(result[0])

    # Concatenate once at the end
    skeleton_points = np.vstack(skeleton_list) if skeleton_points else np.empty((0, 3))

    return


if __name__ == "__main__":

    file = "/home/arun/PointClouds/GBSeparation/testDataFolder/false/grid_file_16_1_tree_151.las"
    las = laspy.read(file)

    points = np.vstack([las.x, las.y, las.z]).T
    stem_mask = las.pred == 1
    points = points[stem_mask]
    points -= np.mean(points, axis=0)
    testAPI(points)