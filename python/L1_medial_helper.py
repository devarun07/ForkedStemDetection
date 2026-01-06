import numpy as np
import subprocess

"""
The L1-Medial method currently uses Docker to run. In future, it needs to be integrated into the main pipeline
"""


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
            f.write("3 0 1 2\n")  # normal dummy triangle
        else:
            f.write("3 0 0 0\n")  # degenerate dummy triangle for tiny point sets


def ply_bytes_to_xyz(fileid):
    """
    Function to parse the ASCII PLY files and read the skeleton points
    """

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


def denormalize_unit_sphere(normalized_points, center, scale):
    """
    Transform normalized points back to original coordinate system.
    """
    return normalized_points * scale + center # normalized = (points - center) / scale


def L1_medial_skeletonization(filename):
    """
    Function to invoke L1-medial skeleton extraction using Docker in local machine.
    """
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
        pass
    else:
        pass
        # print(result.stdout)
        # print(result.stderr)

    if "Failed reading mesh: 1" in result.stdout:
        return None
    # Read the skeleton points
    skeleton = ply_bytes_to_xyz(fileid)
    return skeleton


def get_skeleton_thread(sp, pc, superpoint_labels, min_points_per_superpoint=30):
    """
    Function to extract L1-medial skeleton of the superpoint. Saves the points into .ply file and invokes the 
    script in docker container.
    """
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



if __name__ == "__main__":
    pass