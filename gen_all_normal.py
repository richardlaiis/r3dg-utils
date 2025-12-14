import os
import argparse
import numpy as np
import torch
import tifffile as tiff
import kornia.geometry.depth as depth_ops


# ============================================================
# PFM writer
# ============================================================

def save_pfm(path, image):
    """
    Save HxWx3 float32 image to PFM.
    """
    if image.dtype != np.float32:
        image = image.astype(np.float32)

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("PFM image must be HxWx3")

    with open(path, "wb") as f:
        f.write(b"PF\n")
        f.write(f"{image.shape[1]} {image.shape[0]}\n".encode())
        f.write(b"-1.0\n")  # little-endian

        # PFM stores bottom-to-top
        image = np.flipud(image)
        image.tofile(f)


# ============================================================
# COLMAP cameras.txt parser
# ============================================================

def load_cameras(cameras_txt):
    """
    Returns:
        cameras[camera_id] = 3x3 torch intrinsics matrix
    """
    cameras = {}

    with open(cameras_txt, "r") as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue

            elems = line.split()
            camera_id = int(elems[0])
            model = elems[1]

            if model != "SIMPLE_RADIAL":
                raise ValueError(f"Unsupported camera model: {model}")

            f_val = float(elems[4])
            cx = float(elems[5])
            cy = float(elems[6])

            K = torch.tensor([
                [f_val, 0.0, cx],
                [0.0, f_val, cy],
                [0.0, 0.0, 1.0]
            ], dtype=torch.float32)

            cameras[camera_id] = K

    return cameras


# ============================================================
# COLMAP images.txt parser
# ============================================================

def load_image_camera_ids(images_txt):
    """
    Returns:
        camera_ids: list of camera_id in image order
    """
    camera_ids = []

    with open(images_txt, "r") as f:
        lines = f.readlines()

    i = 0
    while i < len(lines):
        line = lines[i].strip()
        i += 1

        if not line or line.startswith("#"):
            continue

        elems = line.split()
        camera_id = int(elems[8])
        camera_ids.append(camera_id)

        i += 1  # skip POINTS2D line

    return camera_ids


# ============================================================
# Normal computation
# ============================================================

def compute_normals(depth, K):
    """
    depth: (H, W) torch
    K: (3, 3) torch
    returns: (H, W, 3)
    """
    depth = depth.unsqueeze(0).unsqueeze(0)  # (1,1,H,W)
    K = K.unsqueeze(0)                      # (1,3,3)

    normals = depth_ops.depth_to_normals(depth, K)
    normals = normals.squeeze(0).permute(1, 2, 0)

    return normals


# ============================================================
# Main
# ============================================================

def main(args):
    cameras = load_cameras(args.cameras_txt)
    camera_ids = load_image_camera_ids(args.images_txt)

    os.makedirs(args.output_dir, exist_ok=True)

    print(f"[INFO] Found {len(camera_ids)} images")

    for idx, camera_id in enumerate(camera_ids):
        depth_name = f"{idx:08d}.tiff"
        depth_path = os.path.join(args.depth_dir, depth_name)

        if not os.path.exists(depth_path):
            print(f"[SKIP] Missing depth: {depth_name}")
            continue

        print(f"[PROCESS] {depth_name} → camera {camera_id}")

        depth = tiff.imread(depth_path).astype(np.float32)
        depth *= args.depth_scale
        depth = torch.from_numpy(depth)

        K = cameras[camera_id]

        normals = compute_normals(depth, K)

        # mask invalid depth
        valid = depth > 0
        normals[~valid] = 0

        normals_np = normals.cpu().numpy().astype(np.float32)

        out_path = os.path.join(args.output_dir, f"{idx:08d}.pfm")
        save_pfm(out_path, normals_np)

    print("[DONE] All normal maps generated.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cameras_txt", required=True)
    parser.add_argument("--images_txt", required=True)
    parser.add_argument("--depth_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument(
        "--depth_scale",
        type=float,
        default=1.0,
        help="0.001 if depth is in millimeters"
    )
    args = parser.parse_args()
    main(args)
