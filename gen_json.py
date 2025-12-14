import os
import json
import glob
import numpy as np
import re
import cv2

# ================= CONFIGURATION =================
# Directory containing your 00000000_cam.txt files
DATA_DIR = "./cams" 
# Folder prefix for images in the final JSON (e.g., "images/00000000.jpg")
IMAGE_FOLDER = "images" 
# Image extension (change to .png if needed)
IMG_EXT = ".jpg"
# =================================================

def parse_custom_cam(txt_path):
    """
    Parses the user's specific cam.txt format:
    extrinsic
    R00 R01 R02 Tx
    ...
    intrinsic
    fx  0   cx
    0   fy  cy
    0   0   1
    """
    with open(txt_path, 'r') as f:
        # Read all lines and strip whitespace
        lines = [l.strip() for l in f.readlines() if l.strip()]

    # --- Parse Extrinsic ---
    # Find the line containing 'extrinsic'
    try:
        ext_idx = lines.index('extrinsic')
    except ValueError:
        raise ValueError(f"Could not find 'extrinsic' keyword in {txt_path}")
    
    # Read the next 4 lines
    E = []
    for i in range(ext_idx + 1, ext_idx + 5):
        E.append([float(x) for x in lines[i].split()])
    E = np.array(E, dtype=np.float32)

    # --- Parse Intrinsic ---
    try:
        int_idx = lines.index('intrinsic')
    except ValueError:
        # Fallback: if 'intrinsic' keyword is missing, assume it follows extrinsic
        # But based on your snippet, it is there.
        raise ValueError(f"Could not find 'intrinsic' keyword in {txt_path}")

    # Read the next 3 lines
    K = []
    for i in range(int_idx + 1, int_idx + 4):
        K.append([float(x) for x in lines[i].split()])
    K = np.array(K, dtype=np.float32)

    return K, E

def main():
    # 1. Find files named like 00000000_cam.txt
    cam_files = sorted(glob.glob(os.path.join(DATA_DIR, "*_cam.txt")))
    
    if not cam_files:
        print("No *_cam.txt files found.")
        return

    print(f"Found {len(cam_files)} camera files. Processing...")

    file_paths_dict = {}
    cameras_dict = {}

    for i, cam_file in enumerate(cam_files):
        # Filename is likely 00000000_cam.txt
        # We want the ID "0", "1", ...
        # If the file is 00000000_cam.txt, we can just use the loop index 'i' 
        # or extract the number from the filename.
        
        # Method: Extract number from filename (e.g. "00000042")
        basename = os.path.basename(cam_file)
        match = re.search(r'(\d+)', basename)
        if match:
            id_str = str(int(match.group(1))) # "00000000" -> 0 -> "0"
            img_name_base = match.group(1)    # "00000000"
        else:
            # Fallback to index if filename is weird
            id_str = str(i)
            img_name_base = f"{i:08d}"

        # Construct Image Path
        img_filename = f"{img_name_base}{IMG_EXT}"
        img_rel_path = f"{IMAGE_FOLDER}/{img_filename}"
        
        # Try to find actual image to get size
        real_img_path = os.path.join(DATA_DIR, img_filename)
        if os.path.exists(real_img_path):
            img = cv2.imread(real_img_path)
            if img is not None:
                h, w = img.shape[:2]
            else:
                w, h = 1920, 1080 # Fallback
        else:
            # Fallback if image not present yet
            # Based on your intrinsic example (cx=1920, cy=1080), 
            # the image is likely 3840x2160 (4K) or the cx/cy are not center.
            # Wait, your snippet says:
            # 2667... 0 1920.0
            # 0 2667... 1080.0
            # If principal point is at 1920, 1080, the image size is likely double that:
            # Width = 1920 * 2 = 3840
            # Height = 1080 * 2 = 2160
            w, h = 3840, 2160 

        # 2. Parse Data
        K, E = parse_custom_cam(cam_file)

        # Extract specific values for JSON
        fx = K[0, 0]
        fy = K[1, 1]
        cx = K[0, 2]
        cy = K[1, 2]

        # Flatten Extrinsic 4x4 -> List of 16
        ext_flat = E.flatten().tolist()

        # 3. Populate Dictionary
        file_paths_dict[id_str] = img_rel_path
        
        cameras_dict[id_str] = {
            "flg": 2,
            "size": [w, h],
            "camera": {
                "intrinsic": {
                    "ppt": [float(cx), float(cy)],
                    "focal": [float(fx), float(fy)]
                },
                "extrinsic": ext_flat
            }
        }

    # 4. Build Final JSON Structure
    sfm_data = {
        "image_path": {
            "file_paths": file_paths_dict
        },
        "bbox": {
            "transform": [
                1.0, 0.0, 0.0, 0.0,
                0.0, 1.0, 0.0, 0.0,
                0.0, 0.0, 1.0, 0.0,
                0.0, 0.0, 0.0, 1.0
            ]
        },
        "camera_track_map": {
            "images": cameras_dict
        }
    }

    # 5. Save
    out_file = "sfm_scene.json"
    with open(out_file, 'w') as f:
        json.dump(sfm_data, f, indent=4)
        
    print(f"[Success] Generated {out_file} covering {len(cameras_dict)} cameras.")

if __name__ == "__main__":
    main()
