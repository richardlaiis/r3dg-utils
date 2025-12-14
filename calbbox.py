import numpy as np
import struct
import os
import json

# ================= CONFIGURATION =================
PLY_PATH = "newdense_result_filtered/model/sparse.ply"   # Path to your fused point cloud
JSON_PATH = "newdense/cams/sfm_scene.json"    # Path to your existing json (optional, to update it)
TARGET_SCALE = 1.0              # 1.0 = Fit to [-1, 1] unit cube. 
                                # Change to ~400-500 if you want to match the specific '463' example style
# =================================================

def read_ply_vertices(filename):
    """ Robustly reads vertices from a binary or ascii PLY file using standard libs. """
    with open(filename, 'rb') as f:
        # 1. Parse Header
        header = []
        while True:
            line = f.readline().strip()
            header.append(line)
            if line == b'end_header':
                break
        
        header_str = [h.decode('utf-8') for h in header]
        
        # Find vertex count
        vertex_count = 0
        is_binary = False
        
        for line in header_str:
            if line.startswith('element vertex'):
                vertex_count = int(line.split()[-1])
            if line.startswith('format binary'):
                is_binary = True

        if vertex_count == 0:
            raise ValueError("Could not find 'element vertex' in PLY header")

        print(f"Reading {vertex_count} points from {filename}...")

        # 2. Read Data
        if is_binary:
            # Assuming standard float32 (x, y, z) + other props
            # We need to determine the size of one vertex from the header properties
            # This is a simplified parser assuming typical COLMAP output (x,y,z,nx,ny,nz,r,g,b)
            # or just (x,y,z). We'll try to guess stride based on common formats.
            
            # Common float size = 4 bytes. 
            # COLMAP fused ply often has: x,y,z,nx,ny,nz,r,g,b (3 float + 3 float + 3 uchar = 12+12+3 = 27 bytes?)
            # or x,y,z,r,g,b (12 + 3 = 15 bytes)
            
            # Let's rely on numpy for fast reading if we can guess the type
            # But safer to just read x,y,z if we assume standard float32 at start.
            
            # Read all remaining bytes
            data = f.read()
            
            # Heuristic to find stride
            stride = len(data) // vertex_count
            
            # Unpack first 3 floats (x, y, z) for every vertex
            # struct format for 3 floats is '3f'
            # We skip (stride - 12) bytes
            
            vertices = []
            for i in range(vertex_count):
                offset = i * stride
                xyz = struct.unpack_from('<3f', data, offset)
                vertices.append(xyz)
            
            return np.array(vertices)
        
        else:
            # ASCII parsing
            vertices = []
            for _ in range(vertex_count):
                parts = f.readline().split()
                vertices.append([float(parts[0]), float(parts[1]), float(parts[2])])
            return np.array(vertices)

def calculate_transform(points, scale_factor=1.0):
    """ Calculates the normalization transform matrix. """
    # 1. Compute Bounding Box
    min_xyz = np.min(points, axis=0)
    max_xyz = np.max(points, axis=0)
    
    center = (min_xyz + max_xyz) / 2.0
    size = max_xyz - min_xyz
    max_dim = np.max(size)
    
    print(f"Scene Center: {center}")
    print(f"Scene Size: {size}")
    
    # 2. Compute Scale
    # We want the largest dimension to map to 'scale_factor' (usually 1.0 or 0.9)
    # If target is [-1, 1], the full width is 2.0.
    # So s * max_dim = 2.0  => s = 2.0 / max_dim
    
    # However, user provided example has scale ~463 for a small scene.
    # We will use a standard normalization: scale = TARGET_SCALE / (max_dim / 2)
    s = scale_factor / (max_dim / 2.0)
    
    # 3. Construct Matrix
    # Transform P_new = S * (P_old - Center)
    # T = [ S  0  0  -S*Cx ]
    #     [ 0  S  0  -S*Cy ]
    #     [ 0  0  S  -S*Cz ]
    #     [ 0  0  0    1   ]
    
    T = np.eye(4)
    T[0, 0] = s
    T[1, 1] = s
    T[2, 2] = s
    
    T[0, 3] = -s * center[0]
    T[1, 3] = -s * center[1]
    T[2, 3] = -s * center[2]
    
    return T

def main():
    if not os.path.exists(PLY_PATH):
        print(f"Error: {PLY_PATH} not found.")
        return

    # 1. Read Points
    points = read_ply_vertices(PLY_PATH)
    
    # 2. Calculate Transform
    # Target scale 1.0 makes it fit in [-1, 1].
    T = calculate_transform(points, scale_factor=TARGET_SCALE)
    
    # Flatten to list
    T_flat = T.flatten().tolist()
    
    print("\nCalculated 'bbox' transform matrix:")
    print(T_flat)
    
    # 3. Update JSON if it exists
    if os.path.exists(JSON_PATH):
        try:
            with open(JSON_PATH, 'r') as f:
                data = json.load(f)
            
            # Update the bbox field
            if "bbox" not in data:
                data["bbox"] = {}
            
            data["bbox"]["transform"] = T_flat
            
            with open(JSON_PATH, 'w') as f:
                json.dump(data, f, indent=4)
            print(f"\n[Success] Updated {JSON_PATH} with new transform.")
            
        except Exception as e:
            print(f"Could not update JSON: {e}")
    else:
        print(f"\nCould not find {JSON_PATH} to update automatically. Please copy the matrix above.")

if __name__ == "__main__":
    main()
