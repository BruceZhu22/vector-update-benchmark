#!/usr/bin/env python3
"""Convert fvecs to fbin format for Wolverine"""
import numpy as np
import struct
import sys

def load_fvecs(filename, max_vectors=None):
    """Load fvecs format file"""
    vectors = []
    with open(filename, 'rb') as f:
        while True:
            dim_bytes = f.read(4)
            if not dim_bytes:
                break
            dim = struct.unpack('i', dim_bytes)[0]
            vec = np.frombuffer(f.read(dim * 4), dtype=np.float32)
            vectors.append(vec)
            if max_vectors and len(vectors) >= max_vectors:
                break
            if len(vectors) % 100000 == 0:
                print(f"Loaded {len(vectors)} vectors...")
    return np.array(vectors)

def save_fbin(filename, data):
    """Save to fbin format (num_vectors, dim, then flat data)"""
    num_vectors, dim = data.shape
    with open(filename, 'wb') as f:
        f.write(struct.pack('i', num_vectors))
        f.write(struct.pack('i', dim))
        f.write(data.tobytes())
    print(f"Saved {num_vectors} vectors of dim {dim} to {filename}")

def load_ivecs(filename):
    """Load ivecs format file"""
    vectors = []
    with open(filename, 'rb') as f:
        while True:
            dim_bytes = f.read(4)
            if not dim_bytes:
                break
            dim = struct.unpack('i', dim_bytes)[0]
            vec = np.frombuffer(f.read(dim * 4), dtype=np.int32)
            vectors.append(vec)
    return np.array(vectors)

def save_groundtruth_bin(filename, data, k=100):
    """Save groundtruth to bin format"""
    num_queries = data.shape[0]
    gt_dim = min(k, data.shape[1])
    with open(filename, 'wb') as f:
        f.write(struct.pack('i', num_queries))
        f.write(struct.pack('i', gt_dim))
        # Save as uint32
        data_k = data[:, :gt_dim].astype(np.uint32)
        f.write(data_k.tobytes())
    print(f"Saved {num_queries} groundtruth entries with k={gt_dim} to {filename}")

if __name__ == "__main__":
    base_dir = "datasets/gist"
    
    # Convert base vectors
    print("Converting base vectors...")
    base = load_fvecs(f"{base_dir}/gist_base.fvecs")
    save_fbin(f"{base_dir}/gist_base.fbin", base)
    
    # Convert query vectors
    print("\nConverting query vectors...")
    query = load_fvecs(f"{base_dir}/gist_query.fvecs")
    save_fbin(f"{base_dir}/gist_query.fbin", query)
    
    # Convert groundtruth
    print("\nConverting groundtruth...")
    gt = load_ivecs(f"{base_dir}/gist_groundtruth.ivecs")
    save_groundtruth_bin(f"{base_dir}/gist_groundtruth_k100.bin", gt, k=100)
    
    print("\nDone!")
