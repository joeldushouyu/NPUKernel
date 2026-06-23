import torch
import torch.nn.functional as F
from safetensors.torch import load_file
import numpy as np
from scipy.spatial.distance import cosine

# Load prefill data
file_path = "prefill_data.safetensors"
data = load_file(file_path)

# Load tensors
img = data["before_conv2d"]       # shape: [N, C_in, H, W], dtype: bfloat16
kernels = data["conv2d_kernels"]  # shape: [C_out, C_in, K, K], dtype: float32
expected = data["after_conv2d"]   # shape: [N, C_out, H_out, W_out], dtype: float32

# Config
stride = 14
padding = 0

# Cast input image to float32 for computation
img = img.to(dtype=torch.float32)

# Perform convolution
output = F.conv2d(img, kernels, stride=stride, padding=padding)

# Flatten for comparison
output_np = output.flatten().numpy()
expected_np = expected.flatten().numpy()

# Error metrics
def rmse(a, b):
    return np.sqrt(np.mean((a - b) ** 2))

def relative_l1(a, b):
    return np.sum(np.abs(a - b)) / np.sum(np.abs(a))

def relative_l2(a, b):
    return np.linalg.norm(a - b) / np.linalg.norm(a)

def cosine_similarity(a, b):
    return 1 - cosine(a, b)

# Compute and print
print("First 20 values of output vs expected:")
for i in range(20):
    print(f"{expected_np[i]:.6f}   {output_np[i]:.6f}")

print("\n--- Error Metrics ---")
print(f"RMSE:            {rmse(expected_np, output_np):.6e}")
print(f"Relative L1:     {relative_l1(expected_np, output_np):.6e}")
print(f"Relative L2:     {relative_l2(expected_np, output_np):.6e}")
print(f"Cosine Similarity: {cosine_similarity(expected_np, output_np):.6f}")
