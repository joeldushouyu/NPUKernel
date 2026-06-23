import torch
import numpy as np
from safetensors.torch import load_file

def save_bfloat16_tensor(tensor, filename):
    """
    Save a bfloat16 tensor to a binary file by viewing it as uint8.
    
    Args:
        tensor: PyTorch tensor in bfloat16 format
        filename: Output binary file path
    """
    # View as uint16 first (bfloat16 is 16 bits), then get the raw bytes
    tensor_uint16 = tensor.view(torch.uint8)
    tensor_np = tensor_uint16.cpu().numpy()
    
    # Save to binary file
    tensor_np.tofile(filename)
    print(f"Saved {filename}: shape={tensor.shape}, dtype=bfloat16, size={tensor_np.nbytes} bytes")

def load_bfloat16_tensor(filename, shape):
    """
    Load a bfloat16 tensor from a binary file.
    
    Args:
        filename: Input binary file path
        shape: Original shape of the tensor
    
    Returns:
        PyTorch tensor in bfloat16 format
    """
    # Read bytes from file
    tensor_bytes = np.fromfile(filename, dtype=np.uint8)
    
    # View as bfloat16 and reshape
    tensor_flat = torch.from_numpy(tensor_bytes).view(torch.bfloat16)
    tensor = tensor_flat.reshape(shape)
    
    print(f"Loaded {filename}: shape={shape}, dtype=bfloat16")
    return tensor

# Load tensors from safetensors file
safetensors_path = "../visual_tensors_step_0.safetensors"
print(f"Loading tensors from {safetensors_path}...")
tensors = load_file(safetensors_path)



layer_idx = 0
batch_idx = 2
# Extract the attention tensors
vision_attention_k_0_1 = tensors[f'vision_attention_k_{layer_idx}_{batch_idx}']
vision_attention_q_0_1 = tensors[f'vision_attention_q_{layer_idx}_{batch_idx}']
vision_attention_v_0_1 = tensors[f'vision_attention_v_{layer_idx}_{batch_idx}']
vision_attention_output_0_1 = tensors[f'vision_attention_output_{layer_idx}_{batch_idx}']

print(f"\nExtracted tensors:")
print(f"  vision_attention_k_0_1: {vision_attention_k_0_1.shape}, {vision_attention_k_0_1.dtype}")
print(f"  vision_attention_q_0_1: {vision_attention_q_0_1.shape}, {vision_attention_q_0_1.dtype}")
print(f"  vision_attention_v_0_1: {vision_attention_v_0_1.shape}, {vision_attention_v_0_1.dtype}")
print(f"  vision_attention_output_0_1: {vision_attention_output_0_1.shape}, {vision_attention_output_0_1.dtype}")

# Save tensors to binary files
print(f"\nSaving tensors to binary files...")
save_bfloat16_tensor(vision_attention_k_0_1, f"vision_attention_k_{layer_idx}_{batch_idx}.bin")
save_bfloat16_tensor(vision_attention_q_0_1, f"vision_attention_q_{layer_idx}_{batch_idx}.bin")
save_bfloat16_tensor(vision_attention_v_0_1, f"vision_attention_v_{layer_idx}_{batch_idx}.bin")
save_bfloat16_tensor(vision_attention_output_0_1, f"vision_attention_output_{layer_idx}_{batch_idx}.bin")

print(f"\nDone! All tensors saved successfully.")

