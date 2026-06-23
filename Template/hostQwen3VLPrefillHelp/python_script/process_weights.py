



# given I have a safetensor at 
"/home/shouyud/.cache/huggingface/hub/models--Qwen--Qwen3-VL-4B-Instruct/snapshots/ebb281ec70b05090aa6165b016eac8ec08e71b17/model-00002-of-00002.safetensors"

# I want to load it, only keep all tensors start with name "model.visual", and save the result as "../visual_only.safetensors"

import os
import torch # Need PyTorch to handle the loaded tensors
# 🚨 CORRECTED IMPORT 🚨
from safetensors import safe_open
from safetensors.torch import save_file 
from tqdm import tqdm

# Define the paths
input_path = "/home/shouyud/.cache/huggingface/hub/models--Qwen--Qwen3-VL-4B-Instruct/snapshots/ebb281ec70b05090aa6165b016eac8ec08e71b17/model-00002-of-00002.safetensors"
# The output path is relative, make it absolute for better script execution context
output_path = os.path.abspath("../visual_only.safetensors") 
prefix_to_keep = "model.visual"

# Create a dictionary to hold the filtered tensors
filtered_tensors = {}

print(f"Loading and filtering tensors from: {input_path}")

## 1. Load the safetensors file and filter the keys
try:
    # Use "pt" (PyTorch) framework since we are dealing with model weights
    with safe_open(input_path, framework="pt", device="cpu") as f:
        
        all_keys = list(f.keys())
        # Filter the keys to only keep those that start with the desired prefix
        keys_to_keep = [key for key in all_keys if key.startswith(prefix_to_keep)]
        
        print(f"Found {len(all_keys)} tensors in total.")
        print(f"Keeping {len(keys_to_keep)} tensors with prefix '{prefix_to_keep}'.")

        # Iterate through the keys to keep and load the corresponding tensors
        for key in tqdm(keys_to_keep, desc="Loading visual tensors"):
            # 'get_tensor' loads the tensor data as a PyTorch tensor
            filtered_tensors[key] = f.get_tensor(key) 

except FileNotFoundError:
    print(f"Error: Input file not found at {input_path}")
    exit()
except Exception as e:
    print(f"An error occurred during loading: {e}")
    exit()

print("Tensor loading complete.")

## 2. Save the filtered tensors to a new safetensors file
try:
    # Ensure the output directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    print(f"Saving filtered tensors to: {output_path}")
    # The 'save_file' function from safetensors.torch is used here
    save_file(filtered_tensors, output_path)
    print("\nSaving complete. The file has been created successfully.")
except Exception as e:
    print(f"An error occurred during saving: {e}")
    exit()