# print the tensor from "../vision_only.safetensors"


import torch
from safetensors.torch import load_file 


tensor_to_view = "model.visual.blocks.23.norm1.bias"
# tensor_to_view = "vision_encoder.layers.0.attention.qkv.weight"
model_path = "../visual_only.safetensors"
state_dict = load_file(model_path)
tensor = state_dict[tensor_to_view]
print(f"Tensor shape: {tensor.shape}")
print(tensor)