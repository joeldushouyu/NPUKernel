# this python file will process the safetensor file for inference
# specifically for gemma3 vision head

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
import numpy as np
from scipy.spatial.distance import cosine
import copy


# parameter specific to the gemma3 vision model

hidden_size = 1152
intermediate_size = 4304

total_encoder_layer = 27
original_safetensor_file = "model-00001-of-00001.safetensors"
output_safetensor_file = "processed" + original_safetensor_file


origin_data = load_file(original_safetensor_file)

# do a exact copy of origin_data
extended_data =  copy.deepcopy(origin_data)





hidden_size_padded = ((hidden_size + 511) // 512) * 512
intermediate_size_padded = ((intermediate_size + 511) // 512) * 512

print(f"hidden_size_padded_to_multiple_of_512: {hidden_size_padded}")
print(f"intermediate_size_padded_to_multiple_of_512: {intermediate_size_padded}")









def pad_and_store_col_major_flatten(original_tensor, padded_shape, output_dict, orignal_name):
    """
    Pads a rectangular tensor and stores the result in column-major order.

    - Takes an original tensor of shape [x, y].
    - Pads it with zeros to the target padded_shape [x_padded, y_padded].
    - Stores the final padded tensor in column-major memory layout.

    Args:
        original_tensor (torch.Tensor): The input rectangular tensor of shape [x, y].
        padded_shape (tuple[int, int]): The target shape [x_padded, y_padded].

    Returns:
        torch.Tensor: The padded tensor [x_padded, y_padded] in column-major order.
    """
    # Get original shape [x, y]
    x, y = original_tensor.shape
    x_padded, y_padded = padded_shape


    
    padded_tensor = torch.nn.functional.pad(
        original_tensor,
        pad=(0, y_padded - y, 0, x_padded - x)
    )
    
    #BY default safetensor store in row major, so serial to 1D array
    
    # The transpose is for column-major storage, not change the shape
    padded_T_flat = padded_tensor.T.contiguous().flatten()
    output_dict[f"{orignal_name}_col_major_flat"] = padded_T_flat.contiguous()
    output_dict[f"{orignal_name}_shape"] = torch.tensor([x_padded, y_padded], dtype=torch.int32)

    
    
    


def pad_and_store_col_major(original_tensor, padded_shape):
    """
    Pads a rectangular tensor and stores the result in column-major order.

    - Takes an original tensor of shape [x, y].
    - Pads it with zeros to the target padded_shape [x_padded, y_padded].
    - Stores the final padded tensor in column-major memory layout.

    Args:
        original_tensor (torch.Tensor): The input rectangular tensor of shape [x, y].
        padded_shape (tuple[int, int]): The target shape [x_padded, y_padded].

    Returns:
        torch.Tensor: The padded tensor [x_padded, y_padded] in column-major order.
    """
    # Get original shape [x, y]
    x, y = original_tensor.shape
    x_padded, y_padded = padded_shape

    # Ensure the target shape is valid
    if x_padded < x or y_padded < y:
        raise ValueError(f"Padded shape [{x_padded}, {y_padded}] must be larger than or "
                         f"equal to original shape [{x}, {y}] in both dimensions.")

    # Step 1: Create the new [x_padded, y_padded] tensor filled with zeros.
    padded_tensor = torch.zeros(
        (x_padded, y_padded),
        dtype=original_tensor.dtype,
        device=original_tensor.device
    )

    # Copy the original [x, y] tensor's data into the top-left corner.
    padded_tensor[0:x, 0:y] = original_tensor

    # Step 2: Convert the memory layout of the padded tensor to column-major.
    # The .T.contiguous().T idiom is the standard PyTorch way to do this.
    col_major_tensor = padded_tensor.T.contiguous().T
    
    return col_major_tensor
for layer_id in range(total_encoder_layer):
    
    layer_q_project_str = f"vision_tower.vision_model.encoder.layers.{layer_id}.self_attn.q_proj.weight"
    layer_k_project_str = f"vision_tower.vision_model.encoder.layers.{layer_id}.self_attn.k_proj.weight"
    layer_v_project_str = f"vision_tower.vision_model.encoder.layers.{layer_id}.self_attn.v_proj.weight"
    layer_o_project_Str = f"vision_tower.vision_model.encoder.layers.{layer_id}.self_attn.out_proj.weight"

    # for q, k, v, o projection matrix, Expand them to padded, then store in col major order
    original_q_project_mm = origin_data[layer_q_project_str]
    original_k_project_mm = origin_data[layer_k_project_str]
    original_v_project_mm = origin_data[layer_v_project_str]
    original_output_project_mm = origin_data[layer_o_project_Str]
    
    extended_data[layer_q_project_str] = pad_and_store_col_major(original_q_project_mm, ( hidden_size_padded, hidden_size_padded)).contiguous()
    extended_data[layer_q_project_str] = pad_and_store_col_major(original_q_project_mm, ( hidden_size_padded, hidden_size_padded)).contiguous()
    extended_data[layer_k_project_str] = pad_and_store_col_major(original_k_project_mm, ( hidden_size_padded, hidden_size_padded)).contiguous()
    extended_data[layer_v_project_str] = pad_and_store_col_major(original_v_project_mm, ( hidden_size_padded, hidden_size_padded)).contiguous()
    extended_data[layer_o_project_Str] = pad_and_store_col_major(original_output_project_mm, ( hidden_size_padded, hidden_size_padded)).contiguous()

    
    
    # pad_and_store_col_major_flatten(original_q_project_mm, (hidden_size_padded, hidden_size_padded), extended_data, layer_q_project_str)
    # pad_and_store_col_major_flatten(original_k_project_mm, (hidden_size_padded, hidden_size_padded), extended_data, layer_k_project_str)
    # pad_and_store_col_major_flatten(original_v_project_mm, (hidden_size_padded, hidden_size_padded), extended_data, layer_v_project_str)
    # pad_and_store_col_major_flatten(original_output_project_mm, (hidden_size_padded, hidden_size_padded), extended_data, layer_o_project_Str)
    
    
    # Process MLP weights
    fc1_weight_str = f"vision_tower.vision_model.encoder.layers.{layer_id}.mlp.fc1.weight"
    fc2_weight_str = f"vision_tower.vision_model.encoder.layers.{layer_id}.mlp.fc2.weight"

    # For FC1: Original [intermediate_size, hidden_size] -> need transpose to [hidden_size, intermediate_size]
    # But we want to store it in column-major as [hidden_size_padded, intermediate_size_padded]
    original_fc1_weight = origin_data[fc1_weight_str]  # [intermediate_size, hidden_size]
    # For FC2: Original [hidden_size, intermediate_size] -> need transpose to [intermediate_size, hidden_size]
    # But we want to store it in column-major as [intermediate_size_padded, hidden_size_padded]
    original_fc2_weight = origin_data[fc2_weight_str]  # [hidden_size, intermediate_size]


    # Step 1: Transpose to get [hidden_size, intermediate_size]  
    fc1_transposed = original_fc1_weight.transpose(0, 1)
    # Step 1: Transpose to get [intermediate_size, hidden_size]
    fc2_transposed = original_fc2_weight.transpose(0, 1)
    pad_and_store_col_major_flatten(fc1_transposed, (hidden_size_padded, intermediate_size_padded), extended_data, fc1_weight_str)
    pad_and_store_col_major_flatten(fc2_transposed, (intermediate_size_padded, hidden_size_padded), extended_data, fc2_weight_str)

    
# # add 1 to all gemma rms norm weights
# mm_soft_emb_weight_str = "multi_modal_projector.mm_soft_emb_norm.weight"
# original_mm_soft_emb_weight = origin_data[mm_soft_emb_weight_str]
# # Add 1.0 to the original weights
# extended_data[mm_soft_emb_weight_str] = original_mm_soft_emb_weight + 1.0   




    
# remove all tensors starts with name "language_"
for key in list(extended_data.keys()):
    if key.startswith("language_"):
        del extended_data[key]

# now save this to a safetensor file
save_file(extended_data, output_safetensor_file)













