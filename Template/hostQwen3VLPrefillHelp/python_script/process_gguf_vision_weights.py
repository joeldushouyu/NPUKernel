# convert gguf vision to safetensors






gguf_input_file_path = "../gguf_vision_weights/4b-instruct/mmproj-BF16.gguf"
safetensors_output_file_path = "../gguf_vision_weights/4b-instruct/visual_from_gguf.safetensors"



import re
import os
import einops
from safetensors import safe_open
from safetensors.torch import save_file 
import torch  # Need torch to convert numpy arrays for save_file
from gguf import GGUFReader  # <-- The library to read GGUF files
from gguf import GGMLQuantizationType
from einops import repeat, rearrange



def mm_weight_rearrange(weight:torch.Tensor):
    
    MM_K = 512
    MM_N = 64
    
    
    # for now
    print(weight.shape)
    assert len(weight.shape) == 2
    assert weight.shape[1] % MM_K ==0 # div by K, because the matrix will be transpose in real operation  by treating row-major as column jaor order
    assert weight.shape[0] % MM_N==0

    weight = rearrange( weight, 
                    "(N mm_n) (K mm_k) -> (N K) (mm_n mm_k)",
                     mm_k = MM_K,mm_n = MM_N).contiguous()
    
    return weight
def gguf_to_safetensor_name_remapping(gguf_tensor_name:str, raw_tensor: torch.Tensor)->tuple[str, torch.Tensor]:
    
    # build a regrex mapping where key is the gguf_tensor_name pattern, and value is the desired safetensor name pattern
    safetensor_name = None
    return_tens = raw_tensor
    if gguf_tensor_name ==  "v.position_embd.weight":
        safetensor_name=  "model.visual.pos_embed.weight"
        # No transpose needed - shape reversal already gives correct layout
    elif gguf_tensor_name.startswith("v.patch_embd"):
        safetensor_name =  gguf_tensor_name.replace("v.patch_embd", "model.visual.patch_embed.proj" )
        # No rearrangement needed - GGUF just reverses shape metadata, data is in original order
        
    elif gguf_tensor_name.startswith( "v.post_ln"):
        safetensor_name =  gguf_tensor_name.replace("v.post_ln","model.visual.merger.norm")
    elif gguf_tensor_name.startswith("mm.0"):
        safetensor_name = gguf_tensor_name.replace("mm.0", "model.visual.merger.linear_fc1")
        if "weight" in safetensor_name:
            return_tens = mm_weight_rearrange(raw_tensor)
    elif gguf_tensor_name.startswith("mm.2"):
        safetensor_name =  gguf_tensor_name.replace("mm.2", "model.visual.merger.linear_fc2")
        if "weight" in safetensor_name:
            return_tens = mm_weight_rearrange(raw_tensor)
    elif gguf_tensor_name.startswith("v.deepstack"):
        prefix = "v.deepstack."
        # Extract layer index (handles multi-digit indices)
        after_prefix = gguf_tensor_name[len(prefix):]
        layer_idx = int(after_prefix.split('.')[0])
        
        safe_tensor_idx = -1
        if int(layer_idx) == 5:
            safe_tensor_idx = 0
        elif int(layer_idx) == 11:
            safe_tensor_idx = 1
        elif int(layer_idx) == 17:
            safe_tensor_idx = 2
        if gguf_tensor_name.endswith("fc1.bias"):
            safetensor_name =  f"model.visual.deepstack_merger_list.{safe_tensor_idx}.linear_fc1.bias"
        elif gguf_tensor_name.endswith("fc1.weight"):
            safetensor_name =  f"model.visual.deepstack_merger_list.{safe_tensor_idx}.linear_fc1.weight"
            return_tens = mm_weight_rearrange(raw_tensor)
        elif gguf_tensor_name.endswith("fc2.bias"):
            safetensor_name =  f"model.visual.deepstack_merger_list.{safe_tensor_idx}.linear_fc2.bias"
        elif gguf_tensor_name.endswith("fc2.weight"):
            safetensor_name =  f"model.visual.deepstack_merger_list.{safe_tensor_idx}.linear_fc2.weight"
            return_tens = mm_weight_rearrange(raw_tensor)
        elif gguf_tensor_name.endswith("norm.bias"):
            safetensor_name =  f"model.visual.deepstack_merger_list.{safe_tensor_idx}.norm.bias"
        elif gguf_tensor_name.endswith("norm.weight"):
            safetensor_name =  f"model.visual.deepstack_merger_list.{safe_tensor_idx}.norm.weight"
        else:
            raise ValueError(f"unexpected v.deepstack with gguf_name {gguf_tensor_name}")
    elif gguf_tensor_name.startswith("v.blk."):
        prefix = "v.blk."
        # Extract layer index (handles multi-digit indices)
        after_prefix = gguf_tensor_name[len(prefix):]
        layer_idx = int(after_prefix.split('.')[0])
        
        if gguf_tensor_name.endswith("attn_out.bias"):
            safetensor_name =  f"model.visual.blocks.{layer_idx}.attn.proj.bias"
        elif gguf_tensor_name.endswith("attn_out.weight"):
            safetensor_name =  f"model.visual.blocks.{layer_idx}.attn.proj.weight"
            return_tens = mm_weight_rearrange(raw_tensor)
        elif gguf_tensor_name.endswith("attn_qkv.bias"):
            safetensor_name =  f"model.visual.blocks.{layer_idx}.attn.qkv.bias"
        elif gguf_tensor_name.endswith("attn_qkv.weight"):
            safetensor_name =  f"model.visual.blocks.{layer_idx}.attn.qkv.weight"
            return_tens = mm_weight_rearrange(raw_tensor)
        elif gguf_tensor_name.endswith("ffn_up.bias"):
            safetensor_name =  f"model.visual.blocks.{layer_idx}.mlp.linear_fc1.bias"
        elif gguf_tensor_name.endswith("ffn_up.weight"):
            safetensor_name =  f"model.visual.blocks.{layer_idx}.mlp.linear_fc1.weight"
            return_tens = mm_weight_rearrange(raw_tensor)
        elif gguf_tensor_name.endswith("fn_down.weight"):
            safetensor_name =  f"model.visual.blocks.{layer_idx}.mlp.linear_fc2.weight"
            return_tens = mm_weight_rearrange(raw_tensor)
        elif gguf_tensor_name.endswith("ffn_down.bias"):
            safetensor_name=  f"model.visual.blocks.{layer_idx}.mlp.linear_fc2.bias"
        elif gguf_tensor_name.endswith("ln1.bias"):
            safetensor_name =  f"model.visual.blocks.{layer_idx}.norm1.bias"
        elif gguf_tensor_name.endswith("ln1.weight"):
            safetensor_name =  f"model.visual.blocks.{layer_idx}.norm1.weight"
        elif gguf_tensor_name.endswith("ln2.bias"):
            safetensor_name =  f"model.visual.blocks.{layer_idx}.norm2.bias"
        elif gguf_tensor_name.endswith("ln2.weight"):
            safetensor_name =  f"model.visual.blocks.{layer_idx}.norm2.weight"
        else:
            raise ValueError(f"unexpected gguf name at v.blk : {gguf_tensor_name}")
    else:
        raise ValueError(f"Unexpected gguf name: {gguf_tensor_name}")
    
    return  safetensor_name, return_tens
    
print(f"Loading GGUF file: {gguf_input_file_path}")


reader = GGUFReader(gguf_input_file_path, 'r')

tensors_dict = {}
patch_embed_weights = {}  # Store patch_embed weights for concatenation

print("Reading tensors from GGUF...")
# 3. Iterate through the tensors in the file
for tensor in reader.tensors:
    _tensor_name = tensor.name
    
    # tensor.data is loaded as a numpy array
    tensor_data_np = tensor.data
    
    # Get the actual GGUF tensor type from metadata
    gguf_tensor_type = tensor.tensor_type
    
    # Get the GGUF shape from metadata
    gguf_shape = tuple(tensor.shape)

    raw_tens = torch.from_numpy(tensor_data_np.copy())
    
    # Check the GGUF tensor_type to determine if it's actually bfloat16
    if raw_tens.dtype == torch.uint8 and gguf_tensor_type ==GGMLQuantizationType.BF16:
        tensor_uint8 = raw_tens
        tensor_uint16 = tensor_uint8.view(torch.uint16)
        raw_tens = tensor_uint16.view(torch.bfloat16)

    elif raw_tens.dtype == torch.float32:
        # convert to bfloat16 to save space
       raw_tens= raw_tens.to(torch.bfloat16)
    
    # Reshape to the actual GGUF shape (not the flattened safetensor shape)
    # IMPORTANT: GGUF reverses shape dimensions for metadata, but data is in original order
    # So we need to reverse the shape back to get the actual tensor layout
    actual_shape = tuple(reversed(gguf_shape))
    raw_tens = raw_tens.reshape(actual_shape)

  
    new_tensor_name, final_tens = gguf_to_safetensor_name_remapping(_tensor_name, raw_tens)
    
    # Special handling for patch_embed.proj.weight - need to concatenate .weight and .weight.1
    # These represent the two temporal slices of a 3D convolution
    if new_tensor_name == "model.visual.patch_embed.proj.weight":
        patch_embed_weights[0] = final_tens  # First temporal slice
        print(f"First temporal slice shape: {final_tens.shape}")
        continue  # Don't add yet, wait for .weight.1
    elif new_tensor_name == "model.visual.patch_embed.proj.weight.1":
        patch_embed_weights[1] = final_tens  # Second temporal slice
        # Restore the original Conv3D weight by stacking along temporal dimension (dim=2)
        # Original split: data_torch[:, :, 0, ...] and data_torch[:, :, 1, ...]
        # So we need to stack at dim=2 to get shape [out_channels, in_channels, 2, height, width]
        print(f"Second temporal slice shape: {final_tens.shape}")
        combined = torch.stack([patch_embed_weights[0], patch_embed_weights[1]], dim=2)
        print(f"Combined patch_embed weight shape: {combined.shape}")
        tensors_dict["model.visual.patch_embed.proj.weight"] = combined
        continue
    else:
        tensors_dict[new_tensor_name] = final_tens    
    # Debug: print shape information
    print(f"GGUF tensor: {_tensor_name}")
    print(f"  GGUF metadata shape: {tensor.shape}")
    print(f"  Raw tensor shape (after reshape): {raw_tens.shape}")
    print(f"  Final SafeTensor shape: {final_tens.shape}")
    print(f"  -> SafeTensor name: {new_tensor_name}")


# Ensure the output directory exists
os.makedirs(os.path.dirname(safetensors_output_file_path), exist_ok=True)

# 5. Use the save_file function you imported
save_file(tensors_dict, safetensors_output_file_path)

print("Done.")