# convert gguf vision to safetensors






gguf_input_file_path = "mmproj-BF16.gguf"
safetensors_output_file_path = "./vision/visual_from_gguf.safetensors"



from math import e
import re
import os
import einops
from safetensors import safe_open
from safetensors.torch import save_file 
import torch  # Need torch to convert numpy arrays for save_file
from gguf import GGUFReader  # <-- The library to read GGUF files
from gguf import GGMLQuantizationType
from einops import repeat, rearrange
import torch.nn.functional as F


# def mm_weight_rearrange(weight:torch.Tensor):
    
#     MM_K = 512
#     MM_N = 64
    
    
#     # for now
#     print(weight.shape)
#     assert len(weight.shape) == 2
    
#     # Need to padd weight to be multiple of MM_N and MM_K
    
    
#     assert weight.shape[1] % MM_K ==0 # div by K, because the matrix will be transpose in real operation  by treating row-major as column jaor order
#     assert weight.shape[0] % MM_N==0

#     weight = rearrange( weight, 
#                     "(N mm_n) (K mm_k) -> (N K) (mm_n mm_k)",
#                      mm_k = MM_K,mm_n = MM_N).contiguous()
    
#     return weight


def mm_weight_rearrange(weight: torch.Tensor, disable_reorder = False):
    
    MM_K = 256
    MM_N = 64 #NOTE: for now, for simplicity
    MM_N_padding = 256
    

    
    # for now
    print(f"Original shape: {weight.shape}")
    assert len(weight.shape) == 2
    #DEBUG: do a transpose on weight first
    
    # --- Start: Padding Logic ---
    
    orig_N, orig_K = weight.shape
    
    # Calculate padding needed for rows (dim 0) to be a multiple of MM_N
    # The rearrange pattern "(N mm_n)..." splits shape[0] by mm_n (MM_N)
    pad_N = (MM_N_padding - orig_N % MM_N_padding) % MM_N_padding
    
    # Calculate padding needed for columns (dim 1) to be a multiple of MM_K
    # The rearrange pattern "...(K mm_k)..." splits shape[1] by mm_k (MM_K)
    pad_K = (MM_K - orig_K % MM_K) % MM_K
    
    # Apply padding. The pad tuple is (left, right, top, bottom).
    # We pad on the right (for dim 1/K) and the bottom (for dim 0/N).
    if pad_N > 0 or pad_K > 0:
        weight = F.pad(weight, (0, pad_K, 0, pad_N), "constant", 0)
        print(f"Padded shape: {weight.shape}")
        
    # --- End: Padding Logic ---
    
    
    # These assertions should now always pass
    assert weight.shape[1] % MM_K == 0 
    assert weight.shape[0] % MM_N == 0
    if disable_reorder == False:
        weight = rearrange( weight, 
                        "(N mm_n) (K mm_k) -> N K (mm_n mm_k)",
                        mm_k = MM_K, mm_n = MM_N).contiguous()
    else:
        weight = weight.contiguous()
    
    return weight

def gguf_to_safetensor_name_remapping(gguf_tensor_name:str, raw_tensor: torch.Tensor)->tuple[str, torch.Tensor]:
    
    # build a regrex mapping where key is the gguf_tensor_name pattern, and value is the desired safetensor name pattern
    

    safetensor_name = None
    return_tens = raw_tensor
    if gguf_tensor_name ==  "mm.input_projection.weight":
        safetensor_name=  "multi_modal_projector.mm_input_projection_weight"
        print("multo_modale_projection")
        print(raw_tensor.shape)
        raw_tensor = raw_tensor.T.contiguous()  #DO a transpose on this 
        
        return_tens =  mm_weight_rearrange(raw_tensor )
        print("afert transform")
        print(raw_tensor.shape)
    elif gguf_tensor_name == "mm.soft_emb_norm.weight":
        safetensor_name = "multi_modal_projector.mm_soft_emb_norm.weight"
    elif gguf_tensor_name.startswith("v.patch_embd"):
        safetensor_name = gguf_tensor_name.replace( "v.patch_embd", "vision_tower.vision_model.embeddings.patch_embedding")
    elif gguf_tensor_name == "v.position_embd.weight":
        safetensor_name ="vision_tower.vision_model.embeddings.position_embedding.weight"
    elif gguf_tensor_name.startswith("v.post_ln"):
        safetensor_name = gguf_tensor_name.replace("v.post_ln", "vision_tower.vision_model.post_layernorm" )
    elif gguf_tensor_name.startswith("v.blk"):
            
        common_vision_encoder_header = "vision_tower.vision_model.encoder.layers"
        prefix = "v.blk."
        after_prefix = gguf_tensor_name[len(prefix):]
        layer_idx = int(after_prefix.split('.')[0])
        
        
        
        if gguf_tensor_name.endswith("ln1.bias"):
            safetensor_name =  f"{common_vision_encoder_header}.{layer_idx}.layer_norm1.bias"
        elif gguf_tensor_name.endswith("ln1.weight"):
            safetensor_name =  f"{common_vision_encoder_header}.{layer_idx}.layer_norm1.weight"
        elif gguf_tensor_name.endswith("ln2.bias"):
            safetensor_name =  f"{common_vision_encoder_header}.{layer_idx}.layer_norm2.bias"
        elif gguf_tensor_name.endswith("ln2.weight"):
            safetensor_name =  f"{common_vision_encoder_header}.{layer_idx}.layer_norm2.weight"
        elif gguf_tensor_name.endswith(f"ffn_down.bias"):
            safetensor_name =  f"{common_vision_encoder_header}.{layer_idx}.mlp.fc2.bias"
        elif gguf_tensor_name.endswith("ffn_down.weight"):
            if(layer_idx == 0):
                print("fc2 Weight")
                print(raw_tensor)
                print(raw_tensor.shape)
            return_tens =  mm_weight_rearrange(weight=raw_tensor)
            safetensor_name =  f"{common_vision_encoder_header}.{layer_idx}.mlp.fc2.weight"
        elif gguf_tensor_name.endswith("ffn_up.bias"):
            safetensor_name =  f"{common_vision_encoder_header}.{layer_idx}.mlp.fc1.bias"
        elif gguf_tensor_name.endswith("ffn_up.weight"):
            if(layer_idx == 0):
                print("fc1 Weight")
                print(raw_tensor)      
                print(raw_tensor.shape)                      
            return_tens =  mm_weight_rearrange(raw_tensor)
            safetensor_name =  f"{common_vision_encoder_header}.{layer_idx}.mlp.fc1.weight"
        elif gguf_tensor_name.endswith("attn_k.bias"):
            safetensor_name =  f"{common_vision_encoder_header}.{layer_idx}.self_attn.k_proj.bias"
        elif gguf_tensor_name.endswith("attn_k.weight"):
            safetensor_name =  f"{common_vision_encoder_header}.{layer_idx}.self_attn.k_proj.weight"
            return_tens =  mm_weight_rearrange(raw_tensor)
        elif gguf_tensor_name.endswith("attn_out.bias"):
            safetensor_name =  f"{common_vision_encoder_header}.{layer_idx}.self_attn.out_proj.bias"
        elif gguf_tensor_name.endswith("attn_out.weight"):
            return_tens =  mm_weight_rearrange(raw_tensor)
            safetensor_name =  f"{common_vision_encoder_header}.{layer_idx}.self_attn.out_proj.weight"
        elif gguf_tensor_name.endswith("attn_q.bias"):
            safetensor_name =  f"{common_vision_encoder_header}.{layer_idx}.self_attn.q_proj.bias"
        elif gguf_tensor_name.endswith("attn_q.weight"):
            return_tens =  mm_weight_rearrange(raw_tensor)
            safetensor_name =  f"{common_vision_encoder_header}.{layer_idx}.self_attn.q_proj.weight"
        elif gguf_tensor_name.endswith("attn_v.bias"):
            safetensor_name =  f"{common_vision_encoder_header}.{layer_idx}.self_attn.v_proj.bias"
        elif gguf_tensor_name.endswith("attn_v.weight"):
            return_tens =  mm_weight_rearrange(raw_tensor)
            safetensor_name =  f"{common_vision_encoder_header}.{layer_idx}.self_attn.v_proj.weight"
    else:
        raise ValueError("UNKNOWN Case")
        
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

    elif raw_tens.dtype == torch.float32 or raw_tens.dtype == torch.float16:
        # convert to bfloat16 to save space
       raw_tens= raw_tens.to(torch.bfloat16)
    
    # # Reshape to the actual GGUF shape (not the flattened safetensor shape)
    # # IMPORTANT: GGUF reverses shape dimensions for metadata, but data is in original order
    # # So we need to reverse the shape back to get the actual tensor layout
    # actual_shape = tuple(reversed(gguf_shape))
    # raw_tens = raw_tens.reshape(actual_shape)

  
    new_tensor_name, final_tens = gguf_to_safetensor_name_remapping(_tensor_name, raw_tens)
    
    # Special handling for patch_embed.proj.weight - need to concatenate .weight and .weight.1
    # These represent the two temporal slices of a 3D convolution
  
    tensors_dict[new_tensor_name] = final_tens    
    # # Debug: print shape information
    # print(f"GGUF tensor: {_tensor_name}")
    # print(f"  GGUF metadata shape: {tensor.shape}")
    # print(f"  Raw tensor shape (after reshape): {raw_tens.shape}")
    # print(f"  Final SafeTensor shape: {final_tens.shape}")
    # print(f"  -> SafeTensor name: {new_tensor_name}")


# Ensure the output directory exists
os.makedirs(os.path.dirname(safetensors_output_file_path), exist_ok=True)

# 5. Use the save_file function you imported
save_file(tensors_dict, safetensors_output_file_path)

print("Done.")