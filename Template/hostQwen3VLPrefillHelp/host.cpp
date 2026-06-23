#include <bits/stdc++.h>
#include <boost/program_options.hpp>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdfloat>
#include "debug_utils.hpp"
#include <cassert>
#include <stdfloat>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <bit>
#include <cstdint>
#include <vector>
#include <thread>
#include <cinttypes>
#include "typedef.hpp"
#include "npu_utils.hpp"
#include "vm_args.hpp"
#include "utils.hpp"
#include "experimental/xrt_kernel.h"
#include "experimental/xrt_queue.h"
#include <iomanip>
#include "error_measure.hpp"
#include <bit> // std::bit_cast (C++20+)
#include <cstdint>
#include "debug_utils.hpp"
#include <cassert>
#include "typedef.hpp"
#include "npu_utils.hpp"
#include "vm_args.hpp"
#include "utils.hpp"
#include <stdfloat>
#include "qwen3_vision_prefill_helper.hpp"
#include "imageproc.hpp"
#include "imageprocAVX512.hpp"
#include "safe_tensors_util.hpp"
#include "image_utils.hpp"
#include "conv3dPatchEmbedding.hpp"
#include "pos_embed_interpolate.hpp"
#include "rot_pos_emb.hpp"
#include "norm.hpp"
#include <stdfloat>
#include "mmRuntimeSequence.hpp"
#include "vision_attention.hpp"
#include "seq_gen.hpp"
namespace po = boost::program_options;

int round_up_to_multiple(int x, int multiple)
{
    return ((x + multiple - 1) / multiple) * multiple;
}


#include <vector>
#include <string>

int main(int argc, const char *argv[])
{

    // Fix the seed to ensure reproducibility in CI.
    srand(0);

    // The core mm kernel
    std::string xclbin_name = "mm_bf16_accf32_emu.xclbin";//"mm_bf16_accf32_no_emulation.xclbin";
    npu_manager npu_instance(npu_device::device_npu2);    
    npu_app_desc accel_desc_0;
    accel_desc_0.xclbin_name = xclbin_name;
    accel_desc_0.app_name = "mm_bf16_accf32";
    npu_app app_mm_bfp = npu_instance.create_app(accel_desc_0);


    std::string attention_xclbin_name = "attn.xclbin";
    npu_app_desc attention_desc_0;
    attention_desc_0.xclbin_name = attention_xclbin_name;
    attention_desc_0.app_name = "attention";
    npu_app app_attention = npu_instance.create_app(attention_desc_0);


    // std::string xclbin_name_mm_fp = "mm_bf16_accf32_no_emulation_float_out.xclbin";
    // npu_app_desc accel_desc_fp;
    // accel_desc_fp.xclbin_name = xclbin_name_mm_fp;
    // accel_desc_fp.app_name = "mm_bf16_accf32_float_out";
    // npu_app app_mm_fp = npu_instance.create_app(accel_desc_fp);

    uint32_t rtp_address = 4096; // offset right after stack size
    uint32_t rtp_sync_lock_id = 10; // the rtp sync lock
    bool ENABLE_AXI4 = false;
    bool IS_B_ROW_MAJOR = false;

    uint32_t pad_requirement_for_MM = 256;
    uint32_t pad_requirement_for_attention = 32;

    std::string raw_image_uint8_filename = "raw_images.safetensors";
    safetensors::safetensors_t raw_image_uint8_st;
    std::map<std::string, int> raw_image_name_to_tensor_idx;
    const uint8_t* raw_image_uint8_st_ptr;
    {
        if(!load_saftensor_file(raw_image_uint8_filename, &raw_image_uint8_st, false)){
            return -1;
        }
        raw_image_uint8_st_ptr = raw_image_uint8_st.mmaped ?  raw_image_uint8_st.databuffer_addr  : raw_image_uint8_st.storage.data();
        raw_image_name_to_tensor_idx = name_to_tensor_index(raw_image_uint8_st);
    }

    std::string image_resize_uint8_filename = "resized_images.safetensors";
    safetensors::safetensors_t image_resize_st;
    std::map<std::string, int> image_resize_name_to_tensor_idx;
    const uint8_t* resized_image_uint8_st_ptr;
    {
        if(!load_saftensor_file(image_resize_uint8_filename, &image_resize_st, false)){
            return -1;
        }
        resized_image_uint8_st_ptr = image_resize_st.mmaped? image_resize_st.databuffer_addr  : image_resize_st.storage.data();
        image_resize_name_to_tensor_idx = name_to_tensor_index(image_resize_st);        
    }




    std::string image_rescale_uint8_filename = "recale.safetensors";
    safetensors::safetensors_t image_rescale_st;
    std::map<std::string, int> image_rescale_name_to_tensor_idx;
    const uint8_t* rescale_image_uint8_st_ptr;
    {
        if(!load_saftensor_file(image_rescale_uint8_filename, &image_rescale_st, false)){
            return -1;
        }
        rescale_image_uint8_st_ptr = image_rescale_st.mmaped? image_rescale_st.databuffer_addr  : image_rescale_st.storage.data();
        image_rescale_name_to_tensor_idx = name_to_tensor_index(image_rescale_st);        
    }

    std::string patches_filename = "patches.safetensors";
    safetensors::safetensors_t patches_st;
    std::map<std::string, int> patches_name_to_tensor_idx;
    const uint8_t* patches_st_ptr;
    {
        if(!load_saftensor_file(patches_filename, &patches_st, false)){
            return -1;
        }
        patches_st_ptr = patches_st.mmaped? patches_st.databuffer_addr  : patches_st.storage.data();
        patches_name_to_tensor_idx = name_to_tensor_index(patches_st);        
    }



    std::string visual_tensor_step_0_filename = "visual_tensors_step_0.safetensors";
    safetensors::safetensors_t visual_tensor_step_0_st;
    std::map<std::string, int> visual_tensor_step_0_name_to_tensor_idx;
    const uint8_t* visual_tensor_step_0_st_ptr;
    {
        if(!load_saftensor_file(visual_tensor_step_0_filename, &visual_tensor_step_0_st, false)){
            return -1;
        }    
        visual_tensor_step_0_st_ptr = visual_tensor_step_0_st.mmaped? visual_tensor_step_0_st.databuffer_addr  : visual_tensor_step_0_st.storage.data();
        visual_tensor_step_0_name_to_tensor_idx = name_to_tensor_index(visual_tensor_step_0_st);
    }

    std::string vision_weight_filename = "visual_only.safetensors";
    safetensors::safetensors_t vision_weight_st;
    std::map<std::string, int> vision_weight_name_to_tensor_idx;
    const uint8_t* vision_weight_st_ptr;
    {
        if(!load_saftensor_file(vision_weight_filename, &vision_weight_st, false)){
            return -1;
        }    
        vision_weight_st_ptr = vision_weight_st.mmaped? vision_weight_st.databuffer_addr  : vision_weight_st.storage.data();
        vision_weight_name_to_tensor_idx = name_to_tensor_index(vision_weight_st);
    }   

    // NOTE: for now
    std::cout << "num_image " << raw_image_name_to_tensor_idx.size() << std::endl;
    int num_image = raw_image_name_to_tensor_idx.size();



    // step 1, extract all raw image into one 

    std::vector<std::bfloat16_t> pixel_values;
    std::vector<std::vector<int32_t>> image_grid_thw;
    for(int i = 0; i < num_image; i++){
        
        safetensors::tensor_t  cur_image_tensor_st;
        uint8_t* cur_image_ptr;
        retrieveDataPtr<uint8_t>(
            "image_" + std::to_string(i),
            raw_image_uint8_st, raw_image_uint8_st_ptr,
            raw_image_name_to_tensor_idx,
            cur_image_tensor_st, &cur_image_ptr
        );

        // safetensors::tensor_t cur_reference_resized_image_tensor_st;
        // uint8_t* cur_reference_resized_image_ptr;
        // retrieveDataPtr<uint8_t>(
        //     "resized_image_" + std::to_string(i),
        //     image_resize_st, resized_image_uint8_st_ptr,
        //     image_resize_name_to_tensor_idx,
        //     cur_reference_resized_image_tensor_st, &cur_reference_resized_image_ptr
        // );

        // safetensors::tensor_t cur_rescale_image_tensor_st;
        // float* cur_rescale_image_ptr;
        // retrieveDataPtr<float>(
        //     "rescale_" + std::to_string(i),
        //     image_rescale_st, rescale_image_uint8_st_ptr,
        //     image_rescale_name_to_tensor_idx,
        //     cur_rescale_image_tensor_st, &cur_rescale_image_ptr
        // );
        safetensors::tensor_t cur_patches_tensor_st;
        float* cur_patches_ptr;
        retrieveDataPtr<float>(
            "patches_" + std::to_string(i),
            patches_st, patches_st_ptr,
            patches_name_to_tensor_idx,
            cur_patches_tensor_st, &cur_patches_ptr
        );


        //NOTE: assume image in channel, height, width
        int width = cur_image_tensor_st.shape[2];
        int height = cur_image_tensor_st.shape[1];
        int channels = cur_image_tensor_st.shape[0];
        image_preprocess(
            cur_image_ptr,
            pixel_values, image_grid_thw,
            width, height, channels
        );
    }


    // compare with the final pixel_values
    {
        safetensors::tensor_t cur_final_pixel_values_tensor_st;
        std::bfloat16_t* cur_final_pixel_values_ptr;
        retrieveDataPtr<std::bfloat16_t>(
            "initial_hidden_states",
            visual_tensor_step_0_st, visual_tensor_step_0_st_ptr,
            visual_tensor_step_0_name_to_tensor_idx,
            cur_final_pixel_values_tensor_st, &cur_final_pixel_values_ptr
        );
        std::cout << "Error after final pixel values comparison:" << std::endl;
        print_error_metrics<std::bfloat16_t, std::bfloat16_t>(
            pixel_values.data(), cur_final_pixel_values_ptr,
            1, 1, pixel_values.size(),
            1, pixel_values.size()
        );



        //NOTE: debug purpose
        // for now, let's use the reference pixel value
        std::cout << "****NOTE:Using the reference pixel values for debugging purpose.****" << std::endl;
        std::cout <<"pixel_values size " << pixel_values.size() << std::endl;
        std::memcpy(
            pixel_values.data(),
            cur_final_pixel_values_ptr,
            sizeof(std::bfloat16_t) * pixel_values.size()
        );

    }   
    

    int seq_len = 0;
    int seq_len_of_last_image = 0;
    for(auto val: image_grid_thw){
        int t = 1;
        for(int v: val){
            t*=v;
        }
        seq_len += t;
        seq_len_of_last_image = t;
    }
    int seq_len_padded = 0;
    if( seq_len_of_last_image %pad_requirement_for_attention != 0){
        seq_len_padded = round_up_to_multiple(  round_up_to_multiple(seq_len, pad_requirement_for_attention), pad_requirement_for_MM);
    }else{
        seq_len_padded = round_up_to_multiple(seq_len, pad_requirement_for_MM);
    }


    std::vector<std::bfloat16_t> hidden_state(seq_len_padded * QWEN3_VISION_HIDDEN_SIZE);
    
    std::cout <<  "Total seq len: " << seq_len << std::endl;
    // first, do the 3D patch embedding
    std::vector<std::bfloat16_t> patch_embed;
    {
        std::bfloat16_t* patch_embed_proj_weight;
        std::bfloat16_t* patch_embed_proj_bias;


        safetensors::tensor_t patch_embed_proj_weight_tensor_st;
        safetensors::tensor_t patch_embed_proj_bias_tensor_st;
        retrieveDataPtr<std::bfloat16_t>(
            "model.visual.patch_embed.proj.weight",
            vision_weight_st, vision_weight_st_ptr,
            vision_weight_name_to_tensor_idx,
            patch_embed_proj_weight_tensor_st, &patch_embed_proj_weight
       
        );

        retrieveDataPtr<std::bfloat16_t>(
            "model.visual.patch_embed.proj.bias",
            vision_weight_st, vision_weight_st_ptr,
            vision_weight_name_to_tensor_idx,
            patch_embed_proj_bias_tensor_st, &patch_embed_proj_bias
        );

        patch_embed = conv3d_patch_embed_avx512(
            pixel_values.data(),
            patch_embed_proj_weight,
            patch_embed_proj_bias,
            seq_len,
            3, // r, g, b
            QWEN3_VISION_EMBED_DIM,
            QWEN3_TEMPORAL_PATCH_SIZE,
            QWEN3_PATCH_SIZE

        );

        // compare the error 
        {
            std::bfloat16_t* after_patch_embedding_ptr;
            safetensors::tensor_t after_patch_embedding_tensor_st;
            retrieveDataPtr<std::bfloat16_t>(
                "after_patch_embed",
                visual_tensor_step_0_st, visual_tensor_step_0_st_ptr,
                visual_tensor_step_0_name_to_tensor_idx,
                after_patch_embedding_tensor_st, &after_patch_embedding_ptr
            );
            std::cout << "Error after patch embedding comparison:" << std::endl;
            print_error_metrics<std::bfloat16_t, std::bfloat16_t>(
                patch_embed.data(), after_patch_embedding_ptr,
                1, 
                seq_len, QWEN3_VISION_EMBED_DIM,
                seq_len, QWEN3_VISION_EMBED_DIM
            );
        }


    }




    std::vector<std::bfloat16_t> pos_embeds;
    {
        // load the pos embed weight
        std::bfloat16_t* pos_embed_weight;
        safetensors::tensor_t pos_embed_weight_tensor_st;
        retrieveDataPtr<std::bfloat16_t>(
            "model.visual.pos_embed.weight",
            vision_weight_st, vision_weight_st_ptr,
            vision_weight_name_to_tensor_idx,
            pos_embed_weight_tensor_st, &pos_embed_weight
        );
        pos_embeds = fast_pos_embed_interpolate(
            image_grid_thw,
            pos_embed_weight,
            std::sqrt(QWEN3_VISION_NUM_POSITION_EMBEDDINGS),
            QWEN3_VISION_EMBED_DIM,
            QWEN3_SPATIAL_MERGE_SIZE
        );

        {
            //compare the vector result
            std::bfloat16_t* after_pos_embed_ptr;
            safetensors::tensor_t after_pos_embed_tensor_st;
            retrieveDataPtr<std::bfloat16_t>(
                "pos_embeds",
                visual_tensor_step_0_st, visual_tensor_step_0_st_ptr,
                visual_tensor_step_0_name_to_tensor_idx,
                after_pos_embed_tensor_st, &after_pos_embed_ptr
            );
            std::cout << "Error after pos embed comparison:" << std::endl;
            print_error_metrics<std::bfloat16_t, std::bfloat16_t>(
                pos_embeds.data(), after_pos_embed_ptr,
                1,
                seq_len, QWEN3_VISION_HIDDEN_SIZE,
                seq_len, QWEN3_VISION_HIDDEN_SIZE
            );
        }

    }


    // now add pos_embeds with patch_embed
    simd_add(
        patch_embed.data(), pos_embeds.data(), 
        hidden_state.data(),
        seq_len *QWEN3_VISION_HIDDEN_SIZE
    );
    {
        // compare with reference. 
        std::bfloat16_t* after_add_pos_embed_ptr;
        safetensors::tensor_t after_add_pos_embed_tensor_st;
        retrieveDataPtr<std::bfloat16_t>(
            "after_hidden_states_plus_pos_embeds",
            visual_tensor_step_0_st, visual_tensor_step_0_st_ptr,
            visual_tensor_step_0_name_to_tensor_idx,
            after_add_pos_embed_tensor_st, &after_add_pos_embed_ptr
        );
        std::cout << "Error after hidden_states_plus_pos_embeds:" << std::endl;
        print_error_metrics<std::bfloat16_t, std::bfloat16_t>(
            hidden_state.data(), after_add_pos_embed_ptr,
            1,
            seq_len, QWEN3_VISION_HIDDEN_SIZE,
            seq_len_padded, QWEN3_VISION_HIDDEN_SIZE
        );
    }

    // Generate rotary position embeddings
    std::vector<float> rotary_pos_emb = rot_pos_emb_float(
        image_grid_thw,
        QWEN3_SPATIAL_MERGE_SIZE,           // spatial_merge_size = 2
        QWEN3_VISION_HEAD_DIM / 2           // rot_dim = 64 / 2 = 32
    );

    // Compare with reference
    {
        float* after_rotary_pos_emb_ptr;
        safetensors::tensor_t after_rotary_pos_emb_tensor_st;
        retrieveDataPtr<float>(
            "rotary_pos_emb",
            visual_tensor_step_0_st, visual_tensor_step_0_st_ptr,
            visual_tensor_step_0_name_to_tensor_idx,
            after_rotary_pos_emb_tensor_st, &after_rotary_pos_emb_ptr
        );
        
        std::cout << "Error after rotary_pos_emb comparison:" << std::endl;
        print_error_metrics<float, float>(
            rotary_pos_emb.data(), after_rotary_pos_emb_ptr,
            1,
            seq_len, QWEN3_VISION_HEAD_DIM / 2,  // output is rot_dim (row + col embeddings)
            seq_len_padded, QWEN3_VISION_HEAD_DIM / 2
        );
        
    }


    std::vector<float> cos_emb;
    std::vector<float> sin_emb;
    
    cos_sine_pose_emb(rotary_pos_emb, cos_emb, sin_emb);
    // Compare with reference
    {
        float* position_embeddings_cos_ptr;
        float* position_embeddings_sin_ptr;
        safetensors::tensor_t position_embeddings_cos_tensor_st;
        safetensors::tensor_t position_embeddings_sin_tensor_st;
        
        retrieveDataPtr<float>(
            "position_embeddings_cos",
            visual_tensor_step_0_st, visual_tensor_step_0_st_ptr,
            visual_tensor_step_0_name_to_tensor_idx,
            position_embeddings_cos_tensor_st, &position_embeddings_cos_ptr
        );
        
        retrieveDataPtr<float>(
            "position_embeddings_sin",
            visual_tensor_step_0_st, visual_tensor_step_0_st_ptr,
            visual_tensor_step_0_name_to_tensor_idx,
            position_embeddings_sin_tensor_st, &position_embeddings_sin_ptr
        );
        
        std::cout << "Error after position_embeddings_cos comparison:" << std::endl;
        print_error_metrics<float, float>(
            cos_emb.data(), position_embeddings_cos_ptr,
            1,
            seq_len, QWEN3_VISION_HEAD_DIM,
            seq_len, QWEN3_VISION_HEAD_DIM
        );
        
        std::cout << "Error after position_embeddings_sin comparison:" << std::endl;
        print_error_metrics<float, float>(
            sin_emb.data(), position_embeddings_sin_ptr,
            1,
            seq_len, QWEN3_VISION_HEAD_DIM,
            seq_len, QWEN3_VISION_HEAD_DIM
        );

    }


    int deepstack_hidden_size = QWEN3_VISION_HIDDEN_SIZE * (QWEN3_SPATIAL_MERGE_SIZE*QWEN3_SPATIAL_MERGE_SIZE);
    int deepstack_seq_len = (seq_len*QWEN3_VISION_HIDDEN_SIZE) / (deepstack_hidden_size);
    int deepstack_seq_len_padded = round_up_to_multiple(deepstack_seq_len, pad_requirement_for_MM);

    std::cout << "Deepstack hidden size: " << deepstack_hidden_size << std::endl;
    std::cout << "Deepstack seq len: " << deepstack_seq_len << std::endl;        
    


    buffer<std::bfloat16_t> mm_qkv = app_mm_bfp.create_bo_buffer<std::bfloat16_t>( seq_len_padded*QWEN3_VISION_HIDDEN_SIZE, 3); // A matrix
    buffer<std::bfloat16_t> mm_qkv_weight = app_mm_bfp.create_bo_buffer<std::bfloat16_t>(QWEN3_VISION_HIDDEN_SIZE*(3*QWEN3_VISION_HIDDEN_SIZE), 4); // B matrix
    buffer<std::bfloat16_t> mm_qkv_res = app_mm_bfp.create_bo_buffer<std::bfloat16_t>(seq_len_padded*QWEN3_VISION_HIDDEN_SIZE*3, 5); // A*B matrix result


    buffer<std::bfloat16_t> mm_o = app_mm_bfp.create_bo_buffer<std::bfloat16_t>( seq_len_padded*QWEN3_VISION_HIDDEN_SIZE, 3); // A matrix
    buffer<std::bfloat16_t> mm_o_weight = app_mm_bfp.create_bo_buffer<std::bfloat16_t>(QWEN3_VISION_HIDDEN_SIZE*(QWEN3_VISION_HIDDEN_SIZE), 4); // B matrix
    buffer<std::bfloat16_t> mm_o_res = app_mm_bfp.create_bo_buffer<std::bfloat16_t>(seq_len_padded*QWEN3_VISION_HIDDEN_SIZE, 5); // A*B matrix result

     
    buffer<std::bfloat16_t> mm_mlp_fc1 = app_mm_bfp.create_bo_buffer<std::bfloat16_t>( seq_len_padded*QWEN3_VISION_HIDDEN_SIZE, 3); // A matrix
    buffer<std::bfloat16_t> mm_mlp_fc1_weight = app_mm_bfp.create_bo_buffer<std::bfloat16_t>(QWEN3_VISION_HIDDEN_SIZE*QWEN3_VISION_MLP_INTERMEDIATE_SIZE, 4); // B matrix
    buffer<std::bfloat16_t> mm_mlp_fc1_res = app_mm_bfp.create_bo_buffer<std::bfloat16_t>(seq_len_padded*QWEN3_VISION_MLP_INTERMEDIATE_SIZE, 5); // A*B matrix result

    buffer<std::bfloat16_t> mm_mlp_fc2 = app_mm_bfp.create_bo_buffer<std::bfloat16_t>( seq_len_padded*QWEN3_VISION_MLP_INTERMEDIATE_SIZE, 3); // A matrix
    buffer<std::bfloat16_t> mm_mlp_fc2_weight = app_mm_bfp.create_bo_buffer<std::bfloat16_t>(QWEN3_VISION_MLP_INTERMEDIATE_SIZE*QWEN3_VISION_HIDDEN_SIZE, 4); // B matrix
    buffer<std::bfloat16_t> mm_mlp_fc2_res = app_mm_bfp.create_bo_buffer<std::bfloat16_t>(seq_len_padded*QWEN3_VISION_HIDDEN_SIZE, 5); // A*B matrix result

    buffer<std::bfloat16_t> mm_deepstack_mlp_fc1 = app_mm_bfp.create_bo_buffer<std::bfloat16_t>( deepstack_seq_len_padded*deepstack_hidden_size, 3); // A matrix
    buffer<std::bfloat16_t> mm_deepstack_mlp_fc1_weight = app_mm_bfp.create_bo_buffer<std::bfloat16_t>(deepstack_hidden_size*deepstack_hidden_size, 4); // B matrix
    buffer<std::bfloat16_t> mm_deepstack_mlp_fc1_res = app_mm_bfp.create_bo_buffer<std::bfloat16_t>(deepstack_seq_len_padded*deepstack_hidden_size, 5); // A*B matrix result

    buffer<std::bfloat16_t> mm_deepstack_mlp_fc2 = app_mm_bfp.create_bo_buffer<std::bfloat16_t>( deepstack_seq_len_padded*deepstack_hidden_size, 3); // A matrix
    buffer<std::bfloat16_t> mm_deepstack_mlp_fc2_weight = app_mm_bfp.create_bo_buffer<std::bfloat16_t>(deepstack_hidden_size*QWEN3_DEEPSTACK_OUTPUT_SIZE, 4); // B matrix
    buffer<std::bfloat16_t> mm_deepstack_mlp_fc2_res = app_mm_bfp.create_bo_buffer<std::bfloat16_t>(deepstack_seq_len_padded*QWEN3_DEEPSTACK_OUTPUT_SIZE, 5); // A*B matrix result

    buffer<std::bfloat16_t> attn_o_result = app_attention.create_bo_buffer<std::bfloat16_t>(seq_len_padded *QWEN3_VISION_HIDDEN_SIZE,3);
    buffer<std::bfloat16_t> attn_qkv_buffer = app_attention.create_bo_buffer<std::bfloat16_t>(seq_len_padded *QWEN3_VISION_HIDDEN_SIZE*3, 4);

    std::vector<std::bfloat16_t> residual_attn(hidden_state.size());
    std::vector<std::bfloat16_t> residual_mlp(hidden_state.size());

    std::vector<std::vector<std::bfloat16_t>> deepstack_feature_lists;

    

    int start_layer_idx = 0;
    bool initialized = false;
    for(int layer_idx = start_layer_idx; layer_idx < QWEN3_VISION_NUM_LAYERS; layer_idx++){

        std::cout << "Processing vision layer " << layer_idx << std::endl;


        // load layer_norm1 weights
        std::bfloat16_t* norm_1_weight;
        std::bfloat16_t* norm_1_bias;   
        std::bfloat16_t* norm_2_weight;
        std::bfloat16_t* norm_2_bias;
        std::bfloat16_t* qkv_weight;
        std::bfloat16_t* qkv_bias;
        std::bfloat16_t* o_project_weight;
        std::bfloat16_t* o_project_bias;
        std::bfloat16_t* mlp_fc1_weight;
        std::bfloat16_t* mlp_fc1_bias;
        std::bfloat16_t* mlp_fc2_weight;
        std::bfloat16_t* mlp_fc2_bias;
        {

            safetensors::tensor_t norm_1_weight_tensor_st;
            safetensors::tensor_t norm_1_bias_tensor_st;
            safetensors::tensor_t norm_2_weight_tensor_st;
            safetensors::tensor_t norm_2_bias_tensor_st;
            safetensors::tensor_t qkv_weight_tensor_st;
            safetensors::tensor_t qkv_bias_tensor_st;
            safetensors::tensor_t o_project_weight_tensor_st;
            safetensors::tensor_t o_project_bias_tensor_st;
            safetensors::tensor_t mlp_fc1_weight_tensor_st;
            safetensors::tensor_t mlp_fc1_bias_tensor_st;
            safetensors::tensor_t mlp_fc2_weight_tensor_st;
            safetensors::tensor_t mlp_fc2_bias_tensor_st;
            
            retrieveDataPtr<std::bfloat16_t>(
                "model.visual.blocks." + std::to_string(layer_idx) + ".norm1.weight",
                vision_weight_st, vision_weight_st_ptr,
                vision_weight_name_to_tensor_idx,
                norm_1_weight_tensor_st, &norm_1_weight
            );

            retrieveDataPtr<std::bfloat16_t>(
                "model.visual.blocks." + std::to_string(layer_idx) + ".norm1.bias",
                vision_weight_st, vision_weight_st_ptr,
                vision_weight_name_to_tensor_idx,
                norm_1_bias_tensor_st, &norm_1_bias
            );
            retrieveDataPtr<std::bfloat16_t>(
                "model.visual.blocks." + std::to_string(layer_idx) + ".norm2.weight",
                vision_weight_st, vision_weight_st_ptr,
                vision_weight_name_to_tensor_idx,
                norm_2_weight_tensor_st, &norm_2_weight
            );
            retrieveDataPtr<std::bfloat16_t>(
                "model.visual.blocks." + std::to_string(layer_idx) + ".norm2.bias",
                vision_weight_st, vision_weight_st_ptr,
                vision_weight_name_to_tensor_idx,
                norm_2_bias_tensor_st, &norm_2_bias
            );

            retrieveDataPtr<std::bfloat16_t>(
                "model.visual.blocks." + std::to_string(layer_idx) + ".attn.qkv.weight",
                vision_weight_st, vision_weight_st_ptr,
                vision_weight_name_to_tensor_idx,
                qkv_weight_tensor_st, &qkv_weight
            );

            retrieveDataPtr<std::bfloat16_t>(
                "model.visual.blocks." + std::to_string(layer_idx) + ".attn.qkv.bias",
                vision_weight_st, vision_weight_st_ptr,
                vision_weight_name_to_tensor_idx,
                qkv_bias_tensor_st, &qkv_bias
            );

            retrieveDataPtr<std::bfloat16_t>(
                "model.visual.blocks." + std::to_string(layer_idx) + ".attn.proj.weight",
                vision_weight_st, vision_weight_st_ptr,
                vision_weight_name_to_tensor_idx,
                o_project_weight_tensor_st, &o_project_weight
            );
            retrieveDataPtr<std::bfloat16_t>(
                "model.visual.blocks." + std::to_string(layer_idx) + ".attn.proj.bias",
                vision_weight_st, vision_weight_st_ptr,
                vision_weight_name_to_tensor_idx,
                o_project_bias_tensor_st, &o_project_bias
            );
            retrieveDataPtr<std::bfloat16_t>(
                "model.visual.blocks." + std::to_string(layer_idx) + ".mlp.linear_fc1.weight",
                vision_weight_st, vision_weight_st_ptr,
                vision_weight_name_to_tensor_idx,
                mlp_fc1_weight_tensor_st, &mlp_fc1_weight
            );
            retrieveDataPtr<std::bfloat16_t>(
                "model.visual.blocks." + std::to_string(layer_idx) + ".mlp.linear_fc1.bias",
                vision_weight_st, vision_weight_st_ptr,
                vision_weight_name_to_tensor_idx,
                mlp_fc1_bias_tensor_st, &mlp_fc1_bias
            );
            retrieveDataPtr<std::bfloat16_t>(
                "model.visual.blocks." + std::to_string(layer_idx) + ".mlp.linear_fc2.weight",
                vision_weight_st, vision_weight_st_ptr,
                vision_weight_name_to_tensor_idx,
                mlp_fc2_weight_tensor_st, &mlp_fc2_weight
            );
            retrieveDataPtr<std::bfloat16_t>(
                "model.visual.blocks." + std::to_string(layer_idx) + ".mlp.linear_fc2.bias",
                vision_weight_st, vision_weight_st_ptr,
                vision_weight_name_to_tensor_idx,
                mlp_fc2_bias_tensor_st, &mlp_fc2_bias
            );
        }



        //NOTE: debug, delete later
        if(start_layer_idx != 0 && !initialized){
            std::cout << "****NOTE:Using the reference hidden states for debugging purpose.****" << std::endl;
            //override vision_block_input_hidden_states_{layer_idx} with hidden_state
            safetensors::tensor_t vision_block_input_hidden_states_tensor_st;
            std::bfloat16_t* vision_block_input_hidden_states_ptr;
            retrieveDataPtr<std::bfloat16_t>(
                "vision_block_input_" + std::to_string(layer_idx),
                visual_tensor_step_0_st, visual_tensor_step_0_st_ptr,
                visual_tensor_step_0_name_to_tensor_idx,
                vision_block_input_hidden_states_tensor_st, &vision_block_input_hidden_states_ptr
            );
            // std::memcpy(
            //     hidden_state.data(),
            //     vision_block_input_hidden_states_ptr,
            //     sizeof(std::bfloat16_t) * hidden_state.size()
            // );
            for(int i = 0; i < hidden_state.size(); i++){
                hidden_state[i] = (vision_block_input_hidden_states_ptr[i]);
            }
            initialized = true;
        }


        memcpy(
            residual_attn.data(),
            hidden_state.data(),
            sizeof(std::bfloat16_t) * seq_len * QWEN3_VISION_HIDDEN_SIZE
        );
       // first do the norm_1 - output to mm_qkv buffer to avoid in-place corruption
        for(int s = 0; s < seq_len; s++){
            layernorm_high_precision(
                QWEN3_VISION_HIDDEN_SIZE,
                hidden_state.data() + s * QWEN3_VISION_HIDDEN_SIZE,
                norm_1_weight,
                norm_1_bias,
                QWEN3_VISION_LAYER_NORM_EPSILON,
                mm_qkv.data() + s * QWEN3_VISION_HIDDEN_SIZE  // Use separate output buffer!
            );
        }

        {
            // compare with reference
            std::bfloat16_t* after_norm_1_ptr;
            safetensors::tensor_t after_norm_1_tensor_st;
            retrieveDataPtr<std::bfloat16_t>(
                "vision_block_normed_1_" + std::to_string(layer_idx),
                visual_tensor_step_0_st, visual_tensor_step_0_st_ptr,
                visual_tensor_step_0_name_to_tensor_idx,
                after_norm_1_tensor_st, &after_norm_1_ptr
            );
            std::cout << "Error after norm1 layer " << layer_idx << " comparison:" << std::endl;
            print_error_metrics<std::bfloat16_t, std::bfloat16_t>(
                mm_qkv.data(), after_norm_1_ptr,  // Compare mm_qkv buffer which has norm output
                1,
                seq_len, QWEN3_VISION_HIDDEN_SIZE,
                seq_len_padded, QWEN3_VISION_HIDDEN_SIZE
            );
        }


        // treat weight as col-major and do a mm on it?

        generate_mm_sequence<std::bfloat16_t, std::bfloat16_t>(*app_mm_bfp.instr_seq, 
                seq_len_padded, QWEN3_VISION_HIDDEN_SIZE,    3*QWEN3_VISION_HIDDEN_SIZE, 
                64,512,128,
                8,8,4,
                rtp_address, rtp_sync_lock_id, 
                4,8,
                0,0,0,        
                IS_B_ROW_MAJOR, ENABLE_AXI4, false, // set to false for all time
                "origin_dimension.txt"
        );

        // mm_qkv already contains the normalized output from norm1 - don't overwrite it!
        memcpy(mm_qkv_weight.data(), qkv_weight, sizeof(std::bfloat16_t)* QWEN3_VISION_HIDDEN_SIZE*(3*QWEN3_VISION_HIDDEN_SIZE));
        // call the mm
        mm_qkv.sync_to_device();
        mm_qkv_weight.sync_to_device();
        time_utils::time_point start = time_utils::now();
        app_mm_bfp(mm_qkv, mm_qkv_weight, mm_qkv_res);
        time_utils::time_point stop = time_utils::now();    
        mm_qkv_res.sync_from_device(); 

        // perform the add bias of q,k,v bias - ONLY process seq_len, not seq_len_padded!
        for(int l = 0;  l < seq_len; l++){
            simd_add(
                mm_qkv_res.data() + l * (3*QWEN3_VISION_HIDDEN_SIZE),
                qkv_bias,
                mm_qkv_res.data() + l * (3*QWEN3_VISION_HIDDEN_SIZE),
                3*QWEN3_VISION_HIDDEN_SIZE
            );
        }
        MSG_BOX_LINE(60, "NPU time raw: " << stop-start << " us");

        {
            // compare the mm_qkv_res result with reference
            std::bfloat16_t* after_qkv_mm_ptr;
            safetensors::tensor_t after_qkv_mm_tensor_st;
            retrieveDataPtr<std::bfloat16_t>(
                "vision_attention_qkv_mm_with_bias_" + std::to_string(layer_idx),
                visual_tensor_step_0_st, visual_tensor_step_0_st_ptr,
                visual_tensor_step_0_name_to_tensor_idx,
                after_qkv_mm_tensor_st, &after_qkv_mm_ptr
            );
            std::cout << "Error after qkv mm layer " << layer_idx << " comparison:" << std::endl;
            print_error_metrics<std::bfloat16_t, std::bfloat16_t>(
                mm_qkv_res.data(), after_qkv_mm_ptr,
                1,
                seq_len, 3*QWEN3_VISION_HIDDEN_SIZE,
                seq_len_padded, 3*QWEN3_VISION_HIDDEN_SIZE
            );
        }


        // now, apply rope to q, k
        apply_rotary_pos_emb_vision_inplace(
            mm_qkv_res.data(), 
            cos_emb.data(),
            sin_emb.data(),
            seq_len,
            seq_len_padded,
            QWEN3_VISION_HIDDEN_SIZE,
            QWEN3_VISION_NUM_HEADS
        );

        {
            // compare the error matrix
            std::bfloat16_t* vision_attention_k_rotary_ptr;
            std::bfloat16_t* vision_attention_q_rotary_ptr;
            safetensors::tensor_t vision_attention_k_rotary_tensor_st;
            safetensors::tensor_t vision_attention_q_rotary_tensor_st;

            retrieveDataPtr<std::bfloat16_t>(
                "vision_attention_k_rotary_" + std::to_string(layer_idx),
                visual_tensor_step_0_st, visual_tensor_step_0_st_ptr,
                visual_tensor_step_0_name_to_tensor_idx,
                vision_attention_k_rotary_tensor_st, &vision_attention_k_rotary_ptr
            );
            retrieveDataPtr<std::bfloat16_t>(
                "vision_attention_q_rotary_" + std::to_string(layer_idx),
                visual_tensor_step_0_st, visual_tensor_step_0_st_ptr,
                visual_tensor_step_0_name_to_tensor_idx,
                vision_attention_q_rotary_tensor_st, &vision_attention_q_rotary_ptr
            );


            std::cout << "Error after apply_rotary_pos_emb_vision_inplace q comparison layer " << layer_idx << ":" << std::endl;


            print_error_metrics<std::bfloat16_t, std::bfloat16_t>(
                mm_qkv_res.data(), vision_attention_q_rotary_ptr,
                1,
                seq_len, QWEN3_VISION_HIDDEN_SIZE,
                seq_len_padded, QWEN3_VISION_HIDDEN_SIZE*3
            );
            print_error_metrics<std::bfloat16_t, std::bfloat16_t>(
                mm_qkv_res.data() + QWEN3_VISION_HIDDEN_SIZE, vision_attention_k_rotary_ptr,
                1,
                seq_len, QWEN3_VISION_HIDDEN_SIZE,
                seq_len_padded, QWEN3_VISION_HIDDEN_SIZE*3
            );            
        }   

        // first, copy to attn_qkv
        memcpy(attn_qkv_buffer.data(), mm_qkv_res.data(), sizeof(std::bfloat16_t) * seq_len_padded *QWEN3_VISION_HIDDEN_SIZE*3 );
        int cur_seq_len = 0;
        for(int b = 0; b < image_grid_thw.size(); b++){

            int start_seq_len = cur_seq_len;
            int end_seq_len = 1;
            for(int v: image_grid_thw[b]){
                end_seq_len *= v;
               
            }
            std::cout << "start_seq_len" << start_seq_len <<std::endl;
             std::cout << "end_seq_len updated to " << end_seq_len << std::endl;

            // eager_attention_forward_vision(
            //     mm_qkv_res.data() + start_seq_len * (3*QWEN3_VISION_HIDDEN_SIZE),
            //     end_seq_len, 
            //     round_up_to_multiple(end_seq_len, 32),
            //     QWEN3_VISION_HIDDEN_SIZE,
            //     QWEN3_VISION_NUM_HEADS,
            //     1/(float)std::sqrt((float)(QWEN3_VISION_HEAD_DIM)),
            //     mm_o.data() + start_seq_len * QWEN3_VISION_HIDDEN_SIZE,
            //     0.0f
            // );
            gen_mha_engine_seq(
                app_attention.instr_seq, round_up_to_multiple(end_seq_len, pad_requirement_for_attention),
                end_seq_len,
                start_seq_len * (3*QWEN3_VISION_HIDDEN_SIZE), //q,k,v offser
                start_seq_len* QWEN3_VISION_HIDDEN_SIZE// offset

            );
            attn_qkv_buffer.sync_to_device();
            attn_o_result.sync_to_device();
            app_attention(attn_o_result, attn_qkv_buffer);
            attn_o_result.sync_from_device();

            cur_seq_len += end_seq_len;
        }
        //now, memcpy back to mm_o_data
        memcpy(mm_o.data(), attn_o_result.data(), sizeof(std::bfloat16_t) *seq_len*QWEN3_VISION_HIDDEN_SIZE);

        {
            // compare with reference (RAW attention output, before projection)
            std::bfloat16_t* after_attention_output_ptr;
            safetensors::tensor_t after_attention_output_tensor_st;
            retrieveDataPtr<std::bfloat16_t>(
                "vision_attention_output" + std::to_string(layer_idx),  // NOTE: no underscore before layer_idx!
                visual_tensor_step_0_st, visual_tensor_step_0_st_ptr,
                visual_tensor_step_0_name_to_tensor_idx,
                after_attention_output_tensor_st, &after_attention_output_ptr
            );
            std::cout << "Error after attention output layer " << layer_idx << " comparison:" << std::endl;
            print_error_metrics<std::bfloat16_t, std::bfloat16_t>(
                mm_o.data(), after_attention_output_ptr,
                1,
                seq_len, QWEN3_VISION_HIDDEN_SIZE,
                seq_len_padded, QWEN3_VISION_HIDDEN_SIZE
            );
        }


        // now does the end projection
        memcpy(mm_o_weight.data(), o_project_weight, sizeof(std::bfloat16_t)* QWEN3_VISION_HIDDEN_SIZE*(QWEN3_VISION_HIDDEN_SIZE));
        generate_mm_sequence<std::bfloat16_t, std::bfloat16_t>(*app_mm_bfp.instr_seq, 
                seq_len_padded, QWEN3_VISION_HIDDEN_SIZE,  QWEN3_VISION_HIDDEN_SIZE, 
                64,512,128,
                8,8,4,
                rtp_address, rtp_sync_lock_id, 
                4,8,
                0,0,0,        
                IS_B_ROW_MAJOR, ENABLE_AXI4, false, // set to false for all time
                "origin_dimension.txt"
        );

        mm_o.sync_to_device();
        mm_o_weight.sync_to_device();
        time_utils::time_point start_o = time_utils::now();
        app_mm_bfp(mm_o, mm_o_weight, mm_o_res);
        time_utils::time_point stop_o = time_utils::now();    
        mm_o_res.sync_from_device();
        // add the bias - ONLY process seq_len, not seq_len_padded!
        for(int l = 0;  l < seq_len; l++){
            simd_add(
                mm_o_res.data() + l * (QWEN3_VISION_HIDDEN_SIZE),
                o_project_bias,
                mm_o_res.data() + l * (QWEN3_VISION_HIDDEN_SIZE),
                QWEN3_VISION_HIDDEN_SIZE
            );
        }

        // print out the time
        MSG_BOX_LINE(60, "NPU time o projection: " << stop_o-start_o << " us");

        {
            // compare mm_o_res with reference
            std::bfloat16_t* after_o_project_ptr;
            safetensors::tensor_t after_o_project_tensor_st;
            retrieveDataPtr<std::bfloat16_t>(
                "vision_attention_output_proj_" + std::to_string(layer_idx),
                visual_tensor_step_0_st, visual_tensor_step_0_st_ptr,
                visual_tensor_step_0_name_to_tensor_idx,
                after_o_project_tensor_st, &after_o_project_ptr
            );
            std::cout << "Error after o projection layer " << layer_idx << " comparison:" << std::endl;
            print_error_metrics<std::bfloat16_t, std::bfloat16_t>(
                mm_o_res.data(), after_o_project_ptr,
                1,
                seq_len, QWEN3_VISION_HIDDEN_SIZE,
                seq_len_padded, QWEN3_VISION_HIDDEN_SIZE
            );
        }


        // now, update the hidden_state with residual
        simd_add(
            mm_o_res.data(),
            residual_attn.data(),
            hidden_state.data(),
            seq_len * QWEN3_VISION_HIDDEN_SIZE
        );
        {
            // compare with reference
            std::bfloat16_t* after_residual_add_ptr;
            safetensors::tensor_t after_residual_add_tensor_st;
            retrieveDataPtr<std::bfloat16_t>(
                "vision_block_post_attn_" + std::to_string(layer_idx),
                visual_tensor_step_0_st, visual_tensor_step_0_st_ptr,
                visual_tensor_step_0_name_to_tensor_idx,
                after_residual_add_tensor_st, &after_residual_add_ptr
            );
            std::cout << "Error after residual add layer " << layer_idx << " comparison:" << std::endl;
            print_error_metrics<std::bfloat16_t, std::bfloat16_t>(
                hidden_state.data(), after_residual_add_ptr,
                1,
                seq_len, QWEN3_VISION_HIDDEN_SIZE,
                seq_len_padded, QWEN3_VISION_HIDDEN_SIZE
            );  
        }



        // copy to residual_mlp
        memcpy(
            residual_mlp.data(),
            hidden_state.data(),
            sizeof(std::bfloat16_t) * seq_len * QWEN3_VISION_HIDDEN_SIZE
        );
        // apply norm2 on hidden_state
        for(int s = 0; s < seq_len; s++){
            layernorm_high_precision(
                QWEN3_VISION_HIDDEN_SIZE,
                hidden_state.data() + s * QWEN3_VISION_HIDDEN_SIZE,
                norm_2_weight,
                norm_2_bias,
                QWEN3_VISION_LAYER_NORM_EPSILON,
                mm_mlp_fc1.data() + s * QWEN3_VISION_HIDDEN_SIZE
            );
        }
        {
            // compare with rerference
            std::bfloat16_t* after_norm_2_ptr;
            safetensors::tensor_t after_norm_2_tensor_st;
            retrieveDataPtr<std::bfloat16_t>(
                "vision_block_normed_2_" + std::to_string(layer_idx),
                visual_tensor_step_0_st, visual_tensor_step_0_st_ptr,
                visual_tensor_step_0_name_to_tensor_idx,
                after_norm_2_tensor_st, &after_norm_2_ptr
            );
            std::cout << "Error after norm2 layer " << layer_idx << " comparison:" << std::endl;
            print_error_metrics<std::bfloat16_t, std::bfloat16_t>(
                mm_mlp_fc1.data(), after_norm_2_ptr,
                1,
                seq_len, QWEN3_VISION_HIDDEN_SIZE,
                seq_len_padded, QWEN3_VISION_HIDDEN_SIZE
            );
        }


        // now, do the mlp
        memcpy(mm_mlp_fc1_weight.data(), mlp_fc1_weight, sizeof(std::bfloat16_t)* QWEN3_VISION_HIDDEN_SIZE*QWEN3_VISION_MLP_INTERMEDIATE_SIZE);
        generate_mm_sequence<std::bfloat16_t, std::bfloat16_t>(*app_mm_bfp.instr_seq, 
                seq_len_padded, QWEN3_VISION_HIDDEN_SIZE,  QWEN3_VISION_MLP_INTERMEDIATE_SIZE, 
                64,512,128,
                8,8,4,
                rtp_address, rtp_sync_lock_id, 
                4,8,
                0,0,0,        
                IS_B_ROW_MAJOR, ENABLE_AXI4, false, // set to false for all time
                "origin_dimension.txt"
        );
        mm_mlp_fc1.sync_to_device();
        mm_mlp_fc1_weight.sync_to_device();
        time_utils::time_point start_mlp1 = time_utils::now();
        app_mm_bfp(mm_mlp_fc1, mm_mlp_fc1_weight, mm_mlp_fc1_res);
        time_utils::time_point stop_mlp1 = time_utils::now();    
        mm_mlp_fc1_res.sync_from_device();
        // print time
        MSG_BOX_LINE(60, "NPU time mlp fc1: " << stop_mlp1-start_mlp1 << " us");
        // add bias - ONLY process seq_len, not seq_len_padded!
        for(int l = 0;  l < seq_len; l++){
            // fc1_bias_with_gelu_scalar_ref(
            //     mm_mlp_fc1_res.data() + l * (QWEN3_VISION_MLP_INTERMEDIATE_SIZE),
            //     mlp_fc1_bias,
            //     mm_mlp_fc2.data() + l * (QWEN3_VISION_MLP_INTERMEDIATE_SIZE),
            //     QWEN3_VISION_MLP_INTERMEDIATE_SIZE
            // );
            simd_add(
                mm_mlp_fc1_res.data() + l * (QWEN3_VISION_MLP_INTERMEDIATE_SIZE),
                mlp_fc1_bias,
                mm_mlp_fc1_res.data() + l * (QWEN3_VISION_MLP_INTERMEDIATE_SIZE),
                QWEN3_VISION_MLP_INTERMEDIATE_SIZE
            );
        }
        {
            // compare with reference
            std::bfloat16_t* after_mlp_fc1_ptr;
            safetensors::tensor_t after_mlp_fc1_tensor_st;
            retrieveDataPtr<std::bfloat16_t>(
                "vision_mlp_linear_fc1_output_" + std::to_string(layer_idx),
                visual_tensor_step_0_st, visual_tensor_step_0_st_ptr,
                visual_tensor_step_0_name_to_tensor_idx,
                after_mlp_fc1_tensor_st, &after_mlp_fc1_ptr
            );
            std::cout << "Error after mlp fc1 layer no gelu " << layer_idx << " comparison:" << std::endl;
            print_error_metrics<std::bfloat16_t, std::bfloat16_t>(
                mm_mlp_fc1_res.data(), after_mlp_fc1_ptr,
                1,
                seq_len, QWEN3_VISION_MLP_INTERMEDIATE_SIZE,
                seq_len_padded, QWEN3_VISION_MLP_INTERMEDIATE_SIZE
            );
        }

        // gelu on it
        gelu_bfloat16_ref(
            mm_mlp_fc1_res.data(),
            mm_mlp_fc2.data(),
            seq_len * QWEN3_VISION_MLP_INTERMEDIATE_SIZE
        );
        {
            // compare with reference
            std::bfloat16_t* after_mlp_fc1_gelu_ptr;
            safetensors::tensor_t after_mlp_fc1_gelu_tensor_st;
            retrieveDataPtr<std::bfloat16_t>(
                "vision_mlp_activated_output_" + std::to_string(layer_idx),
                visual_tensor_step_0_st, visual_tensor_step_0_st_ptr,
                visual_tensor_step_0_name_to_tensor_idx,
                after_mlp_fc1_gelu_tensor_st, &after_mlp_fc1_gelu_ptr
            );
            std::cout << "Error after mlp fc1 gelu layer " << layer_idx << " comparison:" << std::endl;
            print_error_metrics<std::bfloat16_t, std::bfloat16_t>(
                mm_mlp_fc2.data(), after_mlp_fc1_gelu_ptr,
                1,
                seq_len, QWEN3_VISION_MLP_INTERMEDIATE_SIZE,
                seq_len_padded, QWEN3_VISION_MLP_INTERMEDIATE_SIZE
            );
        }


        //fc2
        memcpy(mm_mlp_fc2_weight.data(), mlp_fc2_weight, sizeof(std::bfloat16_t)* QWEN3_VISION_MLP_INTERMEDIATE_SIZE*QWEN3_VISION_HIDDEN_SIZE);
        generate_mm_sequence<std::bfloat16_t, std::bfloat16_t>(*app_mm_bfp.instr_seq, 
                seq_len_padded,  QWEN3_VISION_MLP_INTERMEDIATE_SIZE,  QWEN3_VISION_HIDDEN_SIZE,
                64,512,128,
                8,8,4,
                rtp_address, rtp_sync_lock_id, 
                4,8,
                0,0,0,        
                IS_B_ROW_MAJOR, ENABLE_AXI4, false, // set to false for all time
                "origin_dimension.txt"
        );
        mm_mlp_fc2.sync_to_device();
        mm_mlp_fc2_weight.sync_to_device();
        time_utils::time_point start_mlp2 = time_utils::now();
        
        app_mm_bfp(mm_mlp_fc2, mm_mlp_fc2_weight, mm_mlp_fc2_res);


        time_utils::time_point stop_mlp2 = time_utils::now();    
        mm_mlp_fc2_res.sync_from_device();
        // add bias
        for(int l = 0;  l < seq_len; l++){
            simd_add(
                mm_mlp_fc2_res.data() + l * (QWEN3_VISION_HIDDEN_SIZE),
                mlp_fc2_bias,
                mm_mlp_fc2_res.data() + l * (QWEN3_VISION_HIDDEN_SIZE),
                QWEN3_VISION_HIDDEN_SIZE
            );
        }
        {
            // compare with reference
            std::bfloat16_t* after_mlp_fc2_ptr;
            safetensors::tensor_t after_mlp_fc2_tensor_st;
            retrieveDataPtr<std::bfloat16_t>(
                "vision_mlp_final_output_" + std::to_string(layer_idx),
                visual_tensor_step_0_st, visual_tensor_step_0_st_ptr,
                visual_tensor_step_0_name_to_tensor_idx,
                after_mlp_fc2_tensor_st, &after_mlp_fc2_ptr
            );
            std::cout << "Error after mlp fc2 layer " << layer_idx << " comparison:" << std::endl;
            print_error_metrics<std::bfloat16_t, std::bfloat16_t>(
                mm_mlp_fc2_res.data(), after_mlp_fc2_ptr,
                1,
                seq_len, QWEN3_VISION_HIDDEN_SIZE,
                seq_len_padded, QWEN3_VISION_HIDDEN_SIZE
            );
        }

        // add to hidden_state with residual
        simd_add(
            mm_mlp_fc2_res.data(),
            residual_mlp.data(),
            hidden_state.data(),
            seq_len * QWEN3_VISION_HIDDEN_SIZE
        );
        {
            // compare with reference
            std::bfloat16_t* after_mlp_residual_add_ptr;
            safetensors::tensor_t after_mlp_residual_add_tensor_st;
            retrieveDataPtr<std::bfloat16_t>(
                "vision_block_post_mlp_" + std::to_string(layer_idx),
                visual_tensor_step_0_st, visual_tensor_step_0_st_ptr,
                visual_tensor_step_0_name_to_tensor_idx,
                after_mlp_residual_add_tensor_st, &after_mlp_residual_add_ptr
            );
            std::cout << "Error after mlp residual add layer " << layer_idx << " comparison:" << std::endl;
            print_error_metrics<std::bfloat16_t, std::bfloat16_t>(
                hidden_state.data(), after_mlp_residual_add_ptr,
                1,
                seq_len, QWEN3_VISION_HIDDEN_SIZE,
                seq_len_padded, QWEN3_VISION_HIDDEN_SIZE
            );
        }




        if(layer_idx  == 5 || layer_idx ==11 || layer_idx == 17){

            //load the weights for this
            std::bfloat16_t* deepstack_norm_weight;
            std::bfloat16_t* deepstack_norm_bias;
            std::bfloat16_t* deepstack_fc1_weight;
            std::bfloat16_t* deepstack_fc1_bias;
            std::bfloat16_t* deepstack_fc2_weight;
            std::bfloat16_t* deepstack_fc2_bias;
            int deep_stack_indx = deepstack_feature_lists.size();
            {

                
                safetensors::tensor_t deepstack_norm_weight_tensor_st;
                safetensors::tensor_t deepstack_norm_bias_tensor_st;
                safetensors::tensor_t deepstack_fc1_weight_tensor_st;
                safetensors::tensor_t deepstack_fc1_bias_tensor_st;
                safetensors::tensor_t deepstack_fc2_weight_tensor_st;
                safetensors::tensor_t deepstack_fc2_bias_tensor_st;

                retrieveDataPtr<std::bfloat16_t>(
                    "model.visual.deepstack_merger_list." + std::to_string(deep_stack_indx) + ".norm.weight",
                    vision_weight_st, vision_weight_st_ptr,
                    vision_weight_name_to_tensor_idx,
                    deepstack_norm_weight_tensor_st, &deepstack_norm_weight
                );

                retrieveDataPtr<std::bfloat16_t>(
                    "model.visual.deepstack_merger_list." + std::to_string(deep_stack_indx) + ".norm.bias",
                    vision_weight_st, vision_weight_st_ptr,
                    vision_weight_name_to_tensor_idx,
                    deepstack_norm_bias_tensor_st, &deepstack_norm_bias
                );

                retrieveDataPtr<std::bfloat16_t>(
                    "model.visual.deepstack_merger_list." + std::to_string(deep_stack_indx) + ".linear_fc1.weight",
                    vision_weight_st, vision_weight_st_ptr,
                    vision_weight_name_to_tensor_idx,
                    deepstack_fc1_weight_tensor_st, &deepstack_fc1_weight
                );

                retrieveDataPtr<std::bfloat16_t>(
                    "model.visual.deepstack_merger_list." + std::to_string(deep_stack_indx) + ".linear_fc1.bias",
                    vision_weight_st, vision_weight_st_ptr,
                    vision_weight_name_to_tensor_idx,
                    deepstack_fc1_bias_tensor_st, &deepstack_fc1_bias
                );

                retrieveDataPtr<std::bfloat16_t>(
                    "model.visual.deepstack_merger_list." + std::to_string(deep_stack_indx) + ".linear_fc2.weight",
                    vision_weight_st, vision_weight_st_ptr,
                    vision_weight_name_to_tensor_idx,
                    deepstack_fc2_weight_tensor_st, &deepstack_fc2_weight
                );

                retrieveDataPtr<std::bfloat16_t>(
                    "model.visual.deepstack_merger_list." + std::to_string(deep_stack_indx) + ".linear_fc2.bias",
                    vision_weight_st, vision_weight_st_ptr,
                    vision_weight_name_to_tensor_idx,
                    deepstack_fc2_bias_tensor_st, &deepstack_fc2_bias
                );
            }

            //first do the layernorm


            for(int s = 0; s < deepstack_seq_len; s++){
                layernorm_high_precision(
                    deepstack_hidden_size,
                    hidden_state.data() + s * deepstack_hidden_size,
                    deepstack_norm_weight,
                    deepstack_norm_bias,
                    QWEN3_VISION_LAYER_NORM_EPSILON,
                    mm_deepstack_mlp_fc1.data() + s * deepstack_hidden_size
                );
            }

            // fc1
            memcpy(mm_deepstack_mlp_fc1_weight.data(), deepstack_fc1_weight, sizeof(std::bfloat16_t)* deepstack_hidden_size*deepstack_hidden_size);
            generate_mm_sequence<std::bfloat16_t, std::bfloat16_t>(*app_mm_bfp.instr_seq, 
                    deepstack_seq_len_padded, deepstack_hidden_size,  deepstack_hidden_size,
                    64,512,128,
                    8,8,4,
                    rtp_address, rtp_sync_lock_id, 
                    4,8,
                    0,0,0,        
                    IS_B_ROW_MAJOR, ENABLE_AXI4, false, // set to false for all time
                    "origin_dimension.txt"
            );
            mm_deepstack_mlp_fc1.sync_to_device();
            mm_deepstack_mlp_fc1_weight.sync_to_device();
            time_utils::time_point start_deepstack_mlp1 = time_utils::now();
            app_mm_bfp(mm_deepstack_mlp_fc1, mm_deepstack_mlp_fc1_weight, mm_deepstack_mlp_fc1_res);
            time_utils::time_point stop_deepstack_mlp1 = time_utils::now();    
            mm_deepstack_mlp_fc1_res.sync_from_device();
            // add bias - ONLY process deepstack_seq_len, not deepstack_seq_len_padded!
            for(int l = 0;  l < deepstack_seq_len; l++){
                simd_add(
                    mm_deepstack_mlp_fc1_res.data() + l * (deepstack_hidden_size),
                    deepstack_fc1_bias,
                    mm_deepstack_mlp_fc1_res.data() + l * (deepstack_hidden_size),
                    deepstack_hidden_size
                );
            }
            // gelu
            gelu_bfloat16_ref(
                mm_deepstack_mlp_fc1_res.data(),
                mm_deepstack_mlp_fc2.data(),
                deepstack_seq_len * deepstack_hidden_size
            );
            // fc2
            memcpy(mm_deepstack_mlp_fc2_weight.data(), deepstack_fc2_weight, sizeof(std::bfloat16_t)* deepstack_hidden_size*QWEN3_DEEPSTACK_OUTPUT_SIZE);
            generate_mm_sequence<std::bfloat16_t, std::bfloat16_t>(*app_mm_bfp.instr_seq, 
                    deepstack_seq_len_padded, deepstack_hidden_size,  QWEN3_DEEPSTACK_OUTPUT_SIZE,
                    64,512,128,
                    8,8,4,
                    rtp_address, rtp_sync_lock_id, 
                    4,8,
                    0,0,0,        
                    IS_B_ROW_MAJOR, ENABLE_AXI4, false, // set to false for all time
                    "origin_dimension.txt"
            );
            mm_deepstack_mlp_fc2.sync_to_device();
            mm_deepstack_mlp_fc2_weight.sync_to_device();
            time_utils::time_point start_deepstack_mlp2 = time_utils::now();
            app_mm_bfp(mm_deepstack_mlp_fc2, mm_deepstack_mlp_fc2_weight, mm_deepstack_mlp_fc2_res);
            time_utils::time_point stop_deepstack_mlp2 = time_utils::now();    
            mm_deepstack_mlp_fc2_res.sync_from_device();
            
                
            std::vector<std::bfloat16_t> deepstack_hidden_vector(deepstack_seq_len_padded*QWEN3_DEEPSTACK_OUTPUT_SIZE ); 
            
            // add bias
            for(int l = 0;  l < deepstack_seq_len; l++){
                simd_add(
                    mm_deepstack_mlp_fc2_res.data() + l * (QWEN3_DEEPSTACK_OUTPUT_SIZE),
                    deepstack_fc2_bias,
                    deepstack_hidden_vector.data() + l * (QWEN3_DEEPSTACK_OUTPUT_SIZE),
                    QWEN3_DEEPSTACK_OUTPUT_SIZE
                );
            }
            // push to the deepstack_feature_lists
            deepstack_feature_lists.push_back(deepstack_hidden_vector);
            {
                // compare with the reference
                std::bfloat16_t* deepstack_output_ptr_ref;
                safetensors::tensor_t deepstack_output_tensor_st_ref;
                retrieveDataPtr<std::bfloat16_t>(
                    "deepstack_feature_" + std::to_string(layer_idx),
                    visual_tensor_step_0_st, visual_tensor_step_0_st_ptr,
                    visual_tensor_step_0_name_to_tensor_idx,
                    deepstack_output_tensor_st_ref, &deepstack_output_ptr_ref
                );
                std::cout << "Error after deepstack block " << deep_stack_indx << " comparison:" << std::endl;
                print_error_metrics<std::bfloat16_t, std::bfloat16_t>(
                    deepstack_feature_lists.back().data(), deepstack_output_ptr_ref,
                    1,
                    deepstack_seq_len, QWEN3_DEEPSTACK_OUTPUT_SIZE,
                    deepstack_seq_len_padded, QWEN3_DEEPSTACK_OUTPUT_SIZE
                );
            }




        }
    }


    // now, we apply the final patch merger
    std::vector<std::bfloat16_t> final_merged_output(deepstack_seq_len_padded * QWEN3_DEEPSTACK_OUTPUT_SIZE);
    {
        // load the weights 
        std::bfloat16_t* final_visual_merge_norm_weight;
        std::bfloat16_t* final_visual_merge_norm_bias;
        std::bfloat16_t* final_visual_merge_fc1_weight;
        std::bfloat16_t* final_visual_merge_fc1_bias;
        std::bfloat16_t* final_visual_merge_fc2_weight;
        std::bfloat16_t* final_visual_merge_fc2_bias;
        {
            safetensors::tensor_t final_visual_merge_norm_weight_tensor_st;
            safetensors::tensor_t final_visual_merge_norm_bias_tensor_st;
            safetensors::tensor_t final_visual_merge_fc1_weight_tensor_st;
            safetensors::tensor_t final_visual_merge_fc1_bias_tensor_st;
            safetensors::tensor_t final_visual_merge_fc2_weight_tensor_st;
            safetensors::tensor_t final_visual_merge_fc2_bias_tensor_st;

            retrieveDataPtr<std::bfloat16_t>(
                "model.visual.merger.norm.weight",
                vision_weight_st, vision_weight_st_ptr,
                vision_weight_name_to_tensor_idx,
                final_visual_merge_norm_weight_tensor_st, &final_visual_merge_norm_weight
            );
            retrieveDataPtr<std::bfloat16_t>(
                "model.visual.merger.norm.bias",
                vision_weight_st, vision_weight_st_ptr,
                vision_weight_name_to_tensor_idx,
                final_visual_merge_norm_bias_tensor_st, &final_visual_merge_norm_bias
            );
            retrieveDataPtr<std::bfloat16_t>(
                "model.visual.merger.linear_fc1.weight",
                vision_weight_st, vision_weight_st_ptr,
                vision_weight_name_to_tensor_idx,
                final_visual_merge_fc1_weight_tensor_st, &final_visual_merge_fc1_weight
            );
            retrieveDataPtr<std::bfloat16_t>(
                "model.visual.merger.linear_fc1.bias",
                vision_weight_st, vision_weight_st_ptr,
                vision_weight_name_to_tensor_idx,
                final_visual_merge_fc1_bias_tensor_st, &final_visual_merge_fc1_bias
            );
            retrieveDataPtr<std::bfloat16_t>(
                "model.visual.merger.linear_fc2.weight",
                vision_weight_st, vision_weight_st_ptr,
                vision_weight_name_to_tensor_idx,
                final_visual_merge_fc2_weight_tensor_st, &final_visual_merge_fc2_weight
            );
            retrieveDataPtr<std::bfloat16_t>(
                "model.visual.merger.linear_fc2.bias",
                vision_weight_st, vision_weight_st_ptr,
                vision_weight_name_to_tensor_idx,
                final_visual_merge_fc2_bias_tensor_st, &final_visual_merge_fc2_bias
            );
        }


        //first do the layernorm


        for(int s = 0; s < seq_len; s++){
            layernorm_high_precision(
                QWEN3_VISION_HIDDEN_SIZE,
                hidden_state.data() + s * QWEN3_VISION_HIDDEN_SIZE,
                final_visual_merge_norm_weight,
                final_visual_merge_norm_bias,
                QWEN3_VISION_LAYER_NORM_EPSILON,
                mm_deepstack_mlp_fc1.data() + s * QWEN3_VISION_HIDDEN_SIZE
            );
        }

        // fc1
        memcpy(mm_deepstack_mlp_fc1_weight.data(), final_visual_merge_fc1_weight, sizeof(std::bfloat16_t)* deepstack_hidden_size*deepstack_hidden_size);
        generate_mm_sequence<std::bfloat16_t, std::bfloat16_t>(*app_mm_bfp.instr_seq, 
                deepstack_seq_len_padded, deepstack_hidden_size,  deepstack_hidden_size,
                64,512,128,
                8,8,4,
                rtp_address, rtp_sync_lock_id, 
                4,8,
                0,0,0,        
                IS_B_ROW_MAJOR, ENABLE_AXI4, false, // set to false for all time
                "origin_dimension.txt"
        );
        mm_deepstack_mlp_fc1.sync_to_device();
        mm_deepstack_mlp_fc1_weight.sync_to_device();
        time_utils::time_point start_deepstack_mlp1 = time_utils::now();
        app_mm_bfp(mm_deepstack_mlp_fc1, mm_deepstack_mlp_fc1_weight, mm_deepstack_mlp_fc1_res);
        time_utils::time_point stop_deepstack_mlp1 = time_utils::now();    
        mm_deepstack_mlp_fc1_res.sync_from_device();
        // add bias - ONLY process deepstack_seq_len, not deepstack_seq_len_padded!
        for(int l = 0;  l < deepstack_seq_len; l++){
            simd_add(
                mm_deepstack_mlp_fc1_res.data() + l * (deepstack_hidden_size),
                final_visual_merge_fc1_bias,
                mm_deepstack_mlp_fc1_res.data() + l * (deepstack_hidden_size),
                deepstack_hidden_size
            );
        }
        // gelu
        gelu_bfloat16_ref(
            mm_deepstack_mlp_fc1_res.data(),
            mm_deepstack_mlp_fc2.data(),
            deepstack_seq_len * deepstack_hidden_size
        );
        // fc2
        memcpy(mm_deepstack_mlp_fc2_weight.data(), final_visual_merge_fc2_weight, sizeof(std::bfloat16_t)* deepstack_hidden_size*QWEN3_DEEPSTACK_OUTPUT_SIZE);
        generate_mm_sequence<std::bfloat16_t, std::bfloat16_t>(*app_mm_bfp.instr_seq, 
                deepstack_seq_len_padded, deepstack_hidden_size,  QWEN3_DEEPSTACK_OUTPUT_SIZE,
                64,512,128,
                8,8,4,
                rtp_address, rtp_sync_lock_id, 
                4,8,
                0,0,0,        
                IS_B_ROW_MAJOR, ENABLE_AXI4, false, // set to false for all time
                "origin_dimension.txt"
        );
        mm_deepstack_mlp_fc2.sync_to_device();
        mm_deepstack_mlp_fc2_weight.sync_to_device();
        time_utils::time_point start_deepstack_mlp2 = time_utils::now();
        app_mm_bfp(mm_deepstack_mlp_fc2, mm_deepstack_mlp_fc2_weight, mm_deepstack_mlp_fc2_res);
        time_utils::time_point stop_deepstack_mlp2 = time_utils::now();    
        mm_deepstack_mlp_fc2_res.sync_from_device();
        
            
        std::vector<std::bfloat16_t> deepstack_hidden_vector(deepstack_seq_len_padded*QWEN3_DEEPSTACK_OUTPUT_SIZE ); 
        
        // add bias
        for(int l = 0;  l < deepstack_seq_len; l++){
            simd_add(
                mm_deepstack_mlp_fc2_res.data() + l * (QWEN3_DEEPSTACK_OUTPUT_SIZE),
                final_visual_merge_fc2_bias,
                deepstack_hidden_vector.data() + l * (QWEN3_DEEPSTACK_OUTPUT_SIZE),
                QWEN3_DEEPSTACK_OUTPUT_SIZE
            );
        }


        // compare with reference
        {
            std::bfloat16_t* final_merged_output_ptr_ref;
            safetensors::tensor_t final_merged_output_tensor_st_ref;
            retrieveDataPtr<std::bfloat16_t>(
                "final_hidden_states_after_merger",
                visual_tensor_step_0_st, visual_tensor_step_0_st_ptr,
                visual_tensor_step_0_name_to_tensor_idx,
                final_merged_output_tensor_st_ref, &final_merged_output_ptr_ref
            );
            std::cout << "Error after final patch merger comparison:" << std::endl;
            print_error_metrics<std::bfloat16_t, std::bfloat16_t>(
                deepstack_hidden_vector.data(), final_merged_output_ptr_ref,
                1,
                deepstack_seq_len, QWEN3_DEEPSTACK_OUTPUT_SIZE,
                deepstack_seq_len_padded, QWEN3_DEEPSTACK_OUTPUT_SIZE
            );
        }
    }

    return 0;
}
