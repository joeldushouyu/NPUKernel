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
#include "conv2d_cpu.hpp"
#include <iomanip>
#include "error_measure.hpp"

#include "seq_gen.hpp"

#include "mlp_cpu.hpp"
// #if !defined(SAFETENSORS_CPP_NO_IMPLEMENTATION)
// #define SAFETENSORS_CPP_IMPLEMENTATION
// #endif
// #include "safetensors.hh"

#include "safe_tensors_util.hpp"
#include "gemma_util.hpp"
namespace po = boost::program_options;

int round_up_to_multiple(int x, int multiple)
{
    return ((x + multiple - 1) / multiple) * multiple;
}


#include <fstream>
#include <vector>
#include <string>

void save_errors_to_csv(
    const std::vector<float>& l1_error,
    const std::vector<float>& l2_error,
    const std::vector<float>& rms_error,
    const std::vector<float>& cosine_similarity,
    const std::vector<float>& rms_value,
    const std::string& filename = "error_metrics.csv"
) {
    std::ofstream file(filename);
    if (!file.is_open()) {
        std::cerr << "Failed to open file for writing: " << filename << std::endl;
        return;
    }

    // Write header
    file << "L1 Error,L2 Error,RMS Error,Cosine Similarity,RMS Value\n";

    // Determine number of rows based on the shortest vector
    size_t num_rows = std::min({
        l1_error.size(),
        l2_error.size(),
        rms_error.size(),
        cosine_similarity.size(),
        rms_value.size()
    });

    // Write rows
    for (size_t i = 0; i < num_rows; ++i) {
        file << l1_error[i] << ','
             << l2_error[i] << ','
             << rms_error[i] << ','
             << cosine_similarity[i] << ','
             << rms_value[i] << '\n';
    }

    file.close();
    std::cout << "Data saved to " << filename << std::endl;
}

int main(int argc, const char *argv[])
{

    // Fix the seed to ensure reproducibility in CI.
    srand(0);

    npu_manager npu_instance(npu_device::device_npu2);
    GemmaTensorData gemm_data;
    //TODO: those value should be retrieved some where from a config file
    int conv2d_stride = 14;
    int conv2d_padding = 0;
    int conv2d_Cout = 1152;
    int conv2d_K = 14;
    const size_t num_heads = 16;
    const size_t head_dim=72;
    const size_t intermediate_size  = 4304;
    float layernorm_eps = 1e-06f;
    float post_layernorm_eps = 1e-06f;
    float gemma_norm_eps = 1e-6f;
    int final_project_size = 2560;


    int average_pooling_kernel=4;
    int average_pooling_strid=4;
    //NOTE: padding = 0 for average pooling


    //The npu app for it
    npu_app_desc fc1_mm_desc, fc2_mm_desc;
    npu_app_desc fc1_mm_no_emulation, fc2_mm_no_emulation;

    npu_app_desc q_project_mm_desc, k_project_mm_desc, v_project_mm_desc;
    npu_app_desc output_project_mm_desc;

    npu_app_desc q_project_mm_no_emulation, k_project_mm_no_emulation, v_project_mm_no_emulation;
    npu_app_desc output_project_mm_no_emulation;
    
    npu_app_desc flash_attention_desc, flash_attention_no_emulation_desc;

    const std::string mm_bitstream="mm_bf16_accf32_128_512_64_col_float_output_emulation.xclbin";
    const std::string mm_no_emulation = "mm_bf16_accf32_128_512_64_col_float_output.xclbin";
    const std::string flash_attention_bitstream = "attn.xclbin";
    const std::string flash_attention_no_emulation = "attn_no_emu.xclbin";
    fc1_mm_desc.xclbin_name = mm_bitstream;
    fc1_mm_desc.app_name = "fc1_mm";
    gemm_data.fc1_mm = npu_instance.create_app(fc1_mm_desc);

    // //TODO: debug for now
    // gemm_data.fc1_mm.instr_seq->from_file("mm_bf16_accf32_128_512_64_col_float_output.txt");

    fc2_mm_desc.xclbin_name = mm_bitstream;
    fc2_mm_desc.app_name = "fc2_mm";
    gemm_data.fc2_mm = npu_instance.create_app(fc2_mm_desc);

    fc1_mm_no_emulation.xclbin_name =mm_no_emulation;
    fc1_mm_no_emulation.app_name = "fc1_mm_no_emulation";

    fc2_mm_no_emulation.xclbin_name = mm_no_emulation;
    fc2_mm_no_emulation.app_name = "fc2_mm_no_emulation";
    gemm_data.fc1_mm_no_emulation = npu_instance.create_app(fc1_mm_no_emulation);
    gemm_data.fc2_mm_no_emulation = npu_instance.create_app(fc2_mm_no_emulation);



    q_project_mm_desc.xclbin_name = mm_bitstream;
    k_project_mm_desc.xclbin_name = mm_bitstream;
    v_project_mm_desc.xclbin_name = mm_bitstream;
    output_project_mm_desc.xclbin_name = mm_bitstream;
    q_project_mm_desc.app_name = "q_project_mm";
    k_project_mm_desc.app_name = "k_project_mm";
    v_project_mm_desc.app_name = "v_project_mm";
    output_project_mm_desc.app_name = "output_project_mm";
    gemm_data.q_project_mm = npu_instance.create_app(q_project_mm_desc);
    gemm_data.k_project_mm = npu_instance.create_app(k_project_mm_desc);
    gemm_data.v_project_mm = npu_instance.create_app(v_project_mm_desc);
    gemm_data.output_project_mm = npu_instance.create_app(output_project_mm_desc);

    q_project_mm_no_emulation.xclbin_name = mm_no_emulation;
    k_project_mm_no_emulation.xclbin_name = mm_no_emulation;
    v_project_mm_no_emulation.xclbin_name = mm_no_emulation;
    output_project_mm_no_emulation.xclbin_name = mm_no_emulation;
    q_project_mm_no_emulation.app_name = "q_project_mm_no_emulation";
    k_project_mm_no_emulation.app_name = "k_project_mm_no_emulation";
    v_project_mm_no_emulation.app_name = "v_project_mm_no_emulation";
    output_project_mm_no_emulation.app_name = "output_project_mm_no_emulation";
    gemm_data.q_project_mm_no_emulation = npu_instance.create_app(q_project_mm_no_emulation);
    gemm_data.k_project_mm_no_emulation = npu_instance.create_app(k_project_mm_no_emulation);
    gemm_data.v_project_mm_no_emulation = npu_instance.create_app(v_project_mm_no_emulation);
    gemm_data.output_project_mm_no_emulation = npu_instance.create_app(output_project_mm_no_emulation);


    flash_attention_desc.xclbin_name = flash_attention_bitstream;
    flash_attention_desc.app_name = "flash_attention";
    gemm_data.flash_attention = npu_instance.create_app(flash_attention_desc);

    flash_attention_no_emulation_desc.xclbin_name = flash_attention_no_emulation;
    flash_attention_no_emulation_desc.app_name = "flash_attention_no_emulation";
    gemm_data.flash_attention_no_emulation = npu_instance.create_app(flash_attention_no_emulation_desc);

    std::string prefill_data_filename = "prefill_data_6.safetensors";
    if (!load_saftensor_file(prefill_data_filename, &gemm_data.prefill_data_st, false))
    {
        return -1;
    }

    gemm_data.prefill_databuffer_ptr = gemm_data.prefill_data_st.mmaped ? gemm_data.prefill_data_st.databuffer_addr  :  gemm_data.prefill_data_st.storage.data();

    // print_data_brief(prefill_data_st);


    std::string model_weight_filename = "processedmodel-00001-of-00001.safetensors";// "model-00001-of-00001.safetensors";

    if(!load_saftensor_file(model_weight_filename, &gemm_data.model_weight_st, false)){
        return -1;
    }
    assert( !gemm_data.model_weight_st.mmaped);
    gemm_data.weight_databuffer_ptr = gemm_data.model_weight_st.mmaped ? gemm_data.model_weight_st.databuffer_addr  :  gemm_data.model_weight_st.storage.data();

    // hashmap for retrieval
    gemm_data.prefill_name_to_tensor_idx = name_to_tensor_index(gemm_data.prefill_data_st);
    gemm_data.weight_name_to_tensor_idx = name_to_tensor_index(gemm_data.model_weight_st);



    // load the conv2d data
    safetensors::tensor_t image_tensors;
    gemm_data.prefill_data_st.tensors.at( gemm_data.prefill_name_to_tensor_idx["before_conv2d"], &image_tensors );

    assert(safetensors::get_dtype_str(image_tensors.dtype) == "BF16");
    std::bfloat16_t *image_ptr = reinterpret_cast<std::bfloat16_t *>(get_tensor_data_ptr(gemm_data.prefill_databuffer_ptr, image_tensors));


    // some data recording
    std::vector<float> l1_error;
    std::vector<float> l2_error;
    std::vector<float> rms_error;
    std::vector<float> cosine_similarity;
    std::vector<float> rms_value;


    int num_of_image = image_tensors.shape[0];
    int C_in = image_tensors.shape[1];
    int H_in = image_tensors.shape[2];
    int W_in = image_tensors.shape[3];
    int C_out =  conv2d_Cout;
    int K_H =conv2d_K;    
    int K_W = conv2d_K; // Assume kernel width is available

    int H_out = (H_in - K_H) / conv2d_stride + 1;
    int W_out = (W_in - K_W) / conv2d_stride + 1;
    // Use H_out * W_out for size and offset calculations
    int single_output_feature_map_size = C_out * H_out * W_out;
    int conv2d_output_size = num_of_image * single_output_feature_map_size;

    int sequence_length_per_image = H_out*W_out;
    int hidden_size = C_out;


    //paddings
    int padded_hidden_size = round_up_to_multiple(hidden_size, 512);
    int padded_intermediate_size = round_up_to_multiple(intermediate_size, 512);
    buffer<std::bfloat16_t> conv2dOutput(conv2d_output_size);


    // load all weights to memory
    {
        // first, load conv2d Data
        gemm_data.model_weight_st.tensors.at(gemm_data.weight_name_to_tensor_idx["vision_tower.vision_model.embeddings.patch_embedding.weight"], &gemm_data.conv2d_kernels_tensor);
        gemm_data.model_weight_st.tensors.at(gemm_data.weight_name_to_tensor_idx["vision_tower.vision_model.embeddings.patch_embedding.bias"], &gemm_data.conv2d_bias_tensor);
        gemm_data.conv2d_kernel_ptr = reinterpret_cast<float *>(get_tensor_data_ptr(gemm_data.weight_databuffer_ptr, gemm_data.conv2d_kernels_tensor));
        gemm_data.conv2d_bias_ptr = reinterpret_cast<float *>(get_tensor_data_ptr(gemm_data.weight_databuffer_ptr, gemm_data.conv2d_bias_tensor));

  
        gemm_data.model_weight_st.tensors.at(gemm_data.weight_name_to_tensor_idx["vision_tower.vision_model.embeddings.position_embedding.weight"],
            &gemm_data.embedding_weight_tensor
        );
        gemm_data.embedding_weight_ptr = reinterpret_cast< float *>(get_tensor_data_ptr(gemm_data.weight_databuffer_ptr, gemm_data.embedding_weight_tensor));


        // Encoder datals
        for(int i = 0; i < 27; i++){
            
            // layernorm 1
            gemm_data.model_weight_st.tensors.at(
                gemm_data.weight_name_to_tensor_idx["vision_tower.vision_model.encoder.layers."+ std::to_string((i)) +".layer_norm1.weight"],
                &gemm_data.encoder_layer_norm_1_weight_tensors[i]
            );
            gemm_data.model_weight_st.tensors.at(
                gemm_data.weight_name_to_tensor_idx["vision_tower.vision_model.encoder.layers." +  std::to_string(i) + ".layer_norm1.bias"],
                &gemm_data.encoder_layer_norm_1_bias_tensors[i]
            );
            gemm_data.encoder_layer_norm_1_weight_ptr[i] = reinterpret_cast<const float *>(get_tensor_data_ptr(gemm_data.weight_databuffer_ptr, gemm_data.encoder_layer_norm_1_weight_tensors[i]));
            gemm_data.encoder_layer_norm_1_bias_ptr[i] = reinterpret_cast<const float *>(get_tensor_data_ptr(gemm_data.weight_databuffer_ptr, gemm_data.encoder_layer_norm_1_bias_tensors[i]));
            
            //layernorm2
            gemm_data.model_weight_st.tensors.at(
                gemm_data.weight_name_to_tensor_idx["vision_tower.vision_model.encoder.layers."+ std::to_string((i)) +".layer_norm2.weight"],
                &gemm_data.encoder_layer_norm_2_weight_tensors[i]
            );
            gemm_data.model_weight_st.tensors.at(
                gemm_data.weight_name_to_tensor_idx["vision_tower.vision_model.encoder.layers." +  std::to_string(i) + ".layer_norm2.bias"],
                &gemm_data.encoder_layer_norm_2_bias_tensors[i]
            );
            gemm_data.encoder_layer_norm_2_weight_ptr[i] = reinterpret_cast<const float *>(get_tensor_data_ptr(gemm_data.weight_databuffer_ptr, gemm_data.encoder_layer_norm_2_weight_tensors[i]));
            gemm_data.encoder_layer_norm_2_bias_ptr[i] = reinterpret_cast<const float *>(get_tensor_data_ptr(gemm_data.weight_databuffer_ptr, gemm_data.encoder_layer_norm_2_bias_tensors[i]));




            gemm_data.model_weight_st.tensors.at(
                gemm_data.weight_name_to_tensor_idx["vision_tower.vision_model.encoder.layers." + std::to_string(i)+".self_attn.q_proj.weight"], &gemm_data.attn_q_weight_tensors[i]
            );
            gemm_data.model_weight_st.tensors.at(
                gemm_data.weight_name_to_tensor_idx["vision_tower.vision_model.encoder.layers." + std::to_string(i) +".self_attn.k_proj.weight"], &gemm_data.attn_k_weight_tensors[i]
            );
            gemm_data.model_weight_st.tensors.at(
                gemm_data.weight_name_to_tensor_idx["vision_tower.vision_model.encoder.layers." + std::to_string(i)+ ".self_attn.v_proj.weight"], &gemm_data.attn_v_weight_tensors[i]
            );
            gemm_data.model_weight_st.tensors.at(
                gemm_data.weight_name_to_tensor_idx["vision_tower.vision_model.encoder.layers." + std::to_string(i) +".self_attn.out_proj.weight"], &gemm_data.output_weight_tensors[i]
            );

            gemm_data.model_weight_st.tensors.at(
                gemm_data.weight_name_to_tensor_idx["vision_tower.vision_model.encoder.layers." + std::to_string(i)+ ".self_attn.q_proj.bias"], &gemm_data.attn_q_bias_tensors[i]
            );
            gemm_data.model_weight_st.tensors.at(
                gemm_data.weight_name_to_tensor_idx["vision_tower.vision_model.encoder.layers."+ std::to_string(i)+".self_attn.k_proj.bias"], &gemm_data.attn_k_bias_tensors[i]
            );
            gemm_data.model_weight_st.tensors.at(
                gemm_data.weight_name_to_tensor_idx["vision_tower.vision_model.encoder.layers."+ std::to_string(i) +".self_attn.v_proj.bias"], &gemm_data.attn_v_bias_tensors[i]
            );
            gemm_data.model_weight_st.tensors.at(
                gemm_data.weight_name_to_tensor_idx["vision_tower.vision_model.encoder.layers." + std::to_string(i) + ".self_attn.out_proj.bias"], &gemm_data.output_bias_tensors[i]
            );

            gemm_data.attn_q_weight_ptr[i] = reinterpret_cast<const std::bfloat16_t *>(get_tensor_data_ptr(gemm_data.weight_databuffer_ptr, gemm_data.attn_q_weight_tensors[i]));
            gemm_data.attn_k_weight_ptr[i] = reinterpret_cast<const std::bfloat16_t *>(get_tensor_data_ptr(gemm_data.weight_databuffer_ptr, gemm_data.attn_k_weight_tensors[i]));
            gemm_data.attn_v_weight_ptr[i] = reinterpret_cast<const std::bfloat16_t *>(get_tensor_data_ptr(gemm_data.weight_databuffer_ptr, gemm_data.attn_v_weight_tensors[i]));
            gemm_data.output_weight_ptr[i] = reinterpret_cast<const std::bfloat16_t *>(get_tensor_data_ptr(gemm_data.weight_databuffer_ptr, gemm_data.output_weight_tensors[i]));

            gemm_data.attn_q_bias_ptr[i] = reinterpret_cast<const float*>(get_tensor_data_ptr(gemm_data.weight_databuffer_ptr, gemm_data.attn_q_bias_tensors[i]));
            gemm_data.attn_k_bias_ptr[i] = reinterpret_cast<const float*>(get_tensor_data_ptr(gemm_data.weight_databuffer_ptr, gemm_data.attn_k_bias_tensors[i]));
            gemm_data.attn_v_bias_ptr[i] = reinterpret_cast<const float*>(get_tensor_data_ptr(gemm_data.weight_databuffer_ptr, gemm_data.attn_v_bias_tensors[i]));
            gemm_data.output_bias_ptr[i] = reinterpret_cast<const float*>(get_tensor_data_ptr(gemm_data.weight_databuffer_ptr, gemm_data.output_bias_tensors[i]));


            //mlp part of the code
            gemm_data.model_weight_st.tensors.at(
                gemm_data.weight_name_to_tensor_idx["vision_tower.vision_model.encoder.layers."+std::to_string(i)+".mlp.fc1.weight_col_major_flat"], &gemm_data.mlp_fc1_weight_tensors[i]
            );
            gemm_data.model_weight_st.tensors.at(
                gemm_data.weight_name_to_tensor_idx["vision_tower.vision_model.encoder.layers."+std::to_string(i)+".mlp.fc2.weight_col_major_flat"], &gemm_data.mlp_fc2_weight_tensors[i]
            );
            gemm_data.model_weight_st.tensors.at(
                gemm_data.weight_name_to_tensor_idx["vision_tower.vision_model.encoder.layers." + std::to_string(i)+".mlp.fc1.bias"], &gemm_data.mlp_fc1_bias_tensors[i]
            );
            gemm_data.model_weight_st.tensors.at(
                gemm_data.weight_name_to_tensor_idx["vision_tower.vision_model.encoder.layers." + std::to_string(i)+".mlp.fc2.bias"], &gemm_data.mlp_fc2_bias_tensors[i]
            );

            gemm_data.mlp_fc1_weight_ptr[i] = reinterpret_cast<const std::bfloat16_t *>(get_tensor_data_ptr(gemm_data.weight_databuffer_ptr, gemm_data.mlp_fc1_weight_tensors[i]));
            gemm_data.mlp_fc2_weight_ptr[i] = reinterpret_cast<const std::bfloat16_t *>(get_tensor_data_ptr(gemm_data.weight_databuffer_ptr, gemm_data.mlp_fc2_weight_tensors[i]));
            gemm_data.mlp_fc1_bias_ptr[i] = reinterpret_cast<const float *>(get_tensor_data_ptr(gemm_data.weight_databuffer_ptr, gemm_data.mlp_fc1_bias_tensors[i]));
            gemm_data.mlp_fc2_bias_ptr[i] = reinterpret_cast<const float *>(get_tensor_data_ptr(gemm_data.weight_databuffer_ptr, gemm_data.mlp_fc2_bias_tensors[i]));
        }

        // post layer norm

        gemm_data.model_weight_st.tensors.at(
            gemm_data.weight_name_to_tensor_idx["vision_tower.vision_model.post_layernorm.weight"],
            &gemm_data.post_layer_norm_weight_tensor
        );
        gemm_data.model_weight_st.tensors.at(
            gemm_data.weight_name_to_tensor_idx["vision_tower.vision_model.post_layernorm.bias"],
            &gemm_data.post_layer_norm_bias_tensor
        );

        gemm_data.post_layer_norm_weight_ptr = reinterpret_cast<const float *>(get_tensor_data_ptr(gemm_data.weight_databuffer_ptr, gemm_data.post_layer_norm_weight_tensor));
        gemm_data.post_layer_norm_bias_ptr = reinterpret_cast<const float *>(get_tensor_data_ptr(gemm_data.weight_databuffer_ptr, gemm_data.post_layer_norm_bias_tensor));



        // gemma rms norm
        gemm_data.model_weight_st.tensors.at(gemm_data.weight_name_to_tensor_idx["multi_modal_projector.mm_soft_emb_norm.weight"],
            &gemm_data.gemma_rms_norm_weight_tensor
        );

        gemm_data.gemma_rms_norm_weight_ptr = reinterpret_cast<float *>(get_tensor_data_ptr(gemm_data.weight_databuffer_ptr, gemm_data.gemma_rms_norm_weight_tensor));
   
        //data for mm input projection
        gemm_data.model_weight_st.tensors.at(gemm_data.weight_name_to_tensor_idx["multi_modal_projector.mm_input_projection_weight"],
            &gemm_data.mm_input_projection_weight_tensor
        );
        assert(safetensors::get_dtype_str(gemm_data.mm_input_projection_weight_tensor.dtype) == "F32");

        gemm_data.mm_input_projection_weight_ptr = reinterpret_cast<float *>(get_tensor_data_ptr(gemm_data.weight_databuffer_ptr, gemm_data.mm_input_projection_weight_tensor));
    }




    bool print_time_details = true;
    // meansure total time
    auto start = std::chrono::high_resolution_clock::now();

    auto start_generate_runtimesequence = std::chrono::high_resolution_clock::now();
    // first of all, pregenerate the runtime sequence for all bit stream given this batchnumber
    {
        generate_mm_sequence<std::bfloat16_t, float>(
            *gemm_data.fc1_mm.instr_seq, 
            num_of_image*sequence_length_per_image, padded_hidden_size, padded_intermediate_size,
            128,512,64, 4096, 10, 4, 8, 0, 0, 0, false, true
        );
        generate_mm_sequence<std::bfloat16_t, float>(
            *gemm_data.fc2_mm.instr_seq, 
            num_of_image*sequence_length_per_image, padded_intermediate_size, padded_hidden_size,
            128,512,64, 4096, 10, 4, 8, 0, 0, 0, false, true
        );
        // for now, do generation again for the no-emulation. But could simply do memcpy later
        generate_mm_sequence<std::bfloat16_t, float>(
            *gemm_data.fc1_mm_no_emulation.instr_seq, 
            num_of_image*sequence_length_per_image, padded_hidden_size, padded_intermediate_size,
            128,512,64, 4096, 10, 4, 8, 0, 0, 0, false, true
        );
        generate_mm_sequence<std::bfloat16_t, float>(
            *gemm_data.fc2_mm_no_emulation.instr_seq, 
            num_of_image*sequence_length_per_image, padded_intermediate_size, padded_hidden_size,
            128,512,64, 4096, 10, 4, 8, 0, 0, 0, false, true
        );

        // the instructions for q, k, v, output projection
        generate_mm_sequence<std::bfloat16_t, float>(
            *gemm_data.q_project_mm.instr_seq,
            sequence_length_per_image*num_of_image, padded_hidden_size,padded_hidden_size,
            128, 512, 64, 4096, 10,4,8,0,0,0,false, true 
        );
        generate_mm_sequence<std::bfloat16_t, float>(
            *gemm_data.k_project_mm.instr_seq,
            sequence_length_per_image*num_of_image, padded_hidden_size,padded_hidden_size,
            128, 512, 64, 4096, 10,4,8,0,0,0,false, true 
        );
        generate_mm_sequence<std::bfloat16_t, float>(
            *gemm_data.v_project_mm.instr_seq,
            sequence_length_per_image*num_of_image, padded_hidden_size,padded_hidden_size,
            128, 512, 64, 4096, 10,4,8,0,0,0,false, true 
        );
        generate_mm_sequence<std::bfloat16_t, float>(
            *gemm_data.output_project_mm.instr_seq,
            sequence_length_per_image*num_of_image, padded_hidden_size,padded_hidden_size,
            128, 512, 64, 4096, 10,4,8,0,0,0,false, true 
        );

        // simialr for no emulation
        generate_mm_sequence<std::bfloat16_t, float>(
            *gemm_data.q_project_mm_no_emulation.instr_seq,
            sequence_length_per_image*num_of_image, padded_hidden_size,padded_hidden_size,
            128, 512, 64, 4096, 10,4,8,0,0,0,false, true 
        );
        generate_mm_sequence<std::bfloat16_t, float>(
            *gemm_data.k_project_mm_no_emulation.instr_seq,
            sequence_length_per_image*num_of_image, padded_hidden_size,padded_hidden_size,
            128, 512, 64, 4096, 10,4,8,0,0,0,false, true 
        );
        generate_mm_sequence<std::bfloat16_t, float>(
            *gemm_data.v_project_mm_no_emulation.instr_seq,
            sequence_length_per_image*num_of_image, padded_hidden_size,padded_hidden_size,
            128, 512, 64, 4096, 10,4,8,0,0,0,false, true 
        );
        generate_mm_sequence<std::bfloat16_t, float>(
            *gemm_data.output_project_mm_no_emulation.instr_seq,
            sequence_length_per_image*num_of_image, padded_hidden_size,padded_hidden_size,
            128, 512, 64, 4096, 10,4,8,0,0,0,false, true 
        );
        // generate the flasth attention runtime sequence
        //NOTEL for now, have flash attention generate at runtime
        gen_mha_engine_seq(
            gemm_data.flash_attention.instr_seq, // with emulation
            sequence_length_per_image,  // Same as padded for this case, so 
            padded_hidden_size, padded_hidden_size,  // The hiddensize for q, k, v is all being padded, same with the projections
            num_of_image,padded_hidden_size
        );
        gen_mha_engine_seq(
            gemm_data.flash_attention_no_emulation.instr_seq, // with emulation
            sequence_length_per_image,  // Same as padded for this case, so 
            padded_hidden_size, padded_hidden_size,  // The hiddensize for q, k, v is all being padded, same with the projections
            num_of_image,padded_hidden_size
        );
    }
    auto end_generate_runtimesequence = std::chrono::high_resolution_clock::now();

    if(print_time_details)
    {
        std::cout << "Time taken to generate runtime sequence: "
                  << std::chrono::duration_cast<std::chrono::milliseconds>(end_generate_runtimesequence - start_generate_runtimesequence).count()
                  << " ms" << std::endl;
    }


    processConv2D_with_Bias(
        conv2dOutput,image_ptr, num_of_image, C_in, H_in, W_in, conv2d_stride,
        gemm_data, true, print_time_details
    );

    //NOTE: at this point, conv2dOutput is organized as [num_image, H_out*W_out, C_out/number of kernels]
    //Or to be specific, is [num_image, 4096, 1152]

    //  padded the input to [num_image, 4096(sequence_length), hidden_size_multiple_of_512()]
    // Pad hidden_size to be a multiple of 512
    auto start_data_reorganization = std::chrono::high_resolution_clock::now();
    int padded_conv2d_output_size = num_of_image * sequence_length_per_image * padded_hidden_size;
    buffer<std::bfloat16_t> image_hidden_space(padded_conv2d_output_size);
    for (int i = 0; i < num_of_image; ++i) {
        for (int j = 0; j < sequence_length_per_image; ++j) {
            // Source pointer for the current token
            std::bfloat16_t* src_ptr = conv2dOutput.data() + i * (sequence_length_per_image * hidden_size) + j * hidden_size;
            // Destination pointer for the current token in the padded buffer
            std::bfloat16_t* dest_ptr = image_hidden_space.data() + i * (sequence_length_per_image * padded_hidden_size) + j * padded_hidden_size;
            
            // Copy the existing data
            std::memcpy(dest_ptr, src_ptr, hidden_size * sizeof(std::bfloat16_t));
            
            // Zero-pad the rest of the hidden dimension
            if (padded_hidden_size > hidden_size) {
                std::memset(dest_ptr + hidden_size, 0, (padded_hidden_size - hidden_size) * sizeof(std::bfloat16_t));
            }
        }
    }
    auto end_data_reorganization = std::chrono::high_resolution_clock::now();
    if(print_time_details)
    {
        std::cout << "Time taken for data reorganization: "
                  << std::chrono::duration_cast<std::chrono::milliseconds>(end_data_reorganization - start_data_reorganization).count()
                  << " ms" << std::endl;
    }

    processEmbedding(
        image_hidden_space.data(), num_of_image, sequence_length_per_image, hidden_size, padded_hidden_size, gemm_data, true,print_time_details
    );


    for(int i = 0; i < 27; i++){
        processEncoderLayer(image_hidden_space.data(), 
        num_of_image, sequence_length_per_image, hidden_size,
        sequence_length_per_image, padded_hidden_size, // this is the padded sequence length and hidden size. Note: sequence_length is not padded, but hidden size is padded for this version
        i, 
        num_heads, head_dim,intermediate_size, padded_intermediate_size,
        l1_error, l2_error, rms_error, cosine_similarity, rms_value,
        layernorm_eps, 
        gemm_data, true,print_time_details
        );
    }


    // run apply the final postlayer norm
    process_post_layer_norm(
        image_hidden_space.data(), 
        num_of_image, sequence_length_per_image, hidden_size,
        sequence_length_per_image, padded_hidden_size, // this is the padded sequence length and hidden size. Note: sequence_length is not padded, but hidden size is padded for this version
        post_layernorm_eps,
        l1_error, l2_error, rms_error, cosine_similarity, rms_value,

        gemm_data, true,print_time_details
    );



    int sequence_length_after_average_pooling;  // This is 256 for gemma3
    // apply average pooling to it
    sequence_length_after_average_pooling = process_average_pooling(
        image_hidden_space.data(), 
        num_of_image, sequence_length_per_image, hidden_size,
        sequence_length_per_image, padded_hidden_size, // this is the padded sequence length and hidden size. Note: sequence_length is not padded, but hidden size is padded for this version
        average_pooling_kernel, average_pooling_strid,
        l1_error, l2_error, rms_error, cosine_similarity, rms_value,        
        gemm_data, true, print_time_details
    );

    processGemmaRMSNorm(
        image_hidden_space.data(),
        num_of_image, sequence_length_after_average_pooling, hidden_size,
        sequence_length_after_average_pooling, padded_hidden_size, 
        l1_error, l2_error, rms_error, cosine_similarity, rms_value,                
        gemm_data,
        true,print_time_details,  gemma_norm_eps
    );

    buffer<std::bfloat16_t> project_res( num_of_image *  sequence_length_after_average_pooling * final_project_size);

    // now, do the last down projection
    processMMDownProjection(
        image_hidden_space.data(), // this is the input data, which is [num_image, sequence_length_after_average_pooling, padded_hidden_size_pdded
        project_res.data(),
        
        num_of_image, sequence_length_after_average_pooling, hidden_size,
        sequence_length_after_average_pooling, padded_hidden_size, // this is the padded sequence length
        final_project_size, // this is the final project size, which is 2560
     
        l1_error, l2_error, rms_error, cosine_similarity, rms_value,               
        gemm_data,true,print_time_details
    );

    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> elapsed = end - start;
    std::cout << "Total processing time: " << elapsed.count() << " seconds" << std::endl;
    save_errors_to_csv(l1_error, l2_error, rms_error, cosine_similarity,rms_value);




    // save it to file
    // save to raw binary file
    std::cout << "dimension is " << num_of_image << "x" << sequence_length_after_average_pooling << "x" << final_project_size << std::endl;
    std::ofstream v_file("image_finaldata.bin", std::ios::binary);
    v_file.write(reinterpret_cast<const char*>(project_res.data()), project_res.size() * sizeof(std::bfloat16_t));
    v_file.close();


    return 0;
}
