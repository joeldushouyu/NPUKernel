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
#include <bit>          // std::bit_cast (C++20+)
#include <cstdint>
#include "debug_utils.hpp"

#include "typedef.hpp"
#include "npu_utils.hpp"
#include "vm_args.hpp"
#include "utils.hpp"
#include "q4MXFP4.h"
#include "safe_tensors_util.hpp"





// // #if !defined(SAFETENSORS_CPP_NO_IMPLEMENTATION)
// // #define SAFETENSORS_CPP_IMPLEMENTATION
// // #endif
// // #include "safetensors.hh"

// #include "safe_tensors_util.hpp"
namespace po = boost::program_options;



void mvm(
    const std::bfloat16_t* matrix,
    const std::bfloat16_t* vector,
    int rows,
    int cols,
    std::bfloat16_t* output
) {
    for (int i = 0; i < rows; ++i) {
        float sum = 0.0f;
        for (int j = 0; j < cols; ++j) {
            sum += static_cast<float>(matrix[i * cols + j]) * static_cast<float>(vector[j]);
        }
        output[i] = static_cast<std::bfloat16_t>(sum);
    }
}

void mvm_with_bias(
    const std::bfloat16_t* matrix,
    const std::bfloat16_t* vector,
    const std::bfloat16_t* bias,
    int rows,
    int cols,
    std::bfloat16_t* output
) {
    for (int i = 0; i < rows; ++i) {
        float sum = 0.0f;
        for (int j = 0; j < cols; ++j) {
            sum += static_cast<float>(matrix[i * cols + j]) * static_cast<float>(vector[j]);
        }
        output[i] = static_cast<std::bfloat16_t>(sum + static_cast<float>(bias[i]));
    }
}



// Input: row-major matrix (rows × cols)
// Output: column-major matrix (rows × cols)
void matrix_row_major_to_col_major(
    const std::bfloat16_t* in_matrix,
    int rows,
    int cols,
    std::bfloat16_t* out_matrix
) {
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            // row-major index
            int in_idx = r * cols + c;

            // col-major index
            int out_idx = c * rows + r;

            // copy element
            out_matrix[out_idx] = in_matrix[in_idx];
        }
    }
}


#include <fstream>
#include <vector>
#include <string>


int main(int argc, const char *argv[])
{

    // Fix the seed to ensure reproducibility in CI.
    srand(0);
    
    //load the bitstream
    npu_manager npu_instance(npu_device::device_npu2);
    std::string xclbin_name = "build/xclbins/vec_scalar_add.xclbin";
    npu_app_desc accel_desc_0;
    accel_desc_0.xclbin_name = xclbin_name;
    accel_desc_0.app_name = "vec_scalar_add";
    npu_app app_0 = npu_instance.create_app(accel_desc_0);

    std::string q4nx_weight_filename = "gpt-oss-20b.safetensors";
    safetensors::safetensors_t   q4nx_weight_st;
    std::map<std::string, int> q4nx_weight_name_to_tensor_idx;    
    const uint8_t *  q4nx_weight_ptr;
    {
        if(!load_saftensor_file(q4nx_weight_filename, &q4nx_weight_st, true)){
            return -1;
        }
        q4nx_weight_ptr = q4nx_weight_st.mmaped ?  q4nx_weight_st.databuffer_addr  : q4nx_weight_st.storage.data();
        q4nx_weight_name_to_tensor_idx = name_to_tensor_index(q4nx_weight_st);
    }

    // now, load the rreference datafile from python
    std::string decode_data_filename = "decode_data.safetensors";
    safetensors::safetensors_t   decode_data_st;
    std::map<std::string, int> decode_data_name_to_tensor_idx;
    const uint8_t *  decode_data_ptr;
    {
        if(!load_saftensor_file(decode_data_filename, &decode_data_st, true)){
            return -1;
        }
        decode_data_ptr = decode_data_st.mmaped ?  decode_data_st.databuffer_addr  : decode_data_st.storage.data();
        decode_data_name_to_tensor_idx = name_to_tensor_index(decode_data_st);
    }

    //load the router weights and router bias here
    safetensors::tensor_t router_weights[24];
    std::bfloat16_t* router_weights_ptr[24];

    q4nx_weight_st.tensors.at(q4nx_weight_name_to_tensor_idx["model.layers.0.mlp.router.weight"],  &router_weights[0]);
    router_weights_ptr[0] = reinterpret_cast<std::bfloat16_t*> (get_tensor_data_ptr(q4nx_weight_ptr, router_weights[0]));

    //router bias
    safetensors::tensor_t router_bias[24];
    std::bfloat16_t * router_bias_ptr[24];
    
    q4nx_weight_st.tensors.at(q4nx_weight_name_to_tensor_idx["model.layers.0.mlp.router.bias"], &router_bias[0] );
    router_bias_ptr[0] = reinterpret_cast<std::bfloat16_t*>(get_tensor_data_ptr(q4nx_weight_ptr, router_bias[0]));



    //load the decode hidden_state when enter into the router
    safetensors::tensor_t decode_hidden_state[24];
    std::bfloat16_t* decode_hidden_state_ptr[24];
    decode_data_st.tensors.at(decode_data_name_to_tensor_idx["decode_router_layer_0_hidden_states"], &decode_hidden_state[0] );
    decode_hidden_state_ptr[0] = reinterpret_cast<std::bfloat16_t *>(get_tensor_data_ptr(decode_data_ptr, decode_hidden_state[0]));

    // result after the ML layer
    safetensors::tensor_t rotuer_logits[24];
    std::bfloat16_t* rotuer_logits_ptr[24];
    decode_data_st.tensors.at(decode_data_name_to_tensor_idx["decode_router_layer_0_router_logits"], &rotuer_logits[0]);
    rotuer_logits_ptr[0] = reinterpret_cast<std::bfloat16_t*>(get_tensor_data_ptr(decode_data_ptr,rotuer_logits[0] ));

    // index and value after the topk
    safetensors::tensor_t router_top_k_value[24];
    std::bfloat16_t* router_top_k_value_ptr[24];
    decode_data_st.tensors.at(decode_data_name_to_tensor_idx["decode_router_layer_0_router_top_value"], &router_top_k_value[0]);
    router_top_k_value_ptr[0] = reinterpret_cast<std::bfloat16_t *>(get_tensor_data_ptr(decode_data_ptr, router_top_k_value[0]));

    safetensors::tensor_t router_top_k_indexes[24];
    int64_t* router_top_k_indexes_ptr[24];
    decode_data_st.tensors.at(decode_data_name_to_tensor_idx["decode_router_layer_0_router_indices"], &router_top_k_indexes[0] );
    router_top_k_indexes_ptr[0] = reinterpret_cast<int64_t*>(get_tensor_data_ptr(decode_data_ptr, router_top_k_indexes[0]));

    // The value after doing softmax and expand to num_of_expert size with 0.0f
    safetensors::tensor_t router_scores[24];
    std::bfloat16_t* router_scores_ptr[24];
    decode_data_st.tensors.at(decode_data_name_to_tensor_idx["decode_router_layer_0_router_scores"], &router_scores[0] );
    router_scores_ptr[0] = reinterpret_cast<std::bfloat16_t*>(get_tensor_data_ptr(decode_data_ptr, router_scores[0]));

    //TODO: configure
    int32_t hidden_size = 2880;//decode_hidden_state[0].shape[1];
    int32_t num_expert = 32 ;// router_weights[0].shape[0];
    int32_t top_K_size = 4; //router_top_k_indexes[0].shape[1];

    // At this point, the decode_hidden_state_ptr[0] is 1x2880(hidden_size)
    // router_weights_ptr[0] should be 32(num_expert)x2880(hidden_size)
    // router_bias_ptr[0] should be 32(num_expert)

    // now, do a MVM with bias to produce a 1x32 vector
    
    

    //NOTE: should be configurable, but for now
    int BLOCK_ROWS = 32;
    int BLOCK_COLS= 64;
    int BLOCK_SIZE = BLOCK_ROWS * BLOCK_COLS;

    int NUM_MAT_BLOCK_FOR_BIAS = (num_expert + BLOCK_ROWS -1) / BLOCK_ROWS; // how many MAT_BLOCK_SIZE to load for bias
    std::cout << "NUM_MAT_BLOCK_FOR_BIAS: " << NUM_MAT_BLOCK_FOR_BIAS << std::endl;


    assert(num_expert%BLOCK_ROWS == 0);
    assert(hidden_size%BLOCK_COLS == 0);

    app_0.instr_seq->from_file("build/insts/vec_scalar_add.txt");


    buffer<std::bfloat16_t> matrix_in = app_0.create_bo_buffer<std::bfloat16_t>(
        num_expert*hidden_size + NUM_MAT_BLOCK_FOR_BIAS*BLOCK_SIZE , 3 // also include the bias size here
    );
    buffer<std::bfloat16_t> vector_in = app_0.create_bo_buffer<std::bfloat16_t>(
        hidden_size, 4
    );
    buffer<std::bfloat16_t> topK_out = app_0.create_bo_buffer<std::bfloat16_t>(
        top_K_size, 5
    );

    memcpy( vector_in.data(), decode_hidden_state_ptr[0], sizeof(std::bfloat16_t)*hidden_size);
    memcpy(matrix_in.data(), router_weights_ptr[0], sizeof(std::bfloat16_t)*num_expert*hidden_size);
 
    // first, copy the bias to the end of the matrix_in buffer
    memcpy(matrix_in.data(), router_bias_ptr[0], sizeof(std::bfloat16_t)*num_expert);    
    std::bfloat16_t* matrix_ptr = matrix_in.data() + (NUM_MAT_BLOCK_FOR_BIAS*BLOCK_SIZE);
    memcpy(matrix_ptr,  router_weights_ptr[0], sizeof(std::bfloat16_t)*num_expert*hidden_size);

    std::cout << "Start the NPU kernel execution ...... " << std::endl;
    // launch the kernel
    time_utils::time_with_unit npu_time = {0.0, "us"};
    npu_time.first = 0;

    auto start = std::chrono::high_resolution_clock::now();    
    matrix_in.sync_to_device();
    vector_in.sync_to_device();
    app_0(matrix_in, vector_in, topK_out);
    topK_out.sync_from_device();
    auto end = std::chrono::high_resolution_clock::now();
    
    npu_time.first +=std::chrono::duration_cast<std::chrono::microseconds>(end - start).count();
    MSG_BOX_LINE(60, "NPU time with runlist: " << npu_time.first << " us");


    // now expand tht top_k_values to num_expert size with 0.0f for comparison with the reference data

    for(int i = 0; i < top_K_size; i++){
        std::cout << "router_index" <<router_top_k_indexes_ptr[0][i] << ", value:" << router_scores_ptr[0][router_top_k_indexes_ptr[0][i]] << " NPU value: " << topK_out.data()[i] << std::endl;

    }

    
    
    return 0;   
}
