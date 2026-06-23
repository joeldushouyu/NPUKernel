#ifndef __GPTOSSDECODE_HPP_
#define __GPTOSSDECODE_HPP_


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
#include <iomanip>
#include <bit>          // std::bit_cast (C++20+)
#include <cstdint>
#include "npu_utils.hpp"
#include "gptossParam.hpp"

#include "safe_tensors_util.hpp"
#include "error_measure.hpp"
// #if !defined(SAFETENSORS_CPP_NO_IMPLEMENTATION)
// #define SAFETENSORS_CPP_IMPLEMENTATION
// #endif
// #include "safetensors.hh"


struct GPTOSSTensorData{
    // prefill data for reference
    safetensors::safetensors_t prefill_data_st;
    std::map<std::string, int> prefill_data_to_tensor_idx;
    const uint8_t* prefill_data_ptr;

    // model_weight
    safetensors::safetensors_t   gpt_oss_st;
    std::map<std::string, int> gpt_oss_weight_name_to_tensor_idx;    
    const uint8_t *  gpt_oss_weight_ptr;


    // the xclbin
    npu_app app0;

    // configurable parameters
    int num_of_expert=GPTOSS_NUM_EXPERT;
    int hidden_size = GPTOSS_HIDDEN_SIZE;
    float rope_scaling = GPTOSS_ROPE_SCALING;
    int head_dim=GPTOSS_HEAD_DIM;
};




namespace Q4NX {
    static constexpr int parallel_size = 16; // row parallel size
    static constexpr int row_chunk_size = 32; // row chunk size
    static constexpr int col_chunk_size = 256; // column chunk size
    static constexpr int group_size = 32; // group size

    static constexpr int qb = (group_size * 4 + 16 + 16) / group_size; // bits per weight
    static constexpr int weight_per_chunk = row_chunk_size * col_chunk_size; // weight per chunk
    static constexpr int num_groups_per_chunk_row = col_chunk_size / group_size; // number of groups per chunk row
    static constexpr int num_groups_per_row_parallel = row_chunk_size / parallel_size; // number of groups per row parallel
    static constexpr size_t group_size_bytes = weight_per_chunk * qb; // group size in bytes

    struct npu_quantize_block{
    std::bfloat16_t scales[num_groups_per_chunk_row][row_chunk_size]; // scales and mins, quantized with 6 bits, shall view as 8 rows and 32 columns
    std::bfloat16_t mins[num_groups_per_chunk_row][row_chunk_size]; // scales and mins, quantized with 6 bits
    uint8_t qs[row_chunk_size / parallel_size][col_chunk_size][parallel_size / 2];           // 4--bit quants
    };

}



void mvm(
    const std::bfloat16_t* matrix,
    const std::bfloat16_t* vector,
    int rows,
    int cols,
    std::bfloat16_t* output
);
void rotary_forward_single_position(
    const float* inv_freq,
    int position_id,
    float attention_scaling,
    std::bfloat16_t* cos_out,
    std::bfloat16_t* sin_out, //each rope is head_dim //2
    int headdim_div_2);
void apply_rotary_pos_emb(
    std::vector<std::bfloat16_t>& query,  // query_states in flattened format [batch_size * seq_len * (num_heads * head_dim)]
    std::vector<std::bfloat16_t>& key,    // key_states in flattened format [batch_size * seq_len * (num_kv_heads * head_dim)]
    const std::vector<std::bfloat16_t>& cos, // cos values [head_dim/2] for single position
    const std::vector<std::bfloat16_t>& sin, // sin values [head_dim/2] for single position
    int batch_size,
    int seq_len,
    int num_q_heads,
    int num_k_heads,
    int head_dim
);
void decode_token(GPTOSSTensorData & gptoss_data, int64_t input_token, int seq_id);


void process_layer(GPTOSSTensorData & gptoss_data, std::vector<std::bfloat16_t>cos_sine_rope, std::vector<std::bfloat16_t> &hidden_state, 
     int token_id, int layer_idx, int max_seq_len  );


#endif 