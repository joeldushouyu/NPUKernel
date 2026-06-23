#include <iostream>
#include <vector>
#include <cmath>
#include <numeric>
#include <stdfloat> // For std::bfloat16_t (C++23)
#include <algorithm>
#include <immintrin.h> // For AVX512 intrinsics
#include "npu_utils.hpp"

#ifndef _ATTENTION_CPU_HPP
#define _ATTENTION_CPU_HPP
void vector_add_bfloat16(std::bfloat16_t *a, std::bfloat16_t *b, size_t size);

void multi_head_attention(
    std::bfloat16_t* hidden_states,
    const std::bfloat16_t* q_weight,
    const std::bfloat16_t* k_weight,
    const std::bfloat16_t* v_weight,
    const std::bfloat16_t* out_weight,
    const float* q_bias,
    const float* k_bias,
    const float* v_bias,
    const float* out_bias,
    const size_t num_heads,
    const size_t head_dim,
    const size_t batch_size,
    const size_t sequence_len,
    const size_t sequence_len_padded,
    const size_t hidden_size_padded,
    npu_app &q_project_mm,
    npu_app &k_project_mm,
    npu_app &v_project_mm,
    npu_app &out_project_mm,
    npu_app &flash_attention ,
    bool print_details         
);
#endif