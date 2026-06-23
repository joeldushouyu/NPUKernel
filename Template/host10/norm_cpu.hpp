// layernorm_single_core.cpp
#ifndef __layer_norm_cpu__
#define __layer_norm_cpu__
#include <iostream>
#include <vector>
#include <cmath>
#include <cassert>     // For assertions
#include <immintrin.h> // For AVX-512 intrinsics
#include <stdfloat>    // For std::bfloat16_t (C++23)

/**
 * @brief Performs Layer Normalization on a bfloat16 tensor using AVX-512 (single-core).
 *
 * This function normalizes the input tensor over the last dimension (hidden_size)
 * and applies a learnable affine transformation (weight and bias). The operation
 * is performed in-place. This version is designed for single-threaded execution.
 * The input data is expected to be padded to ensure proper AVX-512 alignment.
 *
 * @param input_output Pointer to the input data, which will be overwritten with the output.
 * Shape: [batch_size, seq_len_padded, hidden_size_padded].
 * @param weight Pointer to the weight (gamma) vector. Size: [hidden_size].
 * @param bias Pointer to the bias (beta) vector. Size: [hidden_size].
 * @param batch_size The size of the batch dimension.
 * @param seq_len The actual sequence length (before padding).
 * @param seq_len_padded The padded sequence length dimension.
 * @param hidden_size The actual hidden dimension size (before padding).
 * @param hidden_size_padded The padded hidden dimension size.
 * @param eps A small float constant for numerical stability (default: 1e-5f).
 */
void layernorm_avx512_bf16_single_core(
    std::bfloat16_t* input_output,
    const float* weight,
    const float* bias,
    const int batch_size,
    const int seq_len,
    const int seq_len_padded,
    const int hidden_size,
    const int hidden_size_padded,
    const float eps );






/**
 * @brief Performs RMS Normalization on a single CPU core using AVX-512 intrinsics.
 *
 * This function applies RMS Normalization to an input tensor and stores the result
 * back in the same tensor. It is optimized for bfloat16 data types and leverages
 * AVX-512 instructions for high performance. The operation is performed sequentially
 * on a single core.
 *
 * For Gemma-style RMS Norm, the caller should preprocess weights by adding 1.0
 * before passing them to this function.
 *
 * The RMS Norm formula is:
 * y = (x / sqrt(mean(x^2) + epsilon)) * weight
 *
 * @param input_output A pointer to the input/output data in bfloat16 format.
 * The normalized result is written back to this buffer.
 * @param weight A pointer to the learnable weight tensor (gamma) in float32 format.
 * For Gemma models, caller should add 1.0 to weights before calling this function.
 * @param batch_size The number of sequences in the batch.
 * @param seq_len The actual length of each sequence.
 * @param seq_len_padded The padded length of each sequence (for memory alignment).
 * @param hidden_size The actual size of the hidden dimension.
 * @param hidden_size_padded The padded size of the hidden dimension (for AVX-512 alignment).
 * @param eps A small float value added to the denominator for numerical stability.
 */
void rmsnorm_avx512_bf16_single_core(
    std::bfloat16_t* input_output,
    const float* weight,
    const int batch_size,
    const int seq_len,
    const int seq_len_padded,
    const int hidden_size,
    const int hidden_size_padded,
    const float eps);


    
#endif 