#ifndef  __mm_input_project_hpp__
#define  __mm_input_project_hpp__


#include <iostream>
#include <vector>
#include <cmath>
#include <cassert>     // For assertions
#include <immintrin.h> // For AVX-512 intrinsics
#include <stdfloat>    // For std::bfloat16_t (C++23)




/**
 * @brief Performs matrix multiplication (input * weight) using AVX-512 intrinsics.
 *
 * This function computes the product of an input tensor and a weight matrix.
 * It is optimized for modern CPUs supporting the AVX-512 instruction set,
 * particularly those with AVX512_BF16 support for native bfloat16 conversions.
 * The core computation uses Fused Multiply-Add (FMA) on 512-bit vectors,
 * processing 16 floating-point numbers simultaneously.
 *
 * @param input Pointer to the input tensor with dimensions [batch, seq_len, hidden_size_padded].
 * @param weight Pointer to the weight matrix with dimensions [hidden_size, project_size].
 * @param output Pointer to the output tensor with dimensions [batch, seq_len, project_size].
 * @param batch The batch size of the input tensor.
 * @param seq_len The sequence length of the input tensor.
 * @param hidden_size The logical inner dimension for the multiplication.
 * @param hidden_size_padded The padded inner dimension of the input tensor for memory alignment.
 * @param project_size The outer dimension of the weight matrix and output tensor.
 */
void matmul_bfloat16_avx512(
    const bfloat16_t* input,      // [batch, seq_len, hidden_size_padded]
    const float* weight,          // [hidden_size, project_size]
    bfloat16_t* output,           // [batch, seq_len, project_size]
    std::size_t batch,
    std::size_t seq_len,
    std::size_t hidden_size,
    std::size_t hidden_size_padded,
    std::size_t project_size
) {
    // --- Pre-condition checks ---
    assert(input != nullptr && "Input tensor cannot be null.");
    assert(weight != nullptr && "Weight tensor cannot be null.");
    assert(output != nullptr && "Output tensor cannot be null.");
    assert(hidden_size <= hidden_size_padded && "hidden_size must be less than or equal to hidden_size_padded.");

    // --- AVX-512 Implementation ---
    // Process 16 floats (512 bits) at a time.
    const std::size_t simd_width = 16; 
    
    // Calculate the boundary for the main vectorized loop.
    const std::size_t project_size_rounded_down = project_size - (project_size % simd_width);

    // Outer loops for batch and sequence length remain the same.
    for (std::size_t b = 0; b < batch; ++b) {
        for (std::size_t s = 0; s < seq_len; ++s) {
            
            // --- Vectorized Main Loop ---
            // This loop processes 'project_size' in chunks of 16.
            for (std::size_t p = 0; p < project_size_rounded_down; p += simd_width) {
                
                // Initialize a 512-bit register to accumulate the results for 16 output values.
                __m512 acc_vec = _mm512_setzero_ps(); // Set all 16 floats to 0.0f

                // Innermost loop: dot product over the hidden_size dimension.
                for (std::size_t h = 0; h < hidden_size; ++h) {
                    // 1. Load one bfloat16 value from the input tensor.
                    std::size_t input_idx = (b * seq_len + s) * hidden_size_padded + h;
                    float input_val = static_cast<float>(input[input_idx]);

                    // 2. Broadcast this single float value across a 512-bit vector.
                    //    This creates a vector like [input_val, input_val, ..., input_val].
                    __m512 input_vec = _mm512_set1_ps(input_val);

                    // 3. Load 16 consecutive float values from the weight matrix.
                    //    This corresponds to a row segment in the weight matrix.
                    std::size_t weight_idx = h * project_size + p;
                    __m512 weight_vec = _mm512_loadu_ps(&weight[weight_idx]);

                    // 4. Perform Fused Multiply-Add (FMA).
                    //    acc_vec = (input_vec * weight_vec) + acc_vec
                    //    This is the core computation, done on 16 elements at once.
                    acc_vec = _mm512_fmadd_ps(input_vec, weight_vec, acc_vec);
                }

                // --- Store the results ---
                std::size_t output_idx = (b * seq_len + s) * project_size + p;

                // 5. Convert the 16 float32 results in acc_vec back to 16 bfloat16 values.
                // NOTE: This requires a CPU with AVX512_BF16 support.
                // The intrinsic returns a __m256bh type (vector of 16 bfloat16s).
                __m256bh result_bf16 = _mm512_cvtneps_pbh(acc_vec);
                
                // 6. Store the 256 bits (16 * 16-bit) of bfloat16 data into the output tensor.
                // We cast the __m256bh result to __m256i for the integer store instruction.
                _mm256_storeu_si256((__m256i*)&output[output_idx], (__m256i)result_bf16);
            }

            // --- Scalar Remainder Loop ---
            // This handles the case where project_size is not a multiple of 16.
            // It processes the remaining 1 to 15 elements one by one.
            for (std::size_t p = project_size_rounded_down; p < project_size; ++p) {
                float acc = 0.0f;
                for (std::size_t h = 0; h < hidden_size; ++h) {
                    std::size_t input_idx  = (b * seq_len + s) * hidden_size_padded + h;
                    std::size_t weight_idx = h * project_size + p;
                    acc += static_cast<float>(input[input_idx]) * weight[weight_idx];
                }
                std::size_t output_idx = (b * seq_len + s) * project_size + p;
                output[output_idx] = bfloat16_t(acc);
            }
        }
    }
}




#endif