#ifndef __average_pooling__
#define __average_pooling__


#include <vector>
#include <iostream>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdfloat>
#include <immintrin.h>
#include <algorithm> // For std::min
#include <cstring>   // For memset
#include <cmath>     // For std::sqrt



/**
 * @brief Performs in-place 2D average pooling using AVX-512 intrinsics.
 *
 * This function treats each sequence in a batch as a 2D grid and applies average pooling.
 * The operation is performed in-place and is optimized by vectorizing across the hidden dimension.
 *
 * PREREQUISITE: For this AVX-512 version, `hidden_size_padded` must be a multiple of 16.
 *
 * @param input_output Pointer to the data buffer. Data is read from and written to this buffer.
 * @param batch_size The number of sequences in the batch.
 * @param seq_len The original logical sequence length (not used in calculation, for context).
 * @param seq_len_padded The padded sequence length, must be a perfect square.
 * @param hidden_size The original logical hidden size (not used in calculation, for context).
 * @param hidden_size_padded The padded hidden size. Must be a multiple of 16.
 * @param kernel The size of the pooling window (e.g., 2 for a 2x2 kernel).
 * @param stride The step size of the pooling window.
 * @param padding The padding size. Currently, only padding=0 is supported.
 * @return The new sequence length after pooling, or -1 on error.
 */
int average_pooling_avx512(
    std::bfloat16_t* __restrict input_output, // [batch_size, seq_len_padded, hidden_size_padded]
    int batch_size,
    int seq_len,
    int seq_len_padded,
    int hidden_size,
    int hidden_size_padded,
    int kernel,
    int stride,
    int padding
) {
    // --- 1. Validate Inputs and Pre-compute Dimensions ---

    if (padding != 0) {
        return -1; // Only padding=0 is supported.
    }

    // AVX-512 implementation requires hidden_size_padded to be a multiple of 16.
    // 16 floats (32-bit) fit in one 512-bit ZMM register.
    if (hidden_size_padded % 16 != 0) {
        return -1;
    }

    const double side_len_double = std::sqrt(static_cast<double>(seq_len_padded));
    if (side_len_double != static_cast<int>(side_len_double)) {
        return -1; // seq_len_padded must be a perfect square.
    }
    const int side_len = static_cast<int>(side_len_double);

    if (kernel <= 0 || stride <= 0 || side_len < kernel || (side_len - kernel) % stride != 0) {
        return -1; // Invalid pooling parameters.
    }

    const int new_side_len = (side_len - kernel) / stride + 1;
    const int new_seq_len = new_side_len * new_side_len;
    
    // Pre-calculate divisor for averaging and broadcast it to a vector.
    const float pool_area = static_cast<float>(kernel * kernel);
    const __m512 divisor_vec = _mm512_set1_ps(pool_area);

    // --- 2. Main Pooling Loop (AVX-512 vectorized) ---
    // The loops are structured to iterate through the output grid, and for each
    // output position, we compute the pooled value for 16 hidden channels at once.
    for (int b = 0; b < batch_size; ++b) {
        for (int out_y = 0; out_y < new_side_len; ++out_y) {
            for (int out_x = 0; out_x < new_side_len; ++out_x) {
                // This innermost loop is vectorized. It steps through the hidden dimension
                // 16 channels at a time.
                for (int h = 0; h < hidden_size_padded; h += 16) {
                    
                    // --- 3. Apply Kernel and Calculate Vectorized Average ---
                    
                    // Initialize a 512-bit vector to accumulate sums for 16 channels.
                    __m512 sum_vec = _mm512_setzero_ps();
                    
                    const int in_y_start = out_y * stride;
                    const int in_x_start = out_x * stride;

                    // Iterate over the kernel window on the conceptual 2D grid.
                    for (int ky = 0; ky < kernel; ++ky) {
                        for (int kx = 0; kx < kernel; ++kx) {
                            const int in_y = in_y_start + ky;
                            const int in_x = in_x_start + kx;
                            const int s = in_y * side_len + in_x;

                            // Calculate memory address to read from.
                            const size_t read_idx = static_cast<size_t>(b) * seq_len_padded * hidden_size_padded +
                                                    static_cast<size_t>(s) * hidden_size_padded +
                                                    h;
                            
                            // Load 16 bfloat16 values (256 bits).
                            __m256i bf16_vec_int = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&input_output[read_idx]));
                            
                            // Manually convert bfloat16 to float32.
                            // 1. Zero-extend 16-bit values to 32-bit integers.
                            __m512i extended_vec = _mm512_cvtepu16_epi32(bf16_vec_int);
                            // 2. Left-shift by 16 bits to align with float32 format.
                            __m512i shifted_vec = _mm512_slli_epi32(extended_vec, 16);
                            // 3. Reinterpret the integer bits as floats.
                            __m512 float_vec = _mm512_castsi512_ps(shifted_vec);
                            
                            // Accumulate the vectors.
                            sum_vec = _mm512_add_ps(sum_vec, float_vec);
                        }
                    }

                    // Perform vectorized division to get the average for 16 channels.
                    __m512 average_vec = _mm512_div_ps(sum_vec, divisor_vec);

                    // --- 4. Write Vectorized Result In-Place ---
                    const int new_s = out_y * new_side_len + out_x;
                    const size_t write_idx = static_cast<size_t>(b) * new_seq_len * hidden_size_padded +
                                             static_cast<size_t>(new_s) * hidden_size_padded +
                                             h;

                    // Convert the 16 float results back to 16 bfloat16 values.
                    // This intrinsic does not take a rounding argument.
                    __m256bh result_bf16_vec = _mm512_cvtneps_pbh(average_vec);

                    // Store the 16 bfloat16 values (256 bits) back to memory.
                    // We must cast the pointer to the destination type expected by the store intrinsic.
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(&input_output[write_idx]), reinterpret_cast<__m256i>(result_bf16_vec));
                }
            }
        }
    }

    // --- 5. Return the new sequence length ---
    return new_seq_len;
}




#endif