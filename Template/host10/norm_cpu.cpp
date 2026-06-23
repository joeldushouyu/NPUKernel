#include "norm_cpu.hpp"

void layernorm_avx512_bf16_single_core(
    std::bfloat16_t* input_output,
    const float* weight,
    const float* bias,
    const int batch_size,
    const int seq_len,
    const int seq_len_padded,
    const int hidden_size,
    const int hidden_size_padded,
    const float eps ) {

    // AVX-512 lane width assertions
    // For bfloat16: AVX-512 processes 16 bfloat16 values (32 bytes) per instruction
    // For float32: AVX-512 processes 16 float values (64 bytes) per instruction
    constexpr int AVX512_BF16_LANE_WIDTH = 16;
    constexpr int AVX512_F32_LANE_WIDTH = 16;
    
    assert(hidden_size_padded % AVX512_BF16_LANE_WIDTH == 0 && 
           "hidden_size_padded must be aligned to AVX-512 bfloat16 lane width (16 elements)");
    assert(seq_len_padded >= seq_len && 
           "seq_len_padded must be greater than or equal to seq_len");
    assert(hidden_size_padded >= hidden_size && 
           "hidden_size_padded must be greater than or equal to hidden_size");

    const float inv_hidden_size = 1.0f / static_cast<float>(hidden_size);

    // Sequentially iterate over each row in the batch.
    for (int b = 0; b < batch_size; ++b) {
        for (int s = 0; s < seq_len; ++s) { // Only process actual sequence length, not padded
            std::bfloat16_t* row_ptr = input_output + (b * seq_len_padded + s) * hidden_size_padded;

            // === PASS 1: Calculate Mean and Variance ===
            __m512 sum_vec = _mm512_setzero_ps();
            __m512 sum_sq_vec = _mm512_setzero_ps();

            // Only process actual hidden_size elements, not padded ones
            for (int i = 0; i < hidden_size; i += 16) {
                const __mmask16 mask = (i + 16 <= hidden_size) ? 0xFFFF : (1 << (hidden_size - i)) - 1;

                // CORRECTED: Use reinterpret_cast for missing intrinsic.
                __m256i bf16_data_i = _mm256_maskz_loadu_epi16(mask, row_ptr + i);
                __m256bh bf16_data_bh = reinterpret_cast<__m256bh>(bf16_data_i);
                __m512 f_vec = _mm512_cvtpbh_ps(bf16_data_bh);

                sum_vec = _mm512_add_ps(sum_vec, f_vec);
                sum_sq_vec = _mm512_fmadd_ps(f_vec, f_vec, sum_sq_vec);
            }

            const float total_sum = _mm512_reduce_add_ps(sum_vec);
            const float total_sum_sq = _mm512_reduce_add_ps(sum_sq_vec);

            const float mean = total_sum * inv_hidden_size;
            const float variance = total_sum_sq * inv_hidden_size - mean * mean;
            const float inv_std_dev = 1.0f / std::sqrt(variance + eps);

            const __m512 mean_vec = _mm512_set1_ps(mean);
            const __m512 inv_std_dev_vec = _mm512_set1_ps(inv_std_dev);

            // === PASS 2: Normalize, Scale, Shift, and Store ===
            // Process all elements including padded ones to maintain memory layout
            for (int i = 0; i < hidden_size_padded; i += 16) {
                // For actual data elements
                if (i < hidden_size) {
                    const __mmask16 mask = (i + 16 <= hidden_size) ? 0xFFFF : (1 << (hidden_size - i)) - 1;

                    // CORRECTED: Use reinterpret_cast for missing intrinsic.
                    __m256i bf16_data_i = _mm256_maskz_loadu_epi16(mask, row_ptr + i);
                    __m256bh bf16_data_bh = reinterpret_cast<__m256bh>(bf16_data_i);
                    __m512 f_vec = _mm512_cvtpbh_ps(bf16_data_bh);

                    __m512 w_vec = _mm512_maskz_loadu_ps(mask, weight + i);
                    __m512 b_vec = _mm512_maskz_loadu_ps(mask, bias + i);

                    __m512 norm_vec = _mm512_sub_ps(f_vec, mean_vec);
                    norm_vec = _mm512_mul_ps(norm_vec, inv_std_dev_vec);
                    __m512 result_vec = _mm512_fmadd_ps(norm_vec, w_vec, b_vec);

                    __m256bh result_bf16_bh = _mm512_cvtneps_pbh(result_vec);
                    __m256i result_bf16_i  = reinterpret_cast<__m256i>(result_bf16_bh);

                    _mm256_mask_storeu_epi16(row_ptr + i, mask, result_bf16_i);
                } else {
                    // For padded elements, set them to zero to maintain clean memory layout
                    const __mmask16 mask = 0xFFFF; // All 16 elements for padded region
                    __m256i zero_data = _mm256_setzero_si256();
                    _mm256_mask_storeu_epi16(row_ptr + i, mask, zero_data);
                }
            }
        }
    }
}





void rmsnorm_avx512_bf16_single_core(
    std::bfloat16_t* input_output,
    const float* weight,
    const int batch_size,
    const int seq_len,
    const int seq_len_padded,
    const int hidden_size,
    const int hidden_size_padded,
    const float eps) {

    // AVX-512 lane width assertions
    // For bfloat16: AVX-512 processes 16 bfloat16 values (32 bytes) per instruction
    // For float32: AVX-512 processes 16 float values (64 bytes) per instruction
    constexpr int AVX512_BF16_LANE_WIDTH = 16;
    constexpr int AVX512_F32_LANE_WIDTH = 16;
    
    assert(hidden_size_padded % AVX512_BF16_LANE_WIDTH == 0 && 
           "hidden_size_padded must be aligned to AVX-512 bfloat16 lane width (16 elements)");
    assert(seq_len_padded >= seq_len && 
           "seq_len_padded must be greater than or equal to seq_len");
    assert(hidden_size_padded >= hidden_size && 
           "hidden_size_padded must be greater than or equal to hidden_size");

    const float inv_hidden_size = 1.0f / static_cast<float>(hidden_size);

    // Sequentially iterate over each row in the batch.
    for (int b = 0; b < batch_size; ++b) {
        for (int s = 0; s < seq_len; ++s) { // Only process actual sequence length, not padded
            std::bfloat16_t* row_ptr = input_output + (b * seq_len_padded + s) * hidden_size_padded;

            // === PASS 1: Calculate Mean of Squares ===
            __m512 sum_sq_vec = _mm512_setzero_ps();

            // Only process actual hidden_size elements, not padded ones
            for (int i = 0; i < hidden_size; i += AVX512_F32_LANE_WIDTH) {
                // Create a mask for the last chunk if hidden_size is not a multiple of 16
                const int remaining = hidden_size - i;
                const __mmask16 mask = (remaining >= AVX512_F32_LANE_WIDTH) ? 0xFFFF : (1U << remaining) - 1;

                // Load 16 bfloat16 values, convert to float32
                __m256i bf16_data_i = _mm256_maskz_loadu_epi16(mask, row_ptr + i);
                __m256bh bf16_data_bh = reinterpret_cast<__m256bh>(bf16_data_i);
                __m512 f_vec = _mm512_cvtpbh_ps(bf16_data_bh);

                // Accumulate the sum of squares (x*x)
                sum_sq_vec = _mm512_fmadd_ps(f_vec, f_vec, sum_sq_vec);
            }

            // Horizontally sum the squared values across the AVX-512 vector
            const float total_sum_sq = _mm512_reduce_add_ps(sum_sq_vec);

            // Calculate the inverse of the RMS value
            const float mean_sq = total_sum_sq * inv_hidden_size;
            const float inv_rms = 1.0f / std::sqrt(mean_sq + eps);

            const __m512 inv_rms_vec = _mm512_set1_ps(inv_rms);

            // === PASS 2: Normalize, Scale, and Store ===
            // Process all elements including padded ones to maintain memory layout
            for (int i = 0; i < hidden_size_padded; i += AVX512_F32_LANE_WIDTH) {
                // Process actual data elements within the hidden size
                if (i < hidden_size) {
                    const int remaining = hidden_size - i;
                    const __mmask16 mask = (remaining >= AVX512_F32_LANE_WIDTH) ? 0xFFFF : (1U << remaining) - 1;

                    // Load bfloat16 data and convert to float32
                    __m256i bf16_data_i = _mm256_maskz_loadu_epi16(mask, row_ptr + i);
                    __m256bh bf16_data_bh = reinterpret_cast<__m256bh>(bf16_data_i);
                    __m512 f_vec = _mm512_cvtpbh_ps(bf16_data_bh);

                    // Load weights (caller should preprocess with +1.0 for Gemma)
                    __m512 w_vec = _mm512_maskz_loadu_ps(mask, weight + i);

                    // Normalize: x * (1 / sqrt(mean(x^2) + eps))
                    __m512 norm_vec = _mm512_mul_ps(f_vec, inv_rms_vec);
                    // Scale: normalized_x * weight
                    __m512 result_vec = _mm512_mul_ps(norm_vec, w_vec);

                    // Convert float32 result back to bfloat16
                    __m256bh result_bf16_bh = _mm512_cvtneps_pbh(result_vec);
                    __m256i result_bf16_i  = reinterpret_cast<__m256i>(result_bf16_bh);

                    // Store the result back into the input/output buffer
                    _mm256_mask_storeu_epi16(row_ptr + i, mask, result_bf16_i);
                } else {
                    // For padded elements, set them to zero to maintain a clean memory layout
                    // FIX: Calculate proper mask for the remaining elements in the padded region
                    const int remaining_elements = hidden_size_padded - i;
                    const __mmask16 mask = (remaining_elements >= AVX512_F32_LANE_WIDTH) ? 0xFFFF : (1 << remaining_elements) - 1;
                    __m256i zero_data = _mm256_setzero_si256();
                    _mm256_mask_storeu_epi16(row_ptr + i, mask, zero_data);
                }
            }
        }
    }
}
