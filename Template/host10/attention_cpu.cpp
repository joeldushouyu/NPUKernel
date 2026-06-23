#include <iostream>
#include <vector>
#include <cmath>
#include <numeric>
#include <stdfloat> // For std::bfloat16_t (C++23)
#include <algorithm>
#include <immintrin.h> // For AVX512 intrinsics
#include <cassert> // For assert statements
#include "mmRuntimeSequence.hpp"
#include "npu_utils.hpp"
// #include "seq_gen.hpp"

// Helper functions for integer division and modulo since AVX-512 doesn't have native integer division
inline __m512i _mm512_div_epi32_emulated(const __m512i dividend, const __m512i divisor) {
    // Convert to float, divide, truncate back to int
    __m512 dividend_f = _mm512_cvtepi32_ps(dividend);
    __m512 divisor_f = _mm512_cvtepi32_ps(divisor);
    __m512 result_f = _mm512_div_ps(dividend_f, divisor_f);
    return _mm512_cvttps_epi32(result_f);
}

inline __m512i _mm512_rem_epi32_emulated(const __m512i dividend, const __m512i divisor) {
    // remainder = dividend - (dividend / divisor) * divisor
    __m512i quotient = _mm512_div_epi32_emulated(dividend, divisor);
    __m512i product = _mm512_mullo_epi32(quotient, divisor);
    return _mm512_sub_epi32(dividend, product);
}

void vector_add_bfloat16(std::bfloat16_t *a, std::bfloat16_t *b, size_t size){
    size_t i = 0;

    // Process 16 elements at a time using AVX512 instructions.
    for (; i + 15 < size; i += 16) {
        // --- UP-CONVERSION from bfloat16 to float ---
        // Load 16 bfloat16s (256 bits) into integer vectors.
        __m256i a_bh_vec = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
        __m256i b_bh_vec = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i));

        // Widen the 16-bit integers to 32-bit integers, filling the lower 16 bits with zeros.
        __m512i a_int_vec = _mm512_cvtepu16_epi32(a_bh_vec);
        __m512i b_int_vec = _mm512_cvtepu16_epi32(b_bh_vec);

        // Shift left by 16 bits. This moves the bfloat16 data into the position
        // of the sign and exponent bits of a 32-bit float, effectively converting it.
        __m512i a_shifted = _mm512_slli_epi32(a_int_vec, 16);
        __m512i b_shifted = _mm512_slli_epi32(b_int_vec, 16);

        // Reinterpret the integer vectors as float vectors without changing the bits.
        __m512 a_ps_vec = _mm512_castsi512_ps(a_shifted);
        __m512 b_ps_vec = _mm512_castsi512_ps(b_shifted);

        // --- FLOATING POINT ADDITION ---
        __m512 sum_ps_vec = _mm512_add_ps(a_ps_vec, b_ps_vec);

        // --- DOWN-CONVERSION from float to bfloat16 ---
        // Convert the 16 resulting floats back to 16 bfloat16s using the available intrinsic.
        // This intrinsic correctly returns a __m256bh vector type.
        __m256bh result_bh_vec = _mm512_cvtneps_pbh(sum_ps_vec);

        // Store the 16 bfloat16 results back to memory.
        // The store intrinsic expects a __m256i*, so we must reinterpret the __m256bh vector.
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(a + i), reinterpret_cast<__m256i>(result_bh_vec));
    }


    // Handle any remaining elements with a standard scalar loop.
    // This loop will run if the size is not a multiple of 16, or if
    // AVX512-BF16 is not supported.
    for (; i < size; ++i) {
        a[i] = static_cast<std::bfloat16_t>(static_cast<float>(a[i]) + static_cast<float>(b[i]));
    }
}



// assume q_projected_padded, k_projected_padded, v_projected_padded are already padded
// into [ batch_size, sequence_len_padded, hidden_size_padded]
// It first apply the bias for q_projected_padded, k_projected_padded, v_projected_padded
// Then it reorder the data and store in q_atten_in and k_v_atten_in
// q_atten_in will be [ batch_size, sequence_len_padded, hidden_size_padded]
// k_v_atten_in will be [ batch_size, 2*sequence_len_padded, hidden_size_padded]
// NOTE k_v_atten stores k_0[seq_len_padded, hidden_size_padded], v_0[seq_len_padded, hidden_size_padded], k_1[seq_len_padded, hidden_size_padded], v_1[seq_len_padded, hidden_size_padded], ...
void qkv_bias_and_fuse_buffer(
    // Input/Output Buffers (source data is modified)
    float* q_projected_padded,
    float* k_projected_padded,
    float* v_projected_padded,
    const float* q_bias,
    const float* k_bias,
    const float* v_bias,
    // Output Buffers
    std::bfloat16_t* q_atten_in,
    std::bfloat16_t* k_v_atten_in,
    // Dimension Parameters
    size_t batch_size,
    size_t sequence_len,
    size_t hidden_size,
    size_t sequence_len_padded,
    size_t hidden_size_padded)
{
    const int size_in_one_batch = sequence_len_padded * hidden_size_padded;

    // Define constants for vector operations
    constexpr int VEC_WIDTH = 16; // AVX-512 processes 16 floats at a time
    const __m512i VEC_INDICES = _mm512_set_epi32(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0);
    const __m512i V_HIDDEN_SIZE_PADDED = _mm512_set1_epi32(hidden_size_padded);
    const __m512i V_SEQUENCE_LEN = _mm512_set1_epi32(sequence_len);
    const __m512i V_HIDDEN_SIZE = _mm512_set1_epi32(hidden_size);

    for (size_t i = 0; i < batch_size; ++i) {
        size_t j = 0;
        // Vectorized main loop
        for (; j + VEC_WIDTH <= size_in_one_batch; j += VEC_WIDTH) {
            size_t src_idx = i * size_in_one_batch + j;
            
            // Create a mask for the conditional bias
            const __m512i current_j_indices = _mm512_add_epi32(_mm512_set1_epi32(j), VEC_INDICES);
            const __m512i s_pad_vec = _mm512_div_epi32_emulated(current_j_indices, V_HIDDEN_SIZE_PADDED);
            const __m512i h_pad_vec = _mm512_rem_epi32_emulated(current_j_indices, V_HIDDEN_SIZE_PADDED);
            const __mmask16 s_mask = _mm512_cmplt_epi32_mask(s_pad_vec, V_SEQUENCE_LEN);
            const __mmask16 h_mask = _mm512_cmplt_epi32_mask(h_pad_vec, V_HIDDEN_SIZE);
            const __mmask16 bias_mask = _kand_mask16(s_mask, h_mask);

            // Load 16 floats from each source array
            __m512 q_vec = _mm512_loadu_ps(&q_projected_padded[src_idx]);
            __m512 k_vec = _mm512_loadu_ps(&k_projected_padded[src_idx]);
            __m512 v_vec = _mm512_loadu_ps(&v_projected_padded[src_idx]);

            // If the mask is not empty, apply the bias
            if (bias_mask != 0) {
                __m512 q_bias_vec = _mm512_mask_i32gather_ps(_mm512_setzero_ps(), bias_mask, h_pad_vec, q_bias, sizeof(float));
                __m512 k_bias_vec = _mm512_mask_i32gather_ps(_mm512_setzero_ps(), bias_mask, h_pad_vec, k_bias, sizeof(float));
                __m512 v_bias_vec = _mm512_mask_i32gather_ps(_mm512_setzero_ps(), bias_mask, h_pad_vec, v_bias, sizeof(float));

                q_vec = _mm512_add_ps(q_vec, q_bias_vec);
                k_vec = _mm512_add_ps(k_vec, k_bias_vec);
                v_vec = _mm512_add_ps(v_vec, v_bias_vec);
            }
            
            // Convert to bfloat16 and store
            __m256bh q_bf16_vec = _mm512_cvtneps_pbh(q_vec);
            __m256bh k_bf16_vec = _mm512_cvtneps_pbh(k_vec);
            __m256bh v_bf16_vec = _mm512_cvtneps_pbh(v_vec);
            
            _mm256_storeu_si256((__m256i*)&q_atten_in[src_idx], reinterpret_cast<__m256i>(q_bf16_vec));
            
            size_t k_v_base_idx = i * 2 * size_in_one_batch;
            _mm256_storeu_si256((__m256i*)&k_v_atten_in[k_v_base_idx + j], reinterpret_cast<__m256i>(k_bf16_vec));
            _mm256_storeu_si256((__m256i*)&k_v_atten_in[k_v_base_idx + j + size_in_one_batch], reinterpret_cast<__m256i>(v_bf16_vec));
        }

        // Scalar cleanup loop for remaining elements
        for (; j < size_in_one_batch; ++j) {
            size_t s_pad = j / hidden_size_padded;
            size_t h_pad = j % hidden_size_padded;
            size_t src_idx = i * size_in_one_batch + j;

            if (s_pad < sequence_len && h_pad < hidden_size) {
                q_projected_padded[src_idx] += q_bias[h_pad];
                k_projected_padded[src_idx] += k_bias[h_pad];
                v_projected_padded[src_idx] += v_bias[h_pad];
            }

            q_atten_in[src_idx] = static_cast<std::bfloat16_t>(q_projected_padded[src_idx]); // Requires a cast implementation
            
            size_t k_v_base_idx = i * 2 * size_in_one_batch;
            k_v_atten_in[k_v_base_idx + j] = static_cast<std::bfloat16_t>(k_projected_padded[src_idx]);
            k_v_atten_in[k_v_base_idx + j + size_in_one_batch] = static_cast<std::bfloat16_t>(v_projected_padded[src_idx]);
        }
    }
}



void add_bias_cast_store_avx512(
    const float* projected_output,
    const float* out_bias,
    std::bfloat16_t* hidden_states,
    size_t batch_size,
    size_t sequence_len,
    size_t sequence_len_padded,
    size_t hidden_size,
    size_t hidden_size_padded
) {
    constexpr size_t vec_width = 16; // AVX-512: 512 bits / 32 bits = 16 floats per vector

    for (size_t b = 0; b < batch_size; ++b) {
        for (size_t s = 0; s < sequence_len; ++s) {
            size_t base_idx = b * sequence_len_padded * hidden_size_padded + s * hidden_size_padded;

            size_t out_d = 0;
            for (; out_d + vec_width <= hidden_size; out_d += vec_width) {
                size_t idx = base_idx + out_d;

                // Load 16 floats from projected_output
                __m512 projected = _mm512_loadu_ps(&projected_output[idx]);

                // Load 16 floats from out_bias
                __m512 bias = _mm512_loadu_ps(&out_bias[out_d]);

                // Add bias
                __m512 result = _mm512_add_ps(projected, bias);

                // Cast float32 -> bfloat16
                __m256bh result_bf16 = _mm512_cvtneps_pbh(result); // convert + pack to bfloat16

                // Store bfloat16 result
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(&hidden_states[idx]), reinterpret_cast<__m256i>(result_bf16));
            }

            // Scalar tail (if hidden_size is not divisible by 16)
            for (; out_d < hidden_size; ++out_d) {
                size_t idx = base_idx + out_d;
                float projected_val = projected_output[idx] + out_bias[out_d];
                hidden_states[idx] = static_cast<std::bfloat16_t>(projected_val);
            }
        }
    }
}

















// Use the standard bfloat16_t type from C++23
using bfloat16_t = std::bfloat16_t;

/**
 * @brief Performs the softmax operation on a vector in-place.
 * @param vec The vector to apply softmax to.
 */
void softmax_inplace(
    std::vector<float>& vec,
    float& overall_min_exp_input,
    float& overall_max_exp_input,
    float& overall_min_final_val,
    float& overall_max_final_val,
    float& sum_exp_for_min_final_val,
    float& sum_exp_for_max_final_val
) {
    if (vec.empty()) {
        return;
    }
    float max_val = -std::numeric_limits<float>::infinity();
    for (float val : vec) {
        if (val > max_val) {
            max_val = val;
        }
    }

    float sum_exp = 0.0f;
    for (size_t i = 0; i < vec.size(); ++i) {
        float exp_input = vec[i] - max_val;
        if (exp_input < overall_min_exp_input) overall_min_exp_input = exp_input;
        if (exp_input > overall_max_exp_input) overall_max_exp_input = exp_input;
        
        vec[i] = std::exp(exp_input);
        sum_exp += vec[i];
    }

    if (sum_exp > 0.0f) {
        for (size_t i = 0; i < vec.size(); ++i) {
            vec[i] /= sum_exp;
            if (vec[i] < overall_min_final_val) {
                overall_min_final_val = vec[i];
                sum_exp_for_min_final_val = sum_exp;
            }
            if (vec[i] > overall_max_final_val) {
                overall_max_final_val = vec[i];
                sum_exp_for_max_final_val = sum_exp;
            }
        }
    }
}

/**
 * @brief Performs Multi-Head Flash Attention using AVX512 for bfloat16 data.
 * This implementation assumes no attention mask.
 *
 * @param q_atten_in_ptr Pointer to the query tensor.
 * Shape: [batch_size, seq_len_padded, hidden_size_padded]
 * @param k_v_atten_in_ptr Pointer to the key and value tensor.
 * Shape: [2 * batch_size, seq_len_padded, hidden_size_padded]
 * @param concatenated_output_ptr Pointer to the output tensor.
 * Shape: [batch_size, seq_len_padded, hidden_size_padded]
 * @param batch_size The size of the batch.
 * @param num_heads The number of attention heads.
 * @param head_dim The dimension of each attention head.
 * @param seq_len The actual sequence length (non-padded).
 * @param seq_len_padded The padded sequence length for tensor strides.
 * @param hidden_size_padded The padded total hidden size.
 * The head_dim must be a multiple of 16 for AVX512.
 */
void flash_attention_avx512_multihead(
    const bfloat16_t* q_atten_in_ptr,
    const bfloat16_t* k_v_atten_in_ptr,
    bfloat16_t* concatenated_output_ptr,
    int batch_size,
    int num_heads,
    int head_dim,
    int seq_len,
    int seq_len_padded,
    int hidden_size_padded) {

    // --- Pre-computation and validation ---
    if (head_dim % 16 != 0) {
        std::cerr << "Error: head_dim must be a multiple of 16 for AVX512." << std::endl;
        return;
    }

    const float d_k_sqrt = std::sqrt(static_cast<float>(head_dim));

    // Loop over each item in the batch
    for (int b_idx = 0; b_idx < batch_size; ++b_idx) {
        // Loop over each attention head
        for (int h_idx_head = 0; h_idx_head < num_heads; ++h_idx_head) {
            // Loop over each query vector (token) in the actual sequence
            for (int q_seq_idx = 0; q_seq_idx < seq_len; ++q_seq_idx) {
                
                // --- Pointers for the current query, key, value, and output for this specific head ---
                const int head_offset = h_idx_head * head_dim;
                const bfloat16_t* q_vec = q_atten_in_ptr + b_idx * seq_len_padded * hidden_size_padded + q_seq_idx * hidden_size_padded + head_offset;
                
                // K/V are interleaved: [k_batch_0, v_batch_0, k_batch_1, v_batch_1, ...]
                const size_t kv_batch_stride = (size_t)seq_len_padded * hidden_size_padded;
                const bfloat16_t* k_mat_start = k_v_atten_in_ptr + (2 * b_idx) * kv_batch_stride;
                const bfloat16_t* v_mat_start = k_v_atten_in_ptr + (2 * b_idx + 1) * kv_batch_stride;
                
                bfloat16_t* out_vec = concatenated_output_ptr + b_idx * seq_len_padded * hidden_size_padded + q_seq_idx * hidden_size_padded + head_offset;

                // --- Allocate accumulator for the output vector (O_i) in FP32 ---
                const int num_vectors = (head_dim + 15) / 16; // Round up division
                std::vector<__m512> o_acc(num_vectors);
                for(int i = 0; i < num_vectors; ++i) {
                    o_acc[i] = _mm512_setzero_ps();
                }

                // --- Initialize softmax statistics (m_i, l_i) ---
                float m_i = -std::numeric_limits<float>::infinity();
                float l_i = 0.0f;

                // --- Tiling / Blocking over the Key/Value sequence ---
                const int block_size = 256; // Should be tuned based on L1/L2 cache size
                for (int k_block_start = 0; k_block_start < seq_len; k_block_start += block_size) {
                    int k_block_end = std::min(k_block_start + block_size, seq_len);

                    // --- S = Q_i * K_j^T ---
                    std::vector<float> scores_block(k_block_end - k_block_start);
                    float m_block = -std::numeric_limits<float>::infinity();

                    for (int k_seq_idx = k_block_start; k_seq_idx < k_block_end; ++k_seq_idx) {
                        const bfloat16_t* k_vec = k_mat_start + k_seq_idx * hidden_size_padded + head_offset;
                        
                        // --- Dot product using AVX512 ---
                        __m512 acc = _mm512_setzero_ps();
                        for (int h_dim_idx = 0; h_dim_idx < head_dim; h_dim_idx += 16) {
                            // Load 16 bfloat16 values from query and key, convert to float
                            __m256i q_bf16 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q_vec + h_dim_idx));
                            __m256i k_bf16 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(k_vec + h_dim_idx));
                            
                            // Convert bfloat16 to float32 for computation
                            __m512 q_f32 = _mm512_cvtpbh_ps(reinterpret_cast<__m256bh>(q_bf16));
                            __m512 k_f32 = _mm512_cvtpbh_ps(reinterpret_cast<__m256bh>(k_bf16));
                            
                            // Multiply and accumulate
                            acc = _mm512_fmadd_ps(q_f32, k_f32, acc);
                        }
                        float score = _mm512_reduce_add_ps(acc);
                        score /= d_k_sqrt;
                        
                        scores_block[k_seq_idx - k_block_start] = score;
                        if (score > m_block) {
                            m_block = score;
                        }
                    }

                    // --- P_j = softmax(S_j) ---
                    float l_block = 0.0f;
                    std::vector<float> p_block(k_block_end - k_block_start);
                    for (int k_seq_idx = k_block_start; k_seq_idx < k_block_end; ++k_seq_idx) {
                        float p_val = std::exp(scores_block[k_seq_idx - k_block_start] - m_block);
                        p_block[k_seq_idx - k_block_start] = p_val;
                        l_block += p_val;
                    }

                    // --- Update global statistics ---
                    float m_new = std::max(m_i, m_block);
                    float l_new = std::exp(m_i - m_new) * l_i + std::exp(m_block - m_new) * l_block;

                    // --- Update output O_i ---
                    if (l_new > 0.0f) {
                        // First, rescale the previous accumulator
                        if (l_i > 0.0f) {
                            float alpha = std::exp(m_i - m_new) * l_i / l_new;
                            for (int i = 0; i < num_vectors; ++i) {
                                o_acc[i] = _mm512_mul_ps(o_acc[i], _mm512_set1_ps(alpha));
                            }
                        }
                        
                        // Then add the contribution from current block
                        float beta = std::exp(m_block - m_new) / l_new;
                        for (int k_seq_idx = k_block_start; k_seq_idx < k_block_end; ++k_seq_idx) {
                            const bfloat16_t* v_vec = v_mat_start + k_seq_idx * hidden_size_padded + head_offset;
                            float p_val = p_block[k_seq_idx - k_block_start]; // This is exp(score - m_block)
                            float weight = beta * p_val;
                            __m512 p_vec = _mm512_set1_ps(weight);

                            for (int h_dim_idx = 0; h_dim_idx < head_dim; h_dim_idx += 16) {
                                // Load 16 bfloat16 values from value vector and convert to float
                                __m256i v_bf16 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(v_vec + h_dim_idx));
                                __m512 v_f32 = _mm512_cvtpbh_ps(reinterpret_cast<__m256bh>(v_bf16));
                                o_acc[h_dim_idx / 16] = _mm512_fmadd_ps(p_vec, v_f32, o_acc[h_dim_idx / 16]);
                            }
                        }
                    }
                    
                    m_i = m_new;
                    l_i = l_new;
                }

                // --- Store the final output vector for this head ---
                for(int i = 0; i < head_dim / 16; ++i) {
                    // Convert FP32 to BF16 using the standard single-vector conversion
                    __m256bh converted_bh_vec = _mm512_cvtneps_pbh(o_acc[i]);
                    // Store the result directly
                    _mm256_storeu_si256(
                        reinterpret_cast<__m256i*>(out_vec + i * 16),
                        reinterpret_cast<__m256i>(converted_bh_vec)
                    );
                }
            }
        }
    }
}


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
    npu_app &flash_attention,
    bool print_details
)
{
    const size_t hidden_size = num_heads * head_dim;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const size_t AVX_FLOAT_COUNT = 16;

    // --- Assertions ---
    assert(hidden_size_padded % AVX_FLOAT_COUNT == 0 &&
           "hidden_size_padded must be a multiple of AVX_FLOAT_COUNT (16)");
    // Note: head_dim doesn't need to be divisible by AVX_FLOAT_COUNT since we handle remainders
    assert(sequence_len <= sequence_len_padded &&
           "sequence_len must be <= sequence_len_padded");
    assert(hidden_size <= hidden_size_padded &&
           "hidden_size must be <= hidden_size_padded");
    assert(hidden_size == num_heads * head_dim &&
           "hidden_size must equal num_heads * head_dim");
    

    int hidden_in_padded_size = batch_size * sequence_len_padded* hidden_size_padded;
    int q_weight_in_size = hidden_size_padded * hidden_size_padded;
    int q_projected_padded_size  = batch_size * sequence_len_padded * hidden_size_padded;


    buffer<std::bfloat16_t> q_hidden_in_bo = q_project_mm.create_bo_buffer<std::bfloat16_t>(hidden_in_padded_size, 3);
    buffer<std::bfloat16_t> q_weight_bo = q_project_mm.create_bo_buffer<std::bfloat16_t>(q_weight_in_size, 4);
    buffer<float> q_projected_padded = q_project_mm.create_bo_buffer<float>(q_projected_padded_size, 5);
    
    buffer<std::bfloat16_t> k_hidden_in_bo = k_project_mm.create_bo_buffer<std::bfloat16_t>(hidden_in_padded_size, 3);
    buffer<std::bfloat16_t> k_weight_bo = k_project_mm.create_bo_buffer<std::bfloat16_t>(q_weight_in_size, 4);
    buffer<float> k_projected_padded = k_project_mm.create_bo_buffer<float>(q_projected_padded_size, 5);    

    buffer<std::bfloat16_t> v_hidden_in_bo = v_project_mm.create_bo_buffer<std::bfloat16_t>(hidden_in_padded_size, 3);
    buffer<std::bfloat16_t> v_weight_bo = v_project_mm.create_bo_buffer<std::bfloat16_t>(q_weight_in_size, 4);
    buffer<float> v_projected_padded = v_project_mm.create_bo_buffer<float>(q_projected_padded_size, 5);


    // init the data buffer
    memcpy(q_hidden_in_bo.data(), hidden_states, hidden_in_padded_size * sizeof(std::bfloat16_t));
    memcpy(k_hidden_in_bo.data(), hidden_states, hidden_in_padded_size * sizeof(std::bfloat16_t));
    memcpy(v_hidden_in_bo.data(), hidden_states, hidden_in_padded_size * sizeof(std::bfloat16_t));
    memcpy(q_weight_bo.data(),q_weight, q_weight_in_size * sizeof(std::bfloat16_t));
    memcpy(k_weight_bo.data(),k_weight, q_weight_in_size * sizeof(std::bfloat16_t));
    memcpy(v_weight_bo.data(),v_weight, q_weight_in_size * sizeof(std::bfloat16_t));
    //

    //note: runtime sequence is pregenerate beforehand
    
    q_hidden_in_bo.sync_to_device();
    q_weight_bo.sync_to_device();
    q_project_mm( q_hidden_in_bo, q_weight_bo, q_projected_padded);
    q_projected_padded.sync_from_device();

    k_hidden_in_bo.sync_to_device();
    k_weight_bo.sync_to_device();
    k_project_mm( k_hidden_in_bo, k_weight_bo, k_projected_padded);
    k_projected_padded.sync_from_device();

    v_hidden_in_bo.sync_to_device();
    v_weight_bo.sync_to_device();
    v_project_mm( v_hidden_in_bo, v_weight_bo, v_projected_padded);
    v_projected_padded.sync_from_device();

    // debug, scan all q, k, v projection to see if there is any nan value in it
    for(int i = 0; i < q_projected_padded.size(); i++){
        if(std::isnan(q_projected_padded[i])){
            std::cout << "NaN found in q_projection at index: " << i << std::endl;
        }
    }
    for(int i = 0; i < k_projected_padded.size(); i++){
        if(std::isnan(k_projected_padded[i])){
            std::cout << "NaN found in k_projection at index: " << i << std::endl;
        }
    }
    for(int i = 0; i < v_projected_padded.size(); i++){
        if(std::isnan(v_projected_padded[i])){
            std::cout << "NaN found in v_projection at index: " << i << std::endl;
        }
    }

    // Define buffer sizes and create buffers
    int size_in_one_batch = sequence_len_padded * hidden_size_padded; 
    buffer<std::bfloat16_t> concatenated_output = flash_attention.create_bo_buffer<std::bfloat16_t>(batch_size * size_in_one_batch, 3);
    buffer<std::bfloat16_t> q_atten_in = flash_attention.create_bo_buffer<std::bfloat16_t>(batch_size * size_in_one_batch, 4);
    // For multiple images(batch), it is K_0, V_0, K_1, V_1, .....
    buffer<std::bfloat16_t> k_v_atten_in = flash_attention.create_bo_buffer<std::bfloat16_t>(2 * batch_size * size_in_one_batch, 5);
    
    auto start_qkv_bias_and_fuse = std::chrono::high_resolution_clock::now();
    qkv_bias_and_fuse_buffer(
        q_projected_padded.data(),
        k_projected_padded.data(),
        v_projected_padded.data(),
        q_bias,
        k_bias,
        v_bias,
        q_atten_in.data(),
        k_v_atten_in.data(),
        batch_size,
        sequence_len,
        hidden_size,
        sequence_len_padded,
        hidden_size_padded
    );

    // see if any q_atten_in, k_v_atten_in has nan values
    for(int i = 0; i < q_atten_in.size(); i++){
        if(std::isnan(q_atten_in[i])){
            std::cout << "NaN found in q_atten_in at index: " << i << std::endl;
            std::exit(1);
        }
    }
    for(int i = 0; i < k_v_atten_in.size(); i++){
        if(std::isnan(k_v_atten_in[i])){
            std::cout << "NaN found in k_v_atten_in at index: " << i << std::endl;
            std::cout << "k_v_atten_in[" << i << "] = " << k_v_atten_in[i] << std::endl;
            std::exit(1);
        }
    }

    auto end_qkv_bias_and_fuse = std::chrono::high_resolution_clock::now();
    if(print_details){
        std::cout << "Time taken for QKV bias and fuse: "
                << std::chrono::duration_cast<std::chrono::milliseconds>(end_qkv_bias_and_fuse - start_qkv_bias_and_fuse).count()
                << " ms" << std::endl;
    }


    // ========================================================================================
    // SECTION 2: Bias Addition - REMOVED (already done in qkv_bias_and_fuse_buffer)
    // ========================================================================================
    // The bias has already been applied and the data has been converted to bfloat16
    // and stored in q_atten_in and k_v_atten_in with the correct layout


    auto flash_attention_start = std::chrono::high_resolution_clock::now();
    // now generate the bitstream stuff and run attention kernel

    // gen_mha_engine_seq(
    //     flash_attention.instr_seq,
    //     sequence_len_padded, 
    //     hidden_size_padded, hidden_size_padded,batch_size,hidden_size_padded
    // );

    q_atten_in.sync_to_device();
    k_v_atten_in.sync_to_device();
    flash_attention(concatenated_output, q_atten_in, k_v_atten_in);
    concatenated_output.sync_from_device();
    





    // // Buffers for attention computation - now using padded dimensions
    // std::vector<float> attention_scores(batch_size * num_heads * sequence_len * sequence_len);

    // // ========================================================================================
    // // SECTION 3: Multi-Head Attention (Working with bfloat16 data from qkv_bias_and_fuse_buffer)
    // // ========================================================================================
    // // Compute attention directly using the prepared q_atten_in and k_v_atten_in buffers
    // float overall_min_exp_input = std::numeric_limits<float>::infinity();
    // float overall_max_exp_input = -std::numeric_limits<float>::infinity();
    // float overall_min_final_val = std::numeric_limits<float>::infinity();
    // float overall_max_final_val = -std::numeric_limits<float>::infinity();
    // float sum_exp_for_min_final_val = 0.0f;
    // float sum_exp_for_max_final_val = 0.0f;
    // for (size_t b = 0; b < batch_size; ++b) {
    //     for (size_t h = 0; h < num_heads; ++h) {
    //         size_t score_head_offset = (b * num_heads + h) * sequence_len * sequence_len;

    //         // --- 3a. Calculate Attention Scores (Q * K^T) using bfloat16 data ---
    //         for (size_t s_q = 0; s_q < sequence_len; ++s_q) {
    //             for (size_t s_k = 0; s_k < sequence_len; ++s_k) {
    //                 __m512 sum_vec = _mm512_setzero_ps();
    //                 size_t d = 0;
                    
    //                 // Process head_dim elements (the actual meaningful data)
    //                 for (; d + AVX_FLOAT_COUNT <= head_dim; d += AVX_FLOAT_COUNT) {
    //                     // Access q_atten_in (already has bias applied and is in bfloat16)
    //                     size_t q_base_idx = b * sequence_len_padded * hidden_size_padded + s_q * hidden_size_padded + h * head_dim;
                        
    //                     // Access k_v_atten_in: k data is at [batch_idx * 2, seq, hidden]
    //                     size_t k_batch_offset = (b * 2) * sequence_len_padded * hidden_size_padded;
    //                     size_t k_base_idx = k_batch_offset + s_k * hidden_size_padded + h * head_dim;
                        
    //                     // Load bfloat16 data and convert to float for computation
    //                     __m256i q_bf16 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&q_atten_in[q_base_idx + d]));
    //                     __m256i k_bf16 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&k_v_atten_in[k_base_idx + d]));
                        
    //                     __m512 q_vec = _mm512_cvtpbh_ps(reinterpret_cast<__m256bh>(q_bf16));
    //                     __m512 k_vec = _mm512_cvtpbh_ps(reinterpret_cast<__m256bh>(k_bf16));
                        
    //                     sum_vec = _mm512_fmadd_ps(q_vec, k_vec, sum_vec);
    //                 }
                    
    //                 // Handle remainder elements if head_dim is not divisible by AVX_FLOAT_COUNT
    //                 if (d < head_dim) {
    //                     size_t remainder = head_dim - d;
    //                     __mmask16 mask = (1 << remainder) - 1;
                        
    //                     size_t q_base_idx = b * sequence_len_padded * hidden_size_padded + s_q * hidden_size_padded + h * head_dim;
    //                     size_t k_batch_offset = (b * 2) * sequence_len_padded * hidden_size_padded;
    //                     size_t k_base_idx = k_batch_offset + s_k * hidden_size_padded + h * head_dim;
                        
    //                     __m256i q_bf16 = _mm256_maskz_loadu_epi16(mask, &q_atten_in[q_base_idx + d]);
    //                     __m256i k_bf16 = _mm256_maskz_loadu_epi16(mask, &k_v_atten_in[k_base_idx + d]);
                        
    //                     __m512 q_vec = _mm512_cvtpbh_ps(reinterpret_cast<__m256bh>(q_bf16));
    //                     __m512 k_vec = _mm512_cvtpbh_ps(reinterpret_cast<__m256bh>(k_bf16));
                        
    //                     sum_vec = _mm512_fmadd_ps(q_vec, k_vec, sum_vec);
    //                 }
                    
    //                 float score = _mm512_reduce_add_ps(sum_vec);
    //                 attention_scores[score_head_offset + s_q * sequence_len + s_k] = score * scale;
    //             }
    //         }

    //         // --- 3b. Apply Softmax ---
    //         for (size_t s_q = 0; s_q < sequence_len; ++s_q) {
    //             size_t start_idx = score_head_offset + s_q * sequence_len;
    //             std::vector<float> row(attention_scores.begin() + start_idx, attention_scores.begin() + start_idx + sequence_len);
    //             softmax_inplace(row, overall_min_exp_input, overall_max_exp_input, overall_min_final_val, overall_max_final_val, sum_exp_for_min_final_val, sum_exp_for_max_final_val);
    //             std::copy(row.begin(), row.end(), attention_scores.begin() + start_idx);
    //         }

    //         // --- 3c. Apply Attention to V (Scores * V) using bfloat16 V data ---
    //         for (size_t s_q = 0; s_q < sequence_len; ++s_q) {
    //             size_t d = 0;
                
    //             // Process head_dim elements
    //             for (; d + AVX_FLOAT_COUNT <= head_dim; d += AVX_FLOAT_COUNT) {
    //                 __m512 out_vec = _mm512_setzero_ps();
    //                 for (size_t s_v = 0; s_v < sequence_len; ++s_v) {
    //                     __m512 score_bcast = _mm512_set1_ps(attention_scores[score_head_offset + s_q * sequence_len + s_v]);
                        
    //                     // Access v_data: v data is at [batch_idx * 2 + 1, seq, hidden]
    //                     size_t v_batch_offset = (b * 2 + 1) * sequence_len_padded * hidden_size_padded;
    //                     size_t v_base_idx = v_batch_offset + s_v * hidden_size_padded + h * head_dim;
                        
    //                     __m256i v_bf16 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&k_v_atten_in[v_base_idx + d]));
    //                     __m512 v_vec = _mm512_cvtpbh_ps(reinterpret_cast<__m256bh>(v_bf16));
                        
    //                     out_vec = _mm512_fmadd_ps(score_bcast, v_vec, out_vec);
    //                 }
    //                 // Store directly to concatenated output in padded layout (convert float to bfloat16)
    //                 size_t out_idx = b * sequence_len_padded * hidden_size_padded + s_q * hidden_size_padded + h * head_dim + d;
    //                 __m256bh result_bf16 = _mm512_cvtneps_pbh(out_vec);
    //                 _mm256_storeu_si256(reinterpret_cast<__m256i*>(&concatenated_output[out_idx]), reinterpret_cast<__m256i>(result_bf16));
    //             }
                
    //             // Handle remainder elements
    //             if (d < head_dim) {
    //                 size_t remainder = head_dim - d;
    //                 __mmask16 mask = (1 << remainder) - 1;
    //                 __m512 out_vec = _mm512_setzero_ps();
    //                 for (size_t s_v = 0; s_v < sequence_len; ++s_v) {
    //                     __m512 score_bcast = _mm512_set1_ps(attention_scores[score_head_offset + s_q * sequence_len + s_v]);
                        
    //                     size_t v_batch_offset = (b * 2 + 1) * sequence_len_padded * hidden_size_padded;
    //                     size_t v_base_idx = v_batch_offset + s_v * hidden_size_padded + h * head_dim;
                        
    //                     __m256i v_bf16 = _mm256_maskz_loadu_epi16(mask, &k_v_atten_in[v_base_idx + d]);
    //                     __m512 v_vec = _mm512_cvtpbh_ps(reinterpret_cast<__m256bh>(v_bf16));
                        
    //                     out_vec = _mm512_fmadd_ps(score_bcast, v_vec, out_vec);
    //                 }
    //                 size_t out_idx = b * sequence_len_padded * hidden_size_padded + s_q * hidden_size_padded + h * head_dim + d;
    //                 __m256bh result_bf16 = _mm512_cvtneps_pbh(out_vec);
                    
    //                 float temp_values[AVX_FLOAT_COUNT];
    //                 _mm512_storeu_ps(temp_values, out_vec);
    //                 for (size_t i = 0; i < remainder; ++i) {
    //                     concatenated_output[out_idx + i] = static_cast<std::bfloat16_t>(temp_values[i]);
    //                 }
    //             }
    //         }
    //     }
    // }

    // std::cout << "Overall largest value into std::exp: " << overall_max_exp_input << std::endl;
    // std::cout << "Overall smallest value into std::exp: " << overall_min_exp_input << std::endl;
    // std::cout << "Overall largest vec[i]/sum_exp: " << overall_max_final_val << " (sum_exp: " << sum_exp_for_max_final_val << ")" << std::endl;
    // std::cout << "Overall smallest vec[i]/sum_exp: " << overall_min_final_val << " (sum_exp: " << sum_exp_for_min_final_val << ")" << std::endl;



    auto flash_attention_end = std::chrono::high_resolution_clock::now();
    if(print_details){
        std::cout << "Time taken for Flash Attention: "
                << std::chrono::duration_cast<std::chrono::milliseconds>(flash_attention_end - flash_attention_start).count()
                << " ms" << std::endl;        
    }


    // check if nan value exist in concatenated_output
    for(int i = 0; i < concatenated_output.size(); i++){
        if(std::isnan(concatenated_output[i])){
            // print if is -nan or positive nan
            if(std::signbit(concatenated_output[i])){
                std::cout << "-NaN found in concatenated_output at index: " << i << std::endl;
            } else {
                std::cout << "NaN found in concatenated_output at index: " << i << std::endl;
            }
            std::exit(1);
        }
    }

    // --- 4. Final Linear Projection ---

    // --- 4.1. Pure Matrix Multiplication ---
    // A temporary buffer to store the result of the matrix multiplication without the bias.
    // It uses the same padded layout as the final hidden_states for consistent indexing.

    buffer<std::bfloat16_t> out_hidden_states_bo = out_project_mm.create_bo_buffer<std::bfloat16_t>(batch_size * sequence_len_padded * hidden_size_padded, 3);
    buffer<std::bfloat16_t> out_weight_bo = out_project_mm.create_bo_buffer<std::bfloat16_t>(hidden_size_padded * hidden_size_padded, 4);
    buffer<float> projected_output = out_project_mm.create_bo_buffer<float>(batch_size * sequence_len_padded * hidden_size_padded, 5);

    // Copy concatenated output directly to NPU buffer (already in correct padded layout)
    memcpy(out_hidden_states_bo.data(), concatenated_output.data(), batch_size * sequence_len_padded * hidden_size_padded * sizeof(std::bfloat16_t));
    memcpy(out_weight_bo.data(), out_weight, hidden_size_padded * hidden_size_padded * sizeof(std::bfloat16_t));


    //NOTEL runtime sequence is pregenerated before hand
    out_hidden_states_bo.sync_to_device();
    out_weight_bo.sync_to_device();
    out_project_mm(out_hidden_states_bo, out_weight_bo, projected_output);
    projected_output.sync_from_device();


    // check if nan exist in projected_output
    for(int i = 0; i < projected_output.size(); i++){
        if(std::isnan(projected_output[i])){
            std::cout << "NaN found in projected_output at index: " << i << std::endl;
            std::exit(1);
        }
    }

    // --- 4.2. Add Bias to output vector.
    auto start_add_bias_cast_store = std::chrono::high_resolution_clock::now();
    add_bias_cast_store_avx512(
        projected_output.data(),
        out_bias,
        hidden_states,
        batch_size,
        sequence_len,
        sequence_len_padded,
        hidden_size,
        hidden_size_padded
    );  

    // check if nan exist in hidden_states
    for(int i = 0; i < batch_size*sequence_len_padded*hidden_size_padded; i++){
        if(std::isnan(static_cast<float>(hidden_states[i]))){
            std::cout << "NaN found in hidden_states at index: " << i << std::endl;
            std::exit(1);
        }
    }
    auto end_add_bias_cast_store = std::chrono::high_resolution_clock::now();
    if(print_details){
        std::cout << "Time taken for add bias in output projection: "
                << std::chrono::duration_cast<std::chrono::milliseconds>(end_add_bias_cast_store - start_add_bias_cast_store).count()
                << " ms" << std::endl;
    }


}


