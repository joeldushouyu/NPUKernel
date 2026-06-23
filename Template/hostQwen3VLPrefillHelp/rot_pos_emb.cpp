#include "rot_pos_emb.hpp"
#include <vector>
#include <cmath>
#include <algorithm>
#include <cstdint>
#include <stdfloat>
#include <cstring>
#include "qwen3_vision_prefill_helper.hpp"

#include <immintrin.h>

std::vector<float> generate_rotary_freq_table(
    int32_t seqlen,
    int32_t dim,
    float theta
) {
    // Generate inverse frequencies: inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
    // torch.arange(0, dim, 2) creates [0, 2, 4, ..., dim-2] with length dim/2
    int32_t inv_freq_len = dim / 2;
    std::vector<float> inv_freq(inv_freq_len);
    
#ifdef __AVX512F__
    // AVX-512 optimized version for computing inverse frequencies
    __m512 v_dim = _mm512_set1_ps(static_cast<float>(dim));
    
    int32_t i = 0;
    // Process 16 elements at a time with AVX-512
    for (; i + 15 < inv_freq_len; i += 16) {
        // Create indices: [i*2, (i+1)*2, (i+2)*2, ..., (i+15)*2]
        __m512 indices = _mm512_setr_ps(
            (i+0)*2.0f, (i+1)*2.0f, (i+2)*2.0f, (i+3)*2.0f,
            (i+4)*2.0f, (i+5)*2.0f, (i+6)*2.0f, (i+7)*2.0f,
            (i+8)*2.0f, (i+9)*2.0f, (i+10)*2.0f, (i+11)*2.0f,
            (i+12)*2.0f, (i+13)*2.0f, (i+14)*2.0f, (i+15)*2.0f
        );
        
        // exponent = indices / dim
        __m512 exponent = _mm512_div_ps(indices, v_dim);
        
        // inv_freq[i:i+16] = 1.0 / (theta ** exponent)
        // Using exp(exponent * log(theta)) for pow
        __m512 log_theta = _mm512_set1_ps(std::log(theta));
        __m512 exp_arg = _mm512_mul_ps(exponent, log_theta);
        
        // AVX-512 doesn't have native exp, so we use a fast approximation or scalar fallback
        float temp[16];
        _mm512_storeu_ps(temp, exp_arg);
        for (int j = 0; j < 16; ++j) {
            inv_freq[i + j] = 1.0f / std::exp(temp[j]);
        }
    }
    
    // Handle remaining elements
    for (; i < inv_freq_len; ++i) {
        float exponent = static_cast<float>(i * 2) / static_cast<float>(dim);
        inv_freq[i] = 1.0f / std::pow(theta, exponent);
    }
#else
    // Scalar fallback
    for (int32_t i = 0; i < inv_freq_len; ++i) {
        float exponent = static_cast<float>(i * 2) / static_cast<float>(dim);
        inv_freq[i] = 1.0f / std::pow(theta, exponent);
    }
#endif

    // Generate sequence positions: seq = torch.arange(seqlen)
    // Compute outer product: freqs = torch.outer(seq, inv_freq)
    // Result shape: [seqlen, inv_freq_len] = [seqlen, dim/2]
    std::vector<float> freqs(seqlen * inv_freq_len);
    
#ifdef __AVX512F__
    // AVX-512 optimized outer product
    for (int32_t pos = 0; pos < seqlen; ++pos) {
        __m512 v_pos = _mm512_set1_ps(static_cast<float>(pos));
        int32_t d = 0;
        
        // Process 16 elements at a time
        for (; d + 15 < inv_freq_len; d += 16) {
            __m512 v_inv_freq = _mm512_loadu_ps(&inv_freq[d]);
            __m512 result = _mm512_mul_ps(v_pos, v_inv_freq);
            _mm512_storeu_ps(&freqs[pos * inv_freq_len + d], result);
        }
        
        // Handle remaining elements
        for (; d < inv_freq_len; ++d) {
            freqs[pos * inv_freq_len + d] = static_cast<float>(pos) * inv_freq[d];
        }
    }
#else
    // Scalar fallback
    for (int32_t pos = 0; pos < seqlen; ++pos) {
        for (int32_t d = 0; d < inv_freq_len; ++d) {
            freqs[pos * inv_freq_len + d] = static_cast<float>(pos) * inv_freq[d];
        }
    }
#endif

    return freqs;
}

std::vector<float> rot_pos_emb_float(
    const std::vector<std::vector<int32_t>>& grid_thw,
    int32_t spatial_merge_size,
    int32_t rot_dim,
    float theta
) {
    // Find max_hw from grid_thw (max of height and width across all images)
    int32_t max_hw = 0;
    for (const auto& thw : grid_thw) {
        max_hw = std::max(max_hw, std::max(thw[1], thw[2]));
    }

    // Generate frequency table: freq_table = self.rotary_pos_emb(max_hw)
    // The rot_dim passed here is head_dim/2, so freq table should be [max_hw, rot_dim/2]
    std::vector<float> freq_table = generate_rotary_freq_table(max_hw, rot_dim, theta);
    int32_t freq_dim = rot_dim / 2;  // Actual dimension of freq_table per position
    
    // Calculate total number of tokens
    size_t total_tokens = 0;
    for (const auto& thw : grid_thw) {
        int32_t t = thw[0];
        int32_t h = thw[1];
        int32_t w = thw[2];
        total_tokens += static_cast<size_t>(t) * h * w;
    }

    // Allocate position IDs array: [total_tokens, 2] for (row, col) coordinates
    std::vector<std::pair<int32_t, int32_t>> pos_ids(total_tokens);

    size_t offset = 0;
    for (const auto& thw : grid_thw) {
        int32_t num_frames = thw[0];
        int32_t height = thw[1];
        int32_t width = thw[2];

        int32_t merged_h = height / spatial_merge_size;
        int32_t merged_w = width / spatial_merge_size;

        // Generate position coordinates for one frame
        // We compute full-resolution positions by expanding block indices
        std::vector<std::pair<int32_t, int32_t>> coords;
        coords.reserve(static_cast<size_t>(height) * width);

        // Iterate over blocks and intra-block positions
        for (int32_t block_h = 0; block_h < merged_h; ++block_h) {
            for (int32_t block_w = 0; block_w < merged_w; ++block_w) {
                for (int32_t intra_h = 0; intra_h < spatial_merge_size; ++intra_h) {
                    for (int32_t intra_w = 0; intra_w < spatial_merge_size; ++intra_w) {
                        int32_t row_idx = block_h * spatial_merge_size + intra_h;
                        int32_t col_idx = block_w * spatial_merge_size + intra_w;
                        coords.push_back({row_idx, col_idx});
                    }
                }
            }
        }

        // Repeat coordinates for multiple frames
        size_t hw_size = coords.size();
        for (int32_t frame = 0; frame < num_frames; ++frame) {
            for (size_t i = 0; i < hw_size; ++i) {
                pos_ids[offset++] = coords[i];
            }
        }
    }

    // Lookup embeddings from frequency table (float version)
    // In Python: embeddings = freq_table[pos_ids] where pos_ids is [total_tokens, 2]
    // freq_table is [max_hw, freq_dim] where freq_dim = rot_dim/2
    // This creates [total_tokens, 2, freq_dim], then flatten(1) -> [total_tokens, 2*freq_dim] = [total_tokens, rot_dim]
    // The data is concatenated: [row[0], row[1], ..., row[freq_dim-1], col[0], col[1], ..., col[freq_dim-1]]
    
    std::vector<float> embeddings(total_tokens * rot_dim);

#ifdef __AVX512F__
    // AVX-512 optimized embedding lookup
    for (size_t token_idx = 0; token_idx < total_tokens; ++token_idx) {
        int32_t row_pos = pos_ids[token_idx].first;
        int32_t col_pos = pos_ids[token_idx].second;

        int32_t d = 0;
        // Process 16 elements at a time for row embeddings
        for (; d + 15 < freq_dim; d += 16) {
            // Load row embeddings (float)
            __m512 row_emb = _mm512_loadu_ps(&freq_table[row_pos * freq_dim + d]);
            // Load col embeddings (float)
            __m512 col_emb = _mm512_loadu_ps(&freq_table[col_pos * freq_dim + d]);
            
            // Store row embeddings
            _mm512_storeu_ps(&embeddings[token_idx * rot_dim + d], row_emb);
            // Store col embeddings
            _mm512_storeu_ps(&embeddings[token_idx * rot_dim + freq_dim + d], col_emb);
        }
        
        // Handle remaining elements
        for (; d < freq_dim; ++d) {
            float row_emb = freq_table[row_pos * freq_dim + d];
            float col_emb = freq_table[col_pos * freq_dim + d];
            embeddings[token_idx * rot_dim + d] = row_emb;
            embeddings[token_idx * rot_dim + freq_dim + d] = col_emb;
        }
    }
#else
    // Scalar fallback
    for (size_t token_idx = 0; token_idx < total_tokens; ++token_idx) {
        int32_t row_pos = pos_ids[token_idx].first;
        int32_t col_pos = pos_ids[token_idx].second;

        // Copy row embeddings first, then col embeddings (matching Python's flatten behavior)
        for (int32_t d = 0; d < freq_dim; ++d) {
            float row_emb = freq_table[row_pos * freq_dim + d];
            float col_emb = freq_table[col_pos * freq_dim + d];
            embeddings[token_idx * rot_dim + d] = row_emb;
            embeddings[token_idx * rot_dim + freq_dim + d] = col_emb;
        }
    }
#endif

    return embeddings;
}




void cos_sine_pose_emb(
    const std::vector<float> &rotary_emb,
    std::vector<float> &cos_emb,
    std::vector<float> &sin_emb
) {
    // rotary_emb is [seq_len, rot_dim] where rot_dim = head_dim / 2 = 32
    // stored as flattened 1D array: total_elements = seq_len * rot_dim
    // We need to concatenate each row with itself: [seq_len, rot_dim * 2] = [seq_len, 64]
    // Then compute cos and sin
    
    constexpr int32_t rot_dim = QWEN3_VISION_HEAD_DIM/2;  // QWEN3_VISION_HEAD_DIM / 2
    constexpr int32_t output_dim = QWEN3_VISION_HEAD_DIM;  // QWEN3_VISION_HEAD_DIM
    
    size_t total_elements = rotary_emb.size();
    int32_t seq_len = total_elements / rot_dim;
    
    // Ensure output vectors are properly sized
    cos_emb.resize(seq_len * output_dim);
    sin_emb.resize(seq_len * output_dim);
    
    // Process each sequence position (row)
    for (int32_t seq_idx = 0; seq_idx < seq_len; ++seq_idx) {
        const float* input_row = &rotary_emb[seq_idx * rot_dim];
        float* cos_output_row = &cos_emb[seq_idx * output_dim];
        float* sin_output_row = &sin_emb[seq_idx * output_dim];
        
#ifdef __AVX512F__
        // AVX-512 optimized version for this row
        int32_t i = 0;
        
        // Process 16 elements at a time
        for (; i + 15 < rot_dim; i += 16) {
            // Load 16 float values from input row
            __m512 float_vals = _mm512_loadu_ps(&input_row[i]);
            
            // Compute cosine and sine
            #ifdef __SVML__
            __m512 cos_vals = _mm512_cos_ps(float_vals);
            __m512 sin_vals = _mm512_sin_ps(float_vals);
            #else
            // Fallback: compute using scalar math
            float temp_val[16];
            float cos_temp[16], sin_temp[16];
            _mm512_storeu_ps(temp_val, float_vals);
            for (int j = 0; j < 16; ++j) {
                cos_temp[j] = std::cos(temp_val[j]);
                sin_temp[j] = std::sin(temp_val[j]);
            }
            __m512 cos_vals = _mm512_loadu_ps(cos_temp);
            __m512 sin_vals = _mm512_loadu_ps(sin_temp);
            #endif
            
            // Store to BOTH first and second half of output (as float)
            // Store to first half [0:32]
            _mm512_storeu_ps(&cos_output_row[i], cos_vals);
            _mm512_storeu_ps(&sin_output_row[i], sin_vals);
            
            // Store to second half [32:64] - duplicate
            _mm512_storeu_ps(&cos_output_row[rot_dim + i], cos_vals);
            _mm512_storeu_ps(&sin_output_row[rot_dim + i], sin_vals);
        }
        
        // Handle remaining elements
        for (; i < rot_dim; ++i) {
            float val = input_row[i];
            float cos_val = std::cos(val);
            float sin_val = std::sin(val);
            
            // Store to first half
            cos_output_row[i] = cos_val;
            sin_output_row[i] = sin_val;
            
            // Store to second half (duplicate)
            cos_output_row[rot_dim + i] = cos_val;
            sin_output_row[rot_dim + i] = sin_val;
        }
#else
        // Scalar fallback for this row
        for (int32_t i = 0; i < rot_dim; ++i) {
            float val = input_row[i];
            float cos_val = std::cos(val);
            float sin_val = std::sin(val);
            
            // Store to first half
            cos_output_row[i] = cos_val;
            sin_output_row[i] = sin_val;
            
            // Store to second half (duplicate)
            cos_output_row[rot_dim + i] = cos_val;
            sin_output_row[rot_dim + i] = sin_val;
        }
#endif
    }
}




/**
 * Apply rotary position embeddings to Q and K in-place within mm_res buffer (float cos/sin version).
 * 
 * @param mm_res_ptr Pointer to row-major matrix of shape [seq_len_padded, 3*hidden_size]
 *                   containing concatenated Q, K, V where each row is [Q|K|V]
 * @param cos_emb_ptr Pointer to cosine embeddings of shape [seq_len, head_dim] (float)
 * @param sin_emb_ptr Pointer to sine embeddings of shape [seq_len, head_dim] (float)
 * @param seq_len Actual sequence length (without padding)
 * @param seq_len_padded Padded sequence length (for memory layout)
 * @param hidden_size Hidden dimension size (1024 for Qwen3-VL)
 * @param num_heads Number of attention heads (16 for Qwen3-VL)
 */
void apply_rotary_pos_emb_vision_inplace(
    std::bfloat16_t* mm_res_ptr,
    const float* cos_emb_ptr,
    const float* sin_emb_ptr,
    int seq_len,
    int seq_len_padded,
    int hidden_size,
    int num_heads
) {
    const int head_dim = hidden_size / num_heads;
    const int half_head_dim = head_dim / 2;
    
    // Process each sequence position
    for (int s = 0; s < seq_len; ++s) {
        // Pointer to current row in mm_res: [Q|K|V]
        std::bfloat16_t* row_ptr = mm_res_ptr + s * (3 * hidden_size);
        
        // Pointers to Q, K, V within the row
        std::bfloat16_t* q_ptr = row_ptr;                    // First hidden_size elements
        std::bfloat16_t* k_ptr = row_ptr + hidden_size;      // Next hidden_size elements
        // V is at row_ptr + 2*hidden_size, but we don't modify it
        
        // Pointer to cos/sin for current sequence position (float)
        const float* cos_ptr = cos_emb_ptr + s * head_dim;
        const float* sin_ptr = sin_emb_ptr + s * head_dim;
        
        // Apply rotary embeddings to each head in Q and K
        for (int h = 0; h < num_heads; ++h) {
            std::bfloat16_t* q_head = q_ptr + h * head_dim;
            std::bfloat16_t* k_head = k_ptr + h * head_dim;
            
            // Apply rotation: rotate_half operation
            // x_rotated = (x * cos) + (rotate_half(x) * sin)
            // where rotate_half swaps and negates: [x0, x1, ...] -> [-x_{d/2}, -x_{d/2+1}, ..., x0, x1, ...]
            
#ifdef __AVX512F__
            int d = 0;
            // Process 16 elements at a time with AVX-512
            for (; d + 15 < half_head_dim; d += 16) {
                int d1_start = d;
                int d2_start = d + half_head_dim;
                
                // Load Q values from first and second half
                #ifdef __AVX512BF16__
                __m256i q1_bf16_raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&q_head[d1_start]));
                __m256i q2_bf16_raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&q_head[d2_start]));
                __m512 q1_f32 = _mm512_cvtpbh_ps(reinterpret_cast<__m256bh>(q1_bf16_raw));
                __m512 q2_f32 = _mm512_cvtpbh_ps(reinterpret_cast<__m256bh>(q2_bf16_raw));
                
                // Load K values from first and second half
                __m256i k1_bf16_raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&k_head[d1_start]));
                __m256i k2_bf16_raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&k_head[d2_start]));
                __m512 k1_f32 = _mm512_cvtpbh_ps(reinterpret_cast<__m256bh>(k1_bf16_raw));
                __m512 k2_f32 = _mm512_cvtpbh_ps(reinterpret_cast<__m256bh>(k2_bf16_raw));
                #else
                // Manual bfloat16 to float conversion
                float q1_temp[16], q2_temp[16], k1_temp[16], k2_temp[16];
                
                for (int i = 0; i < 16; ++i) {
                    q1_temp[i] = static_cast<float>(q_head[d1_start + i]);
                    q2_temp[i] = static_cast<float>(q_head[d2_start + i]);
                    k1_temp[i] = static_cast<float>(k_head[d1_start + i]);
                    k2_temp[i] = static_cast<float>(k_head[d2_start + i]);
                }
                
                __m512 q1_f32 = _mm512_loadu_ps(q1_temp);
                __m512 q2_f32 = _mm512_loadu_ps(q2_temp);
                __m512 k1_f32 = _mm512_loadu_ps(k1_temp);
                __m512 k2_f32 = _mm512_loadu_ps(k2_temp);
                #endif
                
                // Load cos/sin values (already float)
                __m512 cos_f32 = _mm512_loadu_ps(&cos_ptr[d]);
                __m512 sin_f32 = _mm512_loadu_ps(&sin_ptr[d]);
                
                // Apply rotary embedding to Q
                // q_new_1 = q1 * cos - q2 * sin
                // q_new_2 = q2 * cos + q1 * sin
                __m512 q_new_1 = _mm512_fmsub_ps(q1_f32, cos_f32, _mm512_mul_ps(q2_f32, sin_f32));
                __m512 q_new_2 = _mm512_fmadd_ps(q2_f32, cos_f32, _mm512_mul_ps(q1_f32, sin_f32));
                
                // Apply rotary embedding to K
                __m512 k_new_1 = _mm512_fmsub_ps(k1_f32, cos_f32, _mm512_mul_ps(k2_f32, sin_f32));
                __m512 k_new_2 = _mm512_fmadd_ps(k2_f32, cos_f32, _mm512_mul_ps(k1_f32, sin_f32));
                
                // Convert back to bfloat16 and store
                #ifdef __AVX512BF16__
                __m256bh q_new_1_bf16 = _mm512_cvtneps_pbh(q_new_1);
                __m256bh q_new_2_bf16 = _mm512_cvtneps_pbh(q_new_2);
                __m256bh k_new_1_bf16 = _mm512_cvtneps_pbh(k_new_1);
                __m256bh k_new_2_bf16 = _mm512_cvtneps_pbh(k_new_2);
                
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(&q_head[d1_start]), reinterpret_cast<__m256i>(q_new_1_bf16));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(&q_head[d2_start]), reinterpret_cast<__m256i>(q_new_2_bf16));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(&k_head[d1_start]), reinterpret_cast<__m256i>(k_new_1_bf16));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(&k_head[d2_start]), reinterpret_cast<__m256i>(k_new_2_bf16));
                #else
                // Manual float to bfloat16 conversion
                float q_new_1_temp[16], q_new_2_temp[16], k_new_1_temp[16], k_new_2_temp[16];
                _mm512_storeu_ps(q_new_1_temp, q_new_1);
                _mm512_storeu_ps(q_new_2_temp, q_new_2);
                _mm512_storeu_ps(k_new_1_temp, k_new_1);
                _mm512_storeu_ps(k_new_2_temp, k_new_2);
                
                for (int i = 0; i < 16; ++i) {
                    q_head[d1_start + i] = std::bfloat16_t(q_new_1_temp[i]);
                    q_head[d2_start + i] = std::bfloat16_t(q_new_2_temp[i]);
                    k_head[d1_start + i] = std::bfloat16_t(k_new_1_temp[i]);
                    k_head[d2_start + i] = std::bfloat16_t(k_new_2_temp[i]);
                }
                #endif
            }
            
            // Handle remaining elements
            for (; d < half_head_dim; ++d) {
#else
            // Scalar fallback
            for (int d = 0; d < half_head_dim; ++d) {
#endif
                int d1 = d;
                int d2 = d + half_head_dim;
                
                // Convert to float for computation
                float q1 = static_cast<float>(q_head[d1]);
                float q2 = static_cast<float>(q_head[d2]);
                float k1 = static_cast<float>(k_head[d1]);
                float k2 = static_cast<float>(k_head[d2]);
                
                // cos/sin are already float
                float cos_val = cos_ptr[d];
                float sin_val = sin_ptr[d];
                
                // Apply rotary embedding to Q
                // q_embed[d1] = q[d1] * cos - q[d2] * sin
                // q_embed[d2] = q[d2] * cos + q[d1] * sin
                float q_new_1 = q1 * cos_val - q2 * sin_val;
                float q_new_2 = q2 * cos_val + q1 * sin_val;
                
                // Apply rotary embedding to K
                float k_new_1 = k1 * cos_val - k2 * sin_val;
                float k_new_2 = k2 * cos_val + k1 * sin_val;
                
                // Write back
                q_head[d1] = static_cast<std::bfloat16_t>(q_new_1);
                q_head[d2] = static_cast<std::bfloat16_t>(q_new_2);
                k_head[d1] = static_cast<std::bfloat16_t>(k_new_1);
                k_head[d2] = static_cast<std::bfloat16_t>(k_new_2);
            }
        }
    }
}

