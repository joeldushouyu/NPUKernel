#include "vision_attention.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdint>
#include <immintrin.h> // For AVX-512 intrinsics
#include <limits>
#include <vector>
#include <bit>

// SVML library for _mm512_exp_ps
#ifdef __INTEL_COMPILER
#include <svml_intrin.h>
#endif

// Fallback exp implementation for non-Intel compilers
#ifndef __INTEL_COMPILER
inline __m512 _mm512_exp_ps(__m512 x) {
    alignas(64) float vals[16];
    _mm512_store_ps(vals, x);
    for (int i = 0; i < 16; i++) {
        vals[i] = std::exp(vals[i]);
    }
    return _mm512_load_ps(vals);
}
#endif

// Helper: Convert bfloat16 to float32 for AVX-512 processing
inline __m512 cvt_bf16_to_fp32_avx512(__m256i bf16_vec) {
    // BF16 to FP32: shift left by 16 bits to get upper 16 bits of FP32
    __m512i bf16_extended = _mm512_cvtepu16_epi32(bf16_vec);
    __m512i fp32_bits = _mm512_slli_epi32(bf16_extended, 16);
    return _mm512_castsi512_ps(fp32_bits);
}

// Helper: Convert float32 to bfloat16 for AVX-512 processing
inline __m256i cvt_fp32_to_bf16_avx512(__m512 fp32_vec) {
    // FP32 to BF16: round and take upper 16 bits
    __m512i fp32_bits = _mm512_castps_si512(fp32_vec);
    __m512i rounded = _mm512_add_epi32(fp32_bits, _mm512_set1_epi32(0x8000));
    __m512i shifted = _mm512_srli_epi32(rounded, 16);
    return _mm512_cvtepi32_epi16(shifted);
}

// AVX-512 horizontal sum for 16 floats
inline float avx512_reduce_add_ps(__m512 v) {
    __m256 low = _mm512_castps512_ps256(v);
    __m256 high = _mm512_extractf32x8_ps(v, 1);
    __m256 sum256 = _mm256_add_ps(low, high);
    __m128 low128 = _mm256_castps256_ps128(sum256);
    __m128 high128 = _mm256_extractf128_ps(sum256, 1);
    __m128 sum128 = _mm_add_ps(low128, high128);
    sum128 = _mm_hadd_ps(sum128, sum128);
    sum128 = _mm_hadd_ps(sum128, sum128);
    return _mm_cvtss_f32(sum128);
}

void repeat_kv(
    const std::bfloat16_t* kv,
    int num_kv_heads,
    int num_query_heads,
    int seq_len,
    int head_dim,
    std::bfloat16_t* output
) {
    int n_rep = num_query_heads / num_kv_heads;
    
    if (n_rep == 1) {
        // No repetition needed, just copy
        std::memcpy(output, kv, num_kv_heads * seq_len * head_dim * sizeof(std::bfloat16_t));
        return;
    }
    
    // Repeat each KV head n_rep times
    for (int kv_head = 0; kv_head < num_kv_heads; ++kv_head) {
        for (int rep = 0; rep < n_rep; ++rep) {
            int out_head = kv_head * n_rep + rep;
            for (int s = 0; s < seq_len; ++s) {
                std::memcpy(
                    output + (out_head * seq_len + s) * head_dim,
                    kv + (kv_head * seq_len + s) * head_dim,
                    head_dim * sizeof(std::bfloat16_t)
                );
            }
        }
    }
}

void softmax_last_dim(
    const std::bfloat16_t* input,
    std::bfloat16_t* output,
    int outer_dim,
    int inner_dim
) {
    constexpr int SIMD_WIDTH = 16; // AVX-512 processes 16 bf16 values at a time
    
    for (int i = 0; i < outer_dim; ++i) {
        const std::bfloat16_t* row_in = input + i * inner_dim;
        std::bfloat16_t* row_out = output + i * inner_dim;
        
        // Find max for numerical stability using AVX-512
        float max_val = -std::numeric_limits<float>::infinity();
        int j = 0;
        
        __m512 max_vec = _mm512_set1_ps(-std::numeric_limits<float>::infinity());
        for (; j + SIMD_WIDTH <= inner_dim; j += SIMD_WIDTH) {
            __m256i bf16_vec = _mm256_loadu_si256((__m256i*)(row_in + j));
            __m512 fp32_vec = cvt_bf16_to_fp32_avx512(bf16_vec);
            max_vec = _mm512_max_ps(max_vec, fp32_vec);
        }
        max_val = _mm512_reduce_max_ps(max_vec);
        
        // Handle remaining elements
        for (; j < inner_dim; ++j) {
            uint16_t bf16_bits = std::bit_cast<uint16_t>(row_in[j]);
            uint32_t fp32_bits = static_cast<uint32_t>(bf16_bits) << 16;
            float val = std::bit_cast<float>(fp32_bits);
            max_val = std::max(max_val, val);
        }
        
        // Compute exp and sum using AVX-512
        float sum = 0.0f;
        j = 0;
        
        __m512 max_broadcast = _mm512_set1_ps(max_val);
        __m512 sum_vec = _mm512_setzero_ps();
        
        for (; j + SIMD_WIDTH <= inner_dim; j += SIMD_WIDTH) {
            __m256i bf16_vec = _mm256_loadu_si256((__m256i*)(row_in + j));
            __m512 fp32_vec = cvt_bf16_to_fp32_avx512(bf16_vec);
            __m512 exp_vec = _mm512_exp_ps(_mm512_sub_ps(fp32_vec, max_broadcast));
            sum_vec = _mm512_add_ps(sum_vec, exp_vec);
            
            // Store exp values
            __m256i bf16_result = cvt_fp32_to_bf16_avx512(exp_vec);
            _mm256_storeu_si256((__m256i*)(row_out + j), bf16_result);
        }
        sum = _mm512_reduce_add_ps(sum_vec);
        
        // Handle remaining elements
        for (; j < inner_dim; ++j) {
            uint16_t bf16_bits = std::bit_cast<uint16_t>(row_in[j]);
            uint32_t fp32_bits = static_cast<uint32_t>(bf16_bits) << 16;
            float val = std::bit_cast<float>(fp32_bits);
            float exp_val = std::exp(val - max_val);
            sum += exp_val;
            
            // Convert back to bf16
            uint32_t exp_bits = std::bit_cast<uint32_t>(exp_val);
            uint16_t bf16_result = static_cast<uint16_t>((exp_bits + 0x8000) >> 16);
            row_out[j] = std::bit_cast<std::bfloat16_t>(bf16_result);
        }
        
        // Normalize using AVX-512
        float inv_sum = 1.0f / sum;
        j = 0;
        
        __m512 inv_sum_broadcast = _mm512_set1_ps(inv_sum);
        
        for (; j + SIMD_WIDTH <= inner_dim; j += SIMD_WIDTH) {
            __m256i bf16_vec = _mm256_loadu_si256((__m256i*)(row_out + j));
            __m512 fp32_vec = cvt_bf16_to_fp32_avx512(bf16_vec);
            __m512 normalized = _mm512_mul_ps(fp32_vec, inv_sum_broadcast);
            __m256i bf16_result = cvt_fp32_to_bf16_avx512(normalized);
            _mm256_storeu_si256((__m256i*)(row_out + j), bf16_result);
        }
        
        // Handle remaining elements
        for (; j < inner_dim; ++j) {
            uint16_t bf16_bits = std::bit_cast<uint16_t>(row_out[j]);
            uint32_t fp32_bits = static_cast<uint32_t>(bf16_bits) << 16;
            float val = std::bit_cast<float>(fp32_bits);
            float normalized = val * inv_sum;
            
            uint32_t norm_bits = std::bit_cast<uint32_t>(normalized);
            uint16_t bf16_result = static_cast<uint16_t>((norm_bits + 0x8000) >> 16);
            row_out[j] = std::bit_cast<std::bfloat16_t>(bf16_result);
        }
    }
}

void eager_attention_forward_vision(
    const std::bfloat16_t* qkv_interleaved,
    int seq_len,
    int seq_len_padded,
    int hidden_size,
    int num_heads,
    float scaling,
    std::bfloat16_t* output,
    float dropout
) {
    const int head_dim = hidden_size / num_heads;
    const int num_key_value_groups = 1; // For standard multi-head attention
    
    // Allocate temporary buffers
    std::vector<std::bfloat16_t> query_states(seq_len * num_heads * head_dim);
    std::vector<std::bfloat16_t> key_states(seq_len * num_heads * head_dim);
    std::vector<std::bfloat16_t> value_states(seq_len * num_heads * head_dim);
    
    // Extract Q, K, V from interleaved buffer
    // Input layout: [seq_len_padded, 3*hidden_size]
    // where 3*hidden_size = [Q(all heads), K(all heads), V(all heads)]
    // Python: qkv(hidden).reshape(seq, 3, num_heads, head_dim).permute(1,0,2,3).unbind(0)
    // gives Q,K,V each of shape [seq, num_heads, head_dim]
    
    for (int s = 0; s < seq_len; ++s) {
        const std::bfloat16_t* qkv_row = qkv_interleaved + s * 3 * hidden_size;
        
        // Extract Q, K, V for this sequence position
        // Q: first hidden_size elements, K: next hidden_size, V: last hidden_size
        const std::bfloat16_t* q = qkv_row + 0 * hidden_size;
        const std::bfloat16_t* k = qkv_row + 1 * hidden_size;
        const std::bfloat16_t* v = qkv_row + 2 * hidden_size;
        
        // Store in [num_heads, seq_len, head_dim] layout
        // Input q has [num_heads, head_dim] for this sequence position
        for (int h = 0; h < num_heads; ++h) {
            std::memcpy(
                query_states.data() + (h * seq_len + s) * head_dim,
                q + h * head_dim,
                head_dim * sizeof(std::bfloat16_t)
            );
            std::memcpy(
                key_states.data() + (h * seq_len + s) * head_dim,
                k + h * head_dim,
                head_dim * sizeof(std::bfloat16_t)
            );
            std::memcpy(
                value_states.data() + (h * seq_len + s) * head_dim,
                v + h * head_dim,
                head_dim * sizeof(std::bfloat16_t)
            );
        }
    }
    
    // Repeat K, V for grouped query attention (though for vision it's typically 1:1)
    std::vector<std::bfloat16_t> key_states_repeated(num_heads * seq_len * head_dim);
    std::vector<std::bfloat16_t> value_states_repeated(num_heads * seq_len * head_dim);
    
    repeat_kv(
        key_states.data(),
        num_heads / num_key_value_groups,
        num_heads,
        seq_len,
        head_dim,
        key_states_repeated.data()
    );
    
    repeat_kv(
        value_states.data(),
        num_heads / num_key_value_groups,
        num_heads,
        seq_len,
        head_dim,
        value_states_repeated.data()
    );
    
    // Compute attention weights: Q @ K.T * scaling
    // Shape: [num_heads, seq_len, seq_len]
    std::vector<std::bfloat16_t> attn_weights(num_heads * seq_len * seq_len);
    constexpr int SIMD_WIDTH = 16;
    
    for (int h = 0; h < num_heads; ++h) {
        for (int i = 0; i < seq_len; ++i) {
            for (int j = 0; j < seq_len; ++j) {
                float sum = 0.0f;
                
                const std::bfloat16_t* q_vec = query_states.data() + (h * seq_len + i) * head_dim;
                const std::bfloat16_t* k_vec = key_states_repeated.data() + (h * seq_len + j) * head_dim;
                
                // AVX-512 dot product
                int d = 0;
                __m512 sum_vec = _mm512_setzero_ps();
                
                for (; d + SIMD_WIDTH <= head_dim; d += SIMD_WIDTH) {
                    __m256i q_bf16 = _mm256_loadu_si256((__m256i*)(q_vec + d));
                    __m256i k_bf16 = _mm256_loadu_si256((__m256i*)(k_vec + d));
                    
                    __m512 q_fp32 = cvt_bf16_to_fp32_avx512(q_bf16);
                    __m512 k_fp32 = cvt_bf16_to_fp32_avx512(k_bf16);
                    
                    sum_vec = _mm512_fmadd_ps(q_fp32, k_fp32, sum_vec);
                }
                sum = avx512_reduce_add_ps(sum_vec);
                
                // Handle remaining elements
                for (; d < head_dim; ++d) {
                    uint16_t q_bits = std::bit_cast<uint16_t>(q_vec[d]);
                    uint16_t k_bits = std::bit_cast<uint16_t>(k_vec[d]);
                    uint32_t q_fp32_bits = static_cast<uint32_t>(q_bits) << 16;
                    uint32_t k_fp32_bits = static_cast<uint32_t>(k_bits) << 16;
                    float q_val = std::bit_cast<float>(q_fp32_bits);
                    float k_val = std::bit_cast<float>(k_fp32_bits);
                    sum += q_val * k_val;
                }
                
                // Apply scaling and convert to bf16
                sum *= scaling;
                uint32_t sum_bits = std::bit_cast<uint32_t>(sum);
                uint16_t bf16_result = static_cast<uint16_t>((sum_bits + 0x8000) >> 16);
                attn_weights[h * seq_len * seq_len + i * seq_len + j] = std::bit_cast<std::bfloat16_t>(bf16_result);
            }
        }
    }
    
    // Apply softmax: attn_weights shape [num_heads, seq_len, seq_len]
    // Softmax over last dimension (key dimension)
    std::vector<std::bfloat16_t> attn_weights_softmax(num_heads * seq_len * seq_len);
    softmax_last_dim(
        attn_weights.data(),
        attn_weights_softmax.data(),
        num_heads * seq_len,
        seq_len
    );
    
    // Apply dropout if needed (for inference, dropout = 0.0, so skip)
    // In training, we would apply dropout here
    
    // Compute output: attn_weights @ V
    // Shape: [num_heads, seq_len, head_dim]
    std::vector<std::bfloat16_t> attn_output(num_heads * seq_len * head_dim);
    
    for (int h = 0; h < num_heads; ++h) {
        for (int i = 0; i < seq_len; ++i) {
            for (int d = 0; d < head_dim; ++d) {
                float sum = 0.0f;
                
                const std::bfloat16_t* attn_row = attn_weights_softmax.data() + h * seq_len * seq_len + i * seq_len;
                
                // AVX-512 weighted sum
                int j = 0;
                __m512 sum_vec = _mm512_setzero_ps();
                
                for (; j + SIMD_WIDTH <= seq_len; j += SIMD_WIDTH) {
                    // Load attention weights
                    __m256i attn_bf16 = _mm256_loadu_si256((__m256i*)(attn_row + j));
                    __m512 attn_fp32 = cvt_bf16_to_fp32_avx512(attn_bf16);
                    
                    // Load value elements for this dimension across sequence
                    alignas(32) uint16_t v_vals[16];
                    for (int jj = 0; jj < 16 && j + jj < seq_len; ++jj) {
                        const std::bfloat16_t* v_vec = value_states_repeated.data() + (h * seq_len + j + jj) * head_dim;
                        v_vals[jj] = std::bit_cast<uint16_t>(v_vec[d]);
                    }
                    __m256i v_bf16 = _mm256_loadu_si256((__m256i*)v_vals);
                    __m512 v_fp32 = cvt_bf16_to_fp32_avx512(v_bf16);
                    
                    sum_vec = _mm512_fmadd_ps(attn_fp32, v_fp32, sum_vec);
                }
                sum = avx512_reduce_add_ps(sum_vec);
                
                // Handle remaining elements
                for (; j < seq_len; ++j) {
                    const std::bfloat16_t* v_vec = value_states_repeated.data() + (h * seq_len + j) * head_dim;
                    
                    uint16_t attn_bits = std::bit_cast<uint16_t>(attn_row[j]);
                    uint16_t v_bits = std::bit_cast<uint16_t>(v_vec[d]);
                    uint32_t attn_fp32_bits = static_cast<uint32_t>(attn_bits) << 16;
                    uint32_t v_fp32_bits = static_cast<uint32_t>(v_bits) << 16;
                    float attn_val = std::bit_cast<float>(attn_fp32_bits);
                    float v_val = std::bit_cast<float>(v_fp32_bits);
                    sum += attn_val * v_val;
                }
                
                // Convert to bf16
                uint32_t sum_bits = std::bit_cast<uint32_t>(sum);
                uint16_t bf16_result = static_cast<uint16_t>((sum_bits + 0x8000) >> 16);
                attn_output[h * seq_len * head_dim + i * head_dim + d] = std::bit_cast<std::bfloat16_t>(bf16_result);
            }
        }
    }
    
    // Reshape output from [num_heads, seq_len, head_dim] to [seq_len, num_heads, head_dim]
    // Then contiguous as [seq_len, hidden_size]
    for (int s = 0; s < seq_len; ++s) {
        for (int h = 0; h < num_heads; ++h) {
            std::memcpy(
                output + s * hidden_size + h * head_dim,
                attn_output.data() + h * seq_len * head_dim + s * head_dim,
                head_dim * sizeof(std::bfloat16_t)
            );
        }
    }
    
    // Zero out padding region
    if (seq_len < seq_len_padded) {
        std::memset(
            output + seq_len * hidden_size,
            0,
            (seq_len_padded - seq_len) * hidden_size * sizeof(std::bfloat16_t)
        );
    }
}
