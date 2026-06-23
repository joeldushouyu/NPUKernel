#pragma once

#include <cstddef>
#include <stdfloat>
#include <vector>

/**
 * @brief Performs eager attention forward pass for vision transformer
 * 
 * This function processes Q, K, V tensors stored in an interleaved buffer
 * and computes multi-head self-attention using AVX-512 optimized operations.
 * 
 * @param qkv_interleaved Input buffer containing Q, K, V in shape [seq_len_padded, 3, hidden_size]
 *                        Layout: [q0, k0, v0, q1, k1, v1, ...]
 *                        where each q0, k0, v0 is of size hidden_size
 * @param seq_len Actual sequence length (without padding)
 * @param seq_len_padded Padded sequence length for alignment
 * @param hidden_size Hidden dimension size (same as embed_dim)
 * @param num_heads Number of attention heads
 * @param scaling Attention scaling factor (typically 1/sqrt(head_dim))
 * @param output Output buffer for attention result, shape [seq_len_padded, hidden_size]
 * @param dropout Dropout probability (0.0 for inference)
 * 
 * @note This implements the logic from Qwen3VLVisionAttention eager_attention_forward
 *       Optimizations include:
 *       - AVX-512 vectorized operations for matrix multiplications
 *       - AVX-512 optimized softmax with vectorized exp and reduction
 *       - Efficient bfloat16 <-> float32 conversions using AVX-512
 *       - FMA instructions for dot products
 *       - SIMD width of 16 elements processed per iteration
 * 
 * @performance For head_dim=64, expects ~3-4x speedup over scalar implementation
 * 
 * Example usage:
 * @code
 *   std::vector<std::bfloat16_t> attention_output(seq_len_padded * hidden_size);
 *   float scaling = 1.0f / std::sqrt(static_cast<float>(head_dim));
 *   
 *   eager_attention_forward_vision(
 *       mm_res.data(),              // After QKV matmul and rotary embedding
 *       seq_len,                    // e.g., 256
 *       seq_len_padded,             // e.g., 256 (rounded to 64*4)
 *       hidden_size,                // e.g., 1024
 *       num_heads,                  // e.g., 16
 *       scaling,                    // 1/sqrt(64) = 0.125
 *       attention_output.data(),
 *       0.0f                        // No dropout for inference
 *   );
 * @endcode
 */
void eager_attention_forward_vision(
    const std::bfloat16_t* qkv_interleaved,
    int seq_len,
    int seq_len_padded,
    int hidden_size,
    int num_heads,
    float scaling,
    std::bfloat16_t* output,
    float dropout = 0.0f
);

/**
 * @brief Helper function to repeat key/value tensors for grouped query attention
 * 
 * @param kv Input key or value tensor [batch, num_kv_heads, seq_len, head_dim]
 * @param num_kv_heads Number of key/value heads
 * @param num_query_heads Number of query heads
 * @param seq_len Sequence length
 * @param head_dim Dimension per head
 * @param output Output buffer [batch, num_query_heads, seq_len, head_dim]
 */
void repeat_kv(
    const std::bfloat16_t* kv,
    int num_kv_heads,
    int num_query_heads,
    int seq_len,
    int head_dim,
    std::bfloat16_t* output
);

/**
 * @brief Apply softmax along the last dimension
 * 
 * @param input Input tensor
 * @param output Output tensor
 * @param outer_dim Product of all dimensions except last
 * @param inner_dim Last dimension size
 */
void softmax_last_dim(
    const std::bfloat16_t* input,
    std::bfloat16_t* output,
    int outer_dim,
    int inner_dim
);

/**
 * @brief Simple scalar version of attention for debugging
 * 
 * This is a straightforward implementation without AVX-512 optimizations,
 * useful for verifying correctness.
 */
void eager_attention_forward_vision_simple(
    const std::bfloat16_t* qkv_interleaved,
    int seq_len,
    int seq_len_padded,
    int hidden_size,
    int num_heads,
    float scaling,
    std::bfloat16_t* output,
    float dropout = 0.0f
);
