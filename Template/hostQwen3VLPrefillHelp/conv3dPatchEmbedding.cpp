#include "conv3dPatchEmbedding.hpp"
#include <immintrin.h>


std::vector<std::bfloat16_t> conv3d_patch_embed(
    const std::bfloat16_t* hidden_states,
    const std::bfloat16_t* weights,
    const std::bfloat16_t* bias,
    size_t seq_len,
    size_t in_channels,
    size_t embed_dim,
    size_t temporal_patch_size,
    size_t patch_size)
{
    // Total number of elements in a single input patch / single convolution kernel
    const size_t kernel_volume = in_channels * temporal_patch_size * patch_size * patch_size;

    // --- Sanity Checks ---
    // NOTE: Size checks are disabled as inputs are raw pointers (*), which do not carry size information.
    // The caller is responsible for ensuring the arrays pointed to are of the correct length:
    // hidden_states: seq_len * kernel_volume
    // weights: embed_dim * kernel_volume
    // bias: embed_dim
    // --- End Sanity Checks ---

    std::vector<std::bfloat16_t> output(seq_len * embed_dim);

    // Iterate through each batch element (B)
    for (size_t b = 0; b < seq_len; ++b) {
        // Iterate through each output embedding dimension (Ed)
        for (size_t e = 0; e < embed_dim; ++e) {
            // Use 'float' for accumulation (sum) to preserve precision before casting back to bfloat16_t (if applicable)
            float sum = 0.0f;

            // Calculate the dot product between the input patch and the kernel
            const size_t input_start_idx = b * kernel_volume;
            const size_t weight_start_idx = e * kernel_volume;

            for (size_t i = 0; i < kernel_volume; ++i) {
                // This is the core dot product operation (sum(Input * Weight))
                // Array indexing [] syntax works with raw pointers
                std::bfloat16_t input_val = hidden_states[input_start_idx + i];
                std::bfloat16_t weight_val = weights[weight_start_idx + i];
                sum += input_val * weight_val;
            }

            // Add bias and store the final result
            // Note: The assignment performs the cast/conversion back to bfloat16_t (float in this demo)
            output[b * embed_dim + e] = sum + bias[e];
        }
    }

    return output;
}



/**
 * @brief Performs a batched 3D convolution patch embedding using AVX-512 intrinsics.
 *
 * This function computes: output[b][e] = sum(hidden_states[b][i] * weights[e][i]) + bias[e]
 * where the sum runs over the 'kernel_volume'.
 *
 * @param hidden_states Input tensor (seq_len * kernel_volume)
 * @param weights Convolution kernels (embed_dim * kernel_volume)
 * @param bias Bias vector (embed_dim)
 * @param seq_len Batch size (B)
 * @param in_channels Input channels (C_in)
 * @param embed_dim Output embedding dimension (Ed) / Output channels (C_out)
 * @param temporal_patch_size Time dimension of the patch (Kt)
 * @param patch_size Spatial dimension of the patch (Ks)
 * @return std::vector<std::bfloat16_t> The resulting embeddings (seq_len * embed_dim)
 */
std::vector<std::bfloat16_t> conv3d_patch_embed_avx512(
    const std::bfloat16_t* hidden_states,
    const std::bfloat16_t* weights,
    const std::bfloat16_t* bias,
    size_t seq_len,
    size_t in_channels,
    size_t embed_dim,
    size_t temporal_patch_size,
    size_t patch_size)
{
    // Total number of elements in a single input patch / single convolution kernel
    const size_t kernel_volume = in_channels * temporal_patch_size * patch_size * patch_size;
    const size_t VEC_WIDTH = 16; // AVX-512 processes 16 32-bit floats at once

    // NOTE: Size checks are disabled as inputs are raw pointers (*), which do not carry size information.
    std::vector<std::bfloat16_t> output(seq_len * embed_dim);

    // Iterate through each batch element (B)
    for (size_t b = 0; b < seq_len; ++b) {
        // Iterate through each output embedding dimension (Ed)
        for (size_t e = 0; e < embed_dim; ++e) {

            // Initialize the 16-element vector accumulator for the dot product
            __m512 sum_vec = _mm512_setzero_ps();

            // Pointers to the start of the current input patch and weight kernel
            const std::bfloat16_t* input_ptr = hidden_states + b * kernel_volume;
            const std::bfloat16_t* weight_ptr = weights + e * kernel_volume;

            // 1. Vectorized loop (16 elements per iteration)
            size_t i = 0;
            for (; i + VEC_WIDTH <= kernel_volume; i += VEC_WIDTH) {
                // Load 16 bfloat16 elements (256 bits) from input and weights
                // Note: bfloat16 is 16-bit, so we load 256 bits (not 512)
                __m256i input_bf16 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(input_ptr + i));
                __m256i weight_bf16 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(weight_ptr + i));

                // Convert bfloat16 to float32 by shifting left 16 bits (bfloat16 is just the upper 16 bits of float32)
                __m512i input_i32 = _mm512_cvtepu16_epi32(input_bf16);
                __m512i weight_i32 = _mm512_cvtepu16_epi32(weight_bf16);
                
                __m512 input_v = _mm512_castsi512_ps(_mm512_slli_epi32(input_i32, 16));
                __m512 weight_v = _mm512_castsi512_ps(_mm512_slli_epi32(weight_i32, 16));

                // Use Fused Multiply-Add (FMA) for higher efficiency and precision than separate MUL and ADD
                // sum_vec = (input_v * weight_v) + sum_vec
                sum_vec = _mm512_fmadd_ps(input_v, weight_v, sum_vec);
            }
            
            // 2. Horizontal sum of the vector accumulator to get the final float sum
            // _mm512_reduce_add_ps sums all 16 elements in the vector into a single scalar float.
            float final_sum = _mm512_reduce_add_ps(sum_vec);
            
            // 3. Handle the tail (remaining elements, less than 16)
            for (; i < kernel_volume; ++i) {
                final_sum += input_ptr[i] * weight_ptr[i];
            }
            
            // 4. Add bias and store the final result
            output[b * embed_dim + e] = final_sum + bias[e];
        }
    }

    return output;
}
