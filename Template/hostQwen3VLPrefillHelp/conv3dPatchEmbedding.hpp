
#include <vector>
#include <cmath>
#include <stdexcept>
#include <iostream>
#include <numeric>
#include <stdfloat>
#pragma once

/**
 * @brief Performs a non-overlapping 3D convolution patch embedding.
 *
 * This function mimics the forward pass of:
 * nn.Conv3d(in_channels, embed_dim, kernel_size=kernel_size, stride=kernel_size, bias=True)
 * where kernel_size = stride = [temporal_patch_size, patch_size, patch_size].
 *
 * The input is treated as a flattened sequence of non-overlapping patches. The operation
 * simplifies to a large dot product between the flattened input patch and the flattened
 * convolution kernel, followed by adding the bias.
 *
 * @param hidden_states The flattened input tensor [B, Cin*Tp*Ps*Ps] (row major, pointer to data).
 * @param weights The flattened weights tensor [Ed, Cin*Tp*Ps*Ps] (row major, pointer to data).
 * @param bias The bias vector [Ed] (pointer to data).
 * @param seq_len Sequence length (batch size, B).
 * @param in_channels Input channels (Cin).
 * @param embed_dim Embedding dimension (output channels, Ed).
 * @param temporal_patch_size Temporal patch size (kernel depth, Tp).
 * @param patch_size Spatial patch size (kernel height/width, Ps).
 * @return The flattened output tensor [B, Ed].
 */
std::vector<std::bfloat16_t> conv3d_patch_embed(
    const std::bfloat16_t* hidden_states,
    const std::bfloat16_t* weights,
    const std::bfloat16_t* bias,
    size_t seq_len,
    size_t in_channels,
    size_t embed_dim,
    size_t temporal_patch_size,
    size_t patch_size);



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
    size_t patch_size);