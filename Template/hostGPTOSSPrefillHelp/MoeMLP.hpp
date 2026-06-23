#pragma once

#include <immintrin.h>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <stdfloat> // For std::bfloat16_t in C++23
#include "MoeRouter.hpp"
namespace moeMLP{






/**
 * @brief Clamps an array of std::bfloat16_t values using AVX512-BF16 instructions.
 *
 * The function processes data in chunks of 32 elements (512 bits). The clamp bounds
 * are provided as non-type template parameters, allowing the compiler to generate
 * specialized and highly efficient code.
 *
 * Use std::numeric_limits<double>::infinity() or -std::numeric_limits<double>::infinity()
 * to indicate a one-sided clamp.
 *
 * @tparam LOWER The lower bound for the clamp. Defaults to negative infinity.
 * @tparam UPPER The upper bound for the clamp. Defaults to positive infinity.
 * @param data Pointer to the array of std::bfloat16_t to be clamped in place.
 * @param size The number of elements in the array.
 */
template <
    float LOWER = -std::numeric_limits<float>::infinity(),
    float UPPER = std::numeric_limits<float>::infinity()
>
void clamp_bfloat16(std::bfloat16_t* data, size_t size) {
    // Compile-time check to ensure the range is valid.
    static_assert(LOWER <= UPPER, "Lower bound cannot be greater than upper bound.");

    constexpr bool needs_lower_clamp = (LOWER > -std::numeric_limits<float>::infinity());
    constexpr bool needs_upper_clamp = (UPPER < std::numeric_limits<float>::infinity());
    
    // If no clamp is needed, just return.
    if constexpr (!needs_lower_clamp && !needs_upper_clamp) {
        return;
    }

    // Number of 32-element vectors.
    const size_t num_vectors = size / 32;

    [[maybe_unused]] const __m512 lower_bound_vec_ps = _mm512_set1_ps(LOWER);
    [[maybe_unused]] const __m512 upper_bound_vec_ps = _mm512_set1_ps(UPPER);

    auto clamp_fp32 = [&]<typename VecType>(VecType vec) {
        if constexpr (needs_lower_clamp && needs_upper_clamp) {
            vec = _mm512_max_ps(vec, lower_bound_vec_ps);
            vec = _mm512_min_ps(vec, upper_bound_vec_ps);
        } else if constexpr (needs_lower_clamp) {
            vec = _mm512_max_ps(vec, lower_bound_vec_ps);
        } else if constexpr (needs_upper_clamp) {
            vec = _mm512_min_ps(vec, upper_bound_vec_ps);
        }
        return vec;
    };

    for (size_t i = 0; i < num_vectors; ++i) {
        std::bfloat16_t* block_ptr = data + i * 32;

        // Lower 16 elements
        __m256i bf16_lo_raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(block_ptr));
        __m512 lo_ps = _mm512_cvtpbh_ps((__m256bh)bf16_lo_raw);
        lo_ps = clamp_fp32(lo_ps);
        __m256bh lo_bf16 = _mm512_cvtneps_pbh(lo_ps);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(block_ptr), (__m256i)lo_bf16);

        // Upper 16 elements
        __m256i bf16_hi_raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(block_ptr + 16));
        __m512 hi_ps = _mm512_cvtpbh_ps((__m256bh)bf16_hi_raw);
        hi_ps = clamp_fp32(hi_ps);
        __m256bh hi_bf16 = _mm512_cvtneps_pbh(hi_ps);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(block_ptr + 16), (__m256i)hi_bf16);
    }

    const size_t remainder = size % 32;
    if (remainder > 0) {
        std::bfloat16_t* rem_ptr = data + num_vectors * 32;

        auto process_masked_chunk = [&](std::size_t count) {
            const __mmask16 mask = static_cast<__mmask16>((1u << count) - 1u);
            __m256i raw = _mm256_maskz_loadu_epi16(mask, rem_ptr);
            __m512 fp32_vals = _mm512_cvtpbh_ps((__m256bh)raw);
            fp32_vals = clamp_fp32(fp32_vals);
            __m256bh bf16_vals = _mm512_cvtneps_pbh(fp32_vals);
            _mm256_mask_storeu_epi16(rem_ptr, mask, (__m256i)bf16_vals);
            rem_ptr += count;
        };

        if (remainder >= 16) {
            process_masked_chunk(16);
            const std::size_t tail = remainder - 16;
            if (tail > 0) {
                process_masked_chunk(tail);
            }
        } else {
            process_masked_chunk(remainder);
        }
    }
}







/**
 * @brief Scalar reference implementation for the operation.
 *
 * @param out Pointer to the output array.
 * @param up Pointer to the 'up' input array.
 * @param gate Pointer to the 'gate' input array.
 * @param alpha Scalar alpha value.
 * @param n Number of elements in the arrays.
 */
void custom_op_scalar(
    std::bfloat16_t* out,
    const std::bfloat16_t* up,
    const std::bfloat16_t* gate,
    float alpha,
    size_t n
) {
    for (size_t i = 0; i < n; ++i) {
        float up_f = static_cast<float>(up[i]);
        float gate_f = static_cast<float>(gate[i]);

        float sigmoid_arg = gate_f * alpha;
        float sigmoid_val = 1.0f / (1.0f + std::exp(-sigmoid_arg));

        float result_f = (up_f + 1.0f) * (gate_f * sigmoid_val);

        out[i] = static_cast<std::bfloat16_t>(result_f);
    }
}

/**
 * @brief AVX512 implementation of the operation.
 *
 * Processes 32 bfloat16 elements per iteration.
 *
 * @param out Pointer to the output array.
 * @param up Pointer to the 'up' input array.
 * @param gate Pointer to the 'gate' input array.
 * @param alpha Scalar alpha value.
 * @param n Number of elements in the arrays.
 */
void custom_op_avx512(
    std::bfloat16_t* out,
    const std::bfloat16_t* up,
    const std::bfloat16_t* gate,
    float alpha,
    size_t n
) {
    // Pre-broadcast scalar constants into 512-bit vectors
    const __m512 v_one = _mm512_set1_ps(1.0f);
    const __m512 v_alpha = _mm512_set1_ps(alpha);
    const __m512 v_neg_one = _mm512_set1_ps(-1.0f);
    // log2(e) is used for the identity e^x = 2^(x * log2(e))
    const __m512 v_log2e = _mm512_set1_ps(1.44269504089f);

    size_t i = 0;
    // Main loop processes 32 bfloat16 elements per iteration
    for (; i + 31 < n; i += 32) {
        // Load 32 bf16 elements (512 bits). Assumes `up` and `gate` are pointers to std::bfloat16_t.
        __m512i v_up_bf16 = _mm512_loadu_si512(up + i);
        __m512i v_gate_bf16 = _mm512_loadu_si512(gate + i);

        // Split the 32-element bf16 vectors into two 16-element chunks
        __m256i v_up_lo_16 = _mm512_castsi512_si256(v_up_bf16);
        __m256i v_gate_lo_16 = _mm512_castsi512_si256(v_gate_bf16);
        __m256i v_up_hi_16 = _mm512_extracti64x4_epi64(v_up_bf16, 1);
        __m256i v_gate_hi_16 = _mm512_extracti64x4_epi64(v_gate_bf16, 1);

        // Convert 16-element bf16 chunks to 16-element float vectors
    __m512 v_up_lo_ps = _mm512_cvtpbh_ps((__m256bh)v_up_lo_16);
    __m512 v_up_hi_ps = _mm512_cvtpbh_ps((__m256bh)v_up_hi_16);
    __m512 v_gate_lo_ps = _mm512_cvtpbh_ps((__m256bh)v_gate_lo_16);
    __m512 v_gate_hi_ps = _mm512_cvtpbh_ps((__m256bh)v_gate_hi_16);

        // --- Process low 16 elements ---
        // term1 = (up + 1)
        __m512 v_up1_lo = _mm512_add_ps(v_up_lo_ps, v_one);
        // x = gate * alpha
        __m512 v_x_lo = _mm512_mul_ps(v_gate_lo_ps, v_alpha);
        // Fast approximate sigmoid(x) = 1 / (1 + exp(-x))
        __m512 v_neg_x_lo = _mm512_mul_ps(v_x_lo, v_neg_one);
        __m512 v_exp_arg_lo = _mm512_mul_ps(v_neg_x_lo, v_log2e);
    __m512 v_exp_lo = exp512_approx(v_neg_x_lo);
        __m512 v_denom_lo = _mm512_add_ps(v_one, v_exp_lo);
        __m512 v_sigmoid_lo = _mm512_rcp14_ps(v_denom_lo);
        // term2 = gate * sigmoid(x)
        __m512 v_gated_sigmoid_lo = _mm512_mul_ps(v_gate_lo_ps, v_sigmoid_lo);
        // result = term1 * term2
        __m512 v_result_lo_ps = _mm512_mul_ps(v_up1_lo, v_gated_sigmoid_lo);

        // --- Process high 16 elements ---
        __m512 v_up1_hi = _mm512_add_ps(v_up_hi_ps, v_one);
        __m512 v_x_hi = _mm512_mul_ps(v_gate_hi_ps, v_alpha);
        __m512 v_neg_x_hi = _mm512_mul_ps(v_x_hi, v_neg_one);
        __m512 v_exp_arg_hi = _mm512_mul_ps(v_neg_x_hi, v_log2e);
    __m512 v_exp_hi = exp512_approx(v_neg_x_hi);
        __m512 v_denom_hi = _mm512_add_ps(v_one, v_exp_hi);
        __m512 v_sigmoid_hi = _mm512_rcp14_ps(v_denom_hi);
        __m512 v_gated_sigmoid_hi = _mm512_mul_ps(v_gate_hi_ps, v_sigmoid_hi);
        __m512 v_result_hi_ps = _mm512_mul_ps(v_up1_hi, v_gated_sigmoid_hi);

        // Convert float results back to bf16 chunks
    __m256bh v_result_lo_bf16 = _mm512_cvtneps_pbh(v_result_lo_ps);
    __m256bh v_result_hi_bf16 = _mm512_cvtneps_pbh(v_result_hi_ps);

    __m512i v_result_bf16 = _mm512_castsi256_si512((__m256i)v_result_lo_bf16);
    v_result_bf16 = _mm512_inserti64x4(v_result_bf16, (__m256i)v_result_hi_bf16, 1);

        // Store 32 bf16 results
        _mm512_storeu_si512(out + i, v_result_bf16);
    }

    // Remainder loop for n that is not a multiple of 32
    // Calls the scalar function for the last few elements.
    if (i < n) {
        custom_op_scalar(out + i, up + i, gate + i, alpha, n - i);
    }
}







}
