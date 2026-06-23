#pragma once
#include "avx512_util.hpp"
#include <vector>
#include <cmath>
#include <algorithm>
#include <cstdint>
#include <immintrin.h>

namespace imgproc {
namespace avx512 {

    // Check if AVX-512F is available at runtime
    inline bool has_avx512f() {
        return __builtin_cpu_supports("avx512f");
    }

    // Vectorized bicubic kernel computation for 16 floats
    inline __m512 bicubic_kernel_avx512(__m512 x) {
        const __m512 a = _mm512_set1_ps(-0.5f);
        const __m512 one = _mm512_set1_ps(1.0f);
        const __m512 two = _mm512_set1_ps(2.0f);
        const __m512 three = _mm512_set1_ps(3.0f);
        const __m512 four = _mm512_set1_ps(4.0f);
        const __m512 five = _mm512_set1_ps(5.0f);
        const __m512 eight = _mm512_set1_ps(8.0f);
        const __m512 zero = _mm512_setzero_ps();

        // Take absolute value
        x = _mm512_abs_ps(x);

        // Mask for x < 1.0
        __mmask16 mask_lt1 = _mm512_cmp_ps_mask(x, one, _CMP_LT_OQ);
        // Mask for x < 2.0
        __mmask16 mask_lt2 = _mm512_cmp_ps_mask(x, two, _CMP_LT_OQ);
        // Mask for 1.0 <= x < 2.0
        __mmask16 mask_1to2 = _kand_mask16(mask_lt2, _knot_mask16(mask_lt1));

        // Case 1: x < 1.0
        // ((a + 2.0f) * x - (a + 3.0f)) * x * x + 1.0f
        __m512 a_plus_2 = _mm512_add_ps(a, two);
        __m512 a_plus_3 = _mm512_add_ps(a, three);
        __m512 temp1 = _mm512_sub_ps(_mm512_mul_ps(a_plus_2, x), a_plus_3);
        __m512 x_sq = _mm512_mul_ps(x, x);
        __m512 result1 = _mm512_add_ps(_mm512_mul_ps(_mm512_mul_ps(temp1, x), x_sq), one);

        // Case 2: 1.0 <= x < 2.0
        // ((a * x - 5.0f * a) * x + 8.0f * a) * x - 4.0f * a
        __m512 five_a = _mm512_mul_ps(five, a);
        __m512 eight_a = _mm512_mul_ps(eight, a);
        __m512 four_a = _mm512_mul_ps(four, a);
        __m512 temp2 = _mm512_add_ps(_mm512_mul_ps(_mm512_sub_ps(_mm512_mul_ps(a, x), five_a), x), eight_a);
        __m512 result2 = _mm512_sub_ps(_mm512_mul_ps(temp2, x), four_a);

        // Combine results based on masks
        __m512 result = _mm512_mask_blend_ps(mask_lt1, zero, result1);
        result = _mm512_mask_blend_ps(mask_1to2, result, result2);

        return result;
    }


    // AVX-512 optimized bicubic resize for a single plane
    std::vector<float> resize_bicubic_plane_avx512(
        const std::vector<float>& src,
        int src_w, int src_h,
        int dst_w, int dst_h,
        bool antialias);

    // AVX-512 optimized main RGB planar entry point
    std::vector<uint8_t> resize_bicubic_antialias_rgb_planar_avx512(
        const uint8_t* src,
        int src_w, int src_h,
        int dst_w, int dst_h,
        bool antialias);

    // AVX-512 optimized rescale and normalize function
    void rescale_and_normalize_avx512(
        const uint8_t *image_src,
        float *output_buffer,
        int image_width, int image_height, int image_channels,
        bool do_rescale,
        float rescale_factor,
        bool do_normalize,
        float image_mean,
        float image_std
    );

} // namespace avx512
} // namespace imgproc