#ifndef __MM_CPU__
#define __MM_CPU__
#include <cassert>
#include <cinttypes>
#include <immintrin.h> // For AVX-512 intrinsics
#include <stdfloat>
#include <vector>

template<typename T_out>
void linear_row_major_w_template(T_out* y,
                                 const std::bfloat16_t* x,
                                 const std::bfloat16_t* w,
                                 int M, int K, int N) {
    static_assert(std::is_same<T_out, float>::value || std::is_same<T_out, std::bfloat16_t>::value,
                  "Output type must be float or std::bfloat16_t");

    constexpr int VEC_WIDTH_PS = 16;

    for (int row = 0; row < M; ++row) {
        int col = 0;
        for (; col <= N - VEC_WIDTH_PS; col += VEC_WIDTH_PS) {
            __m512 y_vec_ps = _mm512_setzero_ps();

            for (int k = 0; k < K; ++k) {
                __m512 x_broadcast_ps = _mm512_set1_ps(static_cast<float>(x[row * K + k]));

                __m256i w_vec_bf16_raw = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(&w[k * N + col])
                );

                __m512 w_vec_ps = _mm512_cvtpbh_ps(reinterpret_cast<__m256bh>(w_vec_bf16_raw));
                y_vec_ps = _mm512_fmadd_ps(x_broadcast_ps, w_vec_ps, y_vec_ps);
            }

            if constexpr (std::is_same<T_out, std::bfloat16_t>::value) {
                __m256bh y_vec_bf16 = _mm512_cvtneps_pbh(y_vec_ps);
                _mm256_storeu_si256(
                    reinterpret_cast<__m256i*>(&y[row * N + col]),
                    reinterpret_cast<__m256i>(y_vec_bf16)
                );
            } else {
                _mm512_storeu_ps(&y[row * N + col], y_vec_ps);
            }
        }

        for (; col < N; ++col) {
            float sum = 0.0f;
            for (int k = 0; k < K; ++k) {
                sum += static_cast<float>(x[row * K + k]) * static_cast<float>(w[k * N + col]);
            }
            y[row * N + col] = static_cast<T_out>(sum);
        }
    }
}

template<typename T_out>
void linear_col_major_w_template(T_out* y,
                                 const std::bfloat16_t* x,
                                 const std::bfloat16_t* w,
                                 int M, int K, int N) {
    static_assert(std::is_same<T_out, float>::value || std::is_same<T_out, std::bfloat16_t>::value,
                  "Output type must be float or std::bfloat16_t");

    constexpr int VEC_WIDTH_BF16 = 32;

    for (int row = 0; row < M; ++row) {
        for (int col = 0; col < N; ++col) {
            const auto* x_row = &x[row * K];
            const auto* w_col = &w[col * K];

            __m512 sum_vec_ps = _mm512_setzero_ps();

            int k = 0;
            for (; k <= K - VEC_WIDTH_BF16; k += VEC_WIDTH_BF16) {
                __m512bh x_vec_bf16 = reinterpret_cast<__m512bh>(_mm512_loadu_si512(&x_row[k]));
                __m512bh w_vec_bf16 = reinterpret_cast<__m512bh>(_mm512_loadu_si512(&w_col[k]));

                sum_vec_ps = _mm512_dpbf16_ps(sum_vec_ps, x_vec_bf16, w_vec_bf16);
            }

            float sum = _mm512_reduce_add_ps(sum_vec_ps);

            for (; k < K; ++k) {
                sum += static_cast<float>(x_row[k]) * static_cast<float>(w_col[k]);
            }

            y[row * N + col] = static_cast<T_out>(sum);
        }
    }
}

#endif