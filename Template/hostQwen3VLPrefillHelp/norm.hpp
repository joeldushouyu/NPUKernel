#pragma once



#include <iostream>
#include <vector>
#include <cmath>
#include <numeric>
#include <immintrin.h>
#include <stdfloat>





/**
 * @brief High-precision Layer Normalization using scalar float32 operations (no AVX).
 * 
 * Uses double precision for mean/variance accumulation and standard sqrt.
 * This is slower but more accurate than AVX version - ideal for debugging.
 */
void layernorm_high_precision(
    size_t N,
    std::bfloat16_t* hidden_states,
    std::bfloat16_t* weight,
    std::bfloat16_t* bias,
    float eps,
    std::bfloat16_t* output);


