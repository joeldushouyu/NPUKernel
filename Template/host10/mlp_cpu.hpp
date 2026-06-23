#ifndef __MLP__CPU

#define __MLP__CPU


#include <cmath>
#include <vector>
#include <cstddef>
#include <stdfloat> // For std::bfloat16_t (C++23)
#include <immintrin.h> // For AVX-512 SIMD
#include "mmRuntimeSequence.hpp"
#include "error_measure.hpp"
#include "npu_utils.hpp"
#include "utils.hpp"
#include <chrono>
using std::bfloat16_t;






inline __m512 _mm512_exp_ps_corrected(__m512 x) {
    // clamp x to a reasonable range to avoid overflow/underflow
    const __m512 max_val = _mm512_set1_ps(88.0f);
    const __m512 min_val = _mm512_set1_ps(-88.0f);
    x = _mm512_min_ps(x, max_val);
    x = _mm512_max_ps(x, min_val);

    // express exp(x) = 2^n * exp(r), where n is integer and |r| <= 0.5*ln(2)
    const __m512 ln2_inv = _mm512_set1_ps(1.44269504088896341f);  // 1/ln(2)
    const __m512 ln2_hi = _mm512_set1_ps(0.693147182f);
    const __m512 ln2_lo = _mm512_set1_ps(-1.902275E-9f);

    // n = round(x / ln(2))
    __m512 fx = _mm512_mul_ps(x, ln2_inv);

    // Use proper rounding for all float values.
    fx = _mm512_roundscale_ps(fx, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    
    // The integer part n
    __m512i emm0 = _mm512_cvttps_epi32(fx);
    
    // The reduced argument r = x - n * ln(2)
    __m512 n_ps = _mm512_cvtepi32_ps(emm0);
    __m512 r_hi = _mm512_fmsub_ps(n_ps, ln2_hi, x); // r_hi = n*ln2_hi - x
    __m512 r_lo = _mm512_mul_ps(n_ps, ln2_lo);
    __m512 r = _mm512_sub_ps(r_lo, r_hi); // r = -(n*ln2_hi - x) + n*ln2_lo = x - n*ln2

    // Polynomial approximation for exp(r) on the reduced range
    const __m512 c1 = _mm512_set1_ps(1.0f);
    const __m512 c2 = _mm512_set1_ps(0.5f);
    const __m512 c3 = _mm512_set1_ps(0.1666666667f);
    const __m512 c4 = _mm512_set1_ps(0.0416666667f);
    const __m512 c5 = _mm512_set1_ps(0.0083333333f);

    // Correctly evaluate the polynomial using Horner's method
    __m512 y = _mm512_fmadd_ps(c5, r, c4);
    y = _mm512_fmadd_ps(y, r, c3);
    y = _mm512_fmadd_ps(y, r, c2);
    y = _mm512_fmadd_ps(y, r, c1);
    y = _mm512_fmadd_ps(y, r, c1); // Note: c1 is 1.0f

    // Build 2^n from the integer part n
    __m512i pow2n_i = _mm512_add_epi32(emm0, _mm512_set1_epi32(127));
    pow2n_i = _mm512_slli_epi32(pow2n_i, 23);
    __m512 pow2n = _mm512_castsi512_ps(pow2n_i);

    // Combine: exp(x) = 2^n * exp(r)
    return _mm512_mul_ps(y, pow2n);
}


// AVX-512 GELU tanh-based, now using the corrected exp function
inline __m512 gelu_tanh_avx512_simd(__m512 gate_vec_fp32) {
   // ---- GELU(gate) with tanh approximation: 0.5 * gate * (1 + tanh(sqrt(2/pi) * (gate + 0.044715 * gate^3)))  ----
    const __m512 half = _mm512_set1_ps(0.5f);
    const __m512 one = _mm512_set1_ps(1.0f);
    const __m512 sqrt_2_pi = _mm512_set1_ps(0.7978845608f); // sqrt(2/pi)
    const __m512 coeff = _mm512_set1_ps(0.044715f);
    
    // Compute gate^3
    __m512 gate_squared = _mm512_mul_ps(gate_vec_fp32, gate_vec_fp32);
    __m512 gate_cubed = _mm512_mul_ps(gate_squared, gate_vec_fp32);
    
    // Compute gate + 0.044715 * gate^3
    __m512 inner_term = _mm512_fmadd_ps(coeff, gate_cubed, gate_vec_fp32);
    
    // Compute sqrt(2/pi) * (gate + 0.044715 * gate^3)
    __m512 scaled_term = _mm512_mul_ps(sqrt_2_pi, inner_term);
    
    // Compute tanh using the corrected exp function: tanh(x) ≈ (exp(x) - exp(-x)) / (exp(x) + exp(-x))
    __m512 exp_pos = _mm512_exp_ps_corrected(scaled_term);
    __m512 exp_neg = _mm512_exp_ps_corrected(_mm512_sub_ps(_mm512_setzero_ps(), scaled_term));
    
    __m512 numerator = _mm512_sub_ps(exp_pos, exp_neg);
    __m512 denominator = _mm512_add_ps(exp_pos, exp_neg);
    __m512 tanh_approx = _mm512_div_ps(numerator, denominator);
                
    // Compute 1 + tanh(...)
    __m512 one_plus_tanh = _mm512_add_ps(one, tanh_approx);
    
    // Compute 0.5 * gate * (1 + tanh(...))
    __m512 gelu = _mm512_mul_ps(half, _mm512_mul_ps(gate_vec_fp32, one_plus_tanh));
    return gelu;
}

// GELU activation function with tanh approximation (same as PytorchGELUTanh)
inline float gelu_tanh(float x) {
    return 0.5f * x * (1 + std::tanh(std::sqrt(2.0f / M_PI) * (x + 0.044715f * x * x * x)));
}

// SIMD optimized GELU function for 16 floats at once
inline __m512 gelu_tanh_avx512(__m512 x) {
    // For debugging purposes, let's make it match the scalar version exactly
    // We'll process each element individually first to ensure correctness
    alignas(64) float x_vals[16];
    alignas(64) float result_vals[16];
    
    _mm512_storeu_ps(x_vals, x);
    
    for(int i = 0; i < 16; i++) {
        result_vals[i] = gelu_tanh(x_vals[i]);
    }
    
    return _mm512_loadu_ps(result_vals);
}

void mlp_layer_avx512(
    bfloat16_t* hidden_space,             // [batch_size * seq_len, padded_hidden_size]
    const bfloat16_t* f1c_weight,         // [padded_hidden_size, padded_intermediate_size]
    const float* f1c_bias,                // [intermediate_size]
    const bfloat16_t* f2c_weight,         // [padded_intermediate_size, padded_hidden_size]
    const float* f2c_bias,                // [hidden_size]
    int batch_size,
    int seq_len,
    int hidden_size,
    int intermediate_size,
    int padded_hidden_size,
    int padded_intermediate_size,
    npu_app &fc1_mm,
    npu_app &fc2_mm ,
    bool print_time_details
) {


    int fc1_hidden_size = batch_size*seq_len*padded_hidden_size; 
    int fc1_weight_size = padded_hidden_size*padded_intermediate_size;
    int fc2_weight_size = fc1_weight_size; // same, but reverse the dimension

    int fc2_hidden_size = batch_size*seq_len* padded_intermediate_size;
    buffer<bfloat16_t> fc1_hidden = fc1_mm.create_bo_buffer<bfloat16_t>(fc1_hidden_size,3);
    // weigh its padded, transposed, and in col major
    buffer<bfloat16_t> fc1_weight_bo = fc1_mm.create_bo_buffer<bfloat16_t>(fc1_weight_size, 4 );
    buffer<float> fc1_res = fc1_mm.create_bo_buffer<float>( fc2_hidden_size,  5);
    
    buffer<bfloat16_t> fc2_hidden = fc2_mm.create_bo_buffer<bfloat16_t>(fc2_hidden_size, 3  );
    buffer<bfloat16_t> fc2_weight_bo = fc2_mm.create_bo_buffer<bfloat16_t>(fc2_weight_size, 4 );
    buffer<float> fc2_res = fc2_mm.create_bo_buffer<float>(  fc1_hidden_size,5);

    //TODO: for now we do a directy copy
    memcpy(fc1_hidden.data(), hidden_space, fc1_hidden_size*sizeof(std::bfloat16_t));
    memcpy(fc1_weight_bo.data(), f1c_weight, fc1_weight_size*sizeof(std::bfloat16_t ));
    memcpy(fc2_weight_bo.data(), f2c_weight, fc2_weight_size*sizeof(std::bfloat16_t));


    //NOTEL runtime sequence is pregenerate beforehand

    fc1_hidden.sync_to_device();
    fc1_weight_bo.sync_to_device();
    fc1_mm(fc1_hidden, fc1_weight_bo, fc1_res);
    fc1_res.sync_from_device();


    auto start_bias_fc1_and_gelu = std::chrono::high_resolution_clock::now();
    // The result are in batch_size*seq_len, padded_intermediate_size
    // now apply the bias and gelu with SIMD optimization
    for(int i = 0; i < batch_size*seq_len; i++){
        int j = 0;
        // Process 16 elements at a time with AVX-512
        for(; j <= intermediate_size - 16; j += 16) {
            // Load 16 floats from fc1_res
            __m512 fc1_vals = _mm512_loadu_ps(&fc1_res[j + i*padded_intermediate_size]);
            // Load 16 bias values
            __m512 bias_vals = _mm512_loadu_ps(&f1c_bias[j]);
            // Add bias
            __m512 biased = _mm512_add_ps(fc1_vals, bias_vals);
            // Apply GELU
            __m512 gelu_result = gelu_tanh_avx512_simd(biased);
            
            // Convert to bfloat16 (process 16 elements)
            alignas(64) float temp[16];
            _mm512_storeu_ps(temp, gelu_result);
            for(int k = 0; k < 16; k++) {
                fc2_hidden[j + k + i*padded_intermediate_size] = static_cast<bfloat16_t>(temp[k]);
            }
        }
        // Handle remaining elements
        for(; j < intermediate_size; j++) {
            fc2_hidden[j + i*padded_intermediate_size] = static_cast<bfloat16_t>(
                gelu_tanh(fc1_res[j + i*padded_intermediate_size] + f1c_bias[j])
            );
        }
    }
    auto end_bias_fc1_and_gelu = std::chrono::high_resolution_clock::now();
    if(print_time_details){
        std::cout << "Time taken for bias and GELU on FC1: "
                  << std::chrono::duration_cast<std::chrono::milliseconds>(end_bias_fc1_and_gelu - start_bias_fc1_and_gelu).count()
                  << " ms" << std::endl;
    }



    // now do the f2c lay
    //NOTEL runtime sequence is pregenerate beforehand
    fc2_hidden.sync_to_device();
    fc2_weight_bo.sync_to_device();
    fc2_mm(fc2_hidden, fc2_weight_bo, fc2_res);
    fc2_res.sync_from_device();

    auto start_bias_fc2 = std::chrono::high_resolution_clock::now();
    // now apply the fc2 bias to it with SIMD optimization
    for(int i = 0; i < batch_size*seq_len; i++){
        int j = 0;
        // Process 16 elements at a time with AVX-512
        for(; j <= hidden_size - 16; j += 16) {
            // Load 16 floats from fc2_res
            __m512 fc2_vals = _mm512_loadu_ps(&fc2_res[j + i*padded_hidden_size]);
            // Load 16 bias values
            __m512 bias_vals = _mm512_loadu_ps(&f2c_bias[j]);
            // Add bias
            __m512 result = _mm512_add_ps(fc2_vals, bias_vals);
            
            // Convert to bfloat16 (process 16 elements)
            alignas(64) float temp[16];
            _mm512_storeu_ps(temp, result);
            for(int k = 0; k < 16; k++) {
                hidden_space[j + k + i*padded_hidden_size] = static_cast<bfloat16_t>(temp[k]);
            }
        }
        // Handle remaining elements
        for(; j < hidden_size; j++) {
            hidden_space[j + i*padded_hidden_size] = static_cast<bfloat16_t>(
                fc2_res[j + i*padded_hidden_size] + f2c_bias[j]
            );
        }
    }
    auto end_bias_fc2 = std::chrono::high_resolution_clock::now();
    if(print_time_details){
        std::cout << "Time taken for bias on FC2: "
                  << std::chrono::duration_cast<std::chrono::milliseconds>(end_bias_fc2 - start_bias_fc2).count()
                  << " ms" << std::endl;
    }

}

#endif 