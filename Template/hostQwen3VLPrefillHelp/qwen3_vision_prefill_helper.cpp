#include "qwen3_vision_prefill_helper.hpp"
#include "imageproc.hpp"
#include "avx512_util.hpp"
#include <immintrin.h>
#include <stdfloat>
#include <vector>
#include <bit> // std::bit_cast (C++20+)
#include <cstdint>
void smart_resize(
    int height,
    int width,
    int& h_bar,
    int& w_bar,
    int factor,
    int min_pixels,
    int max_pixels
) {
    double aspect_ratio = static_cast<double>(std::max(height, width)) /
                          static_cast<double>(std::min(height, width));
    if (aspect_ratio > 200.0) {
        throw std::invalid_argument(
            "absolute aspect ratio must be smaller than 200, got " +
            std::to_string(aspect_ratio));
    }

    h_bar = static_cast<int>(std::round(static_cast<double>(height) / factor)) * factor;
    w_bar = static_cast<int>(std::round(static_cast<double>(width) / factor)) * factor;

    long long total_pixels = static_cast<long long>(h_bar) * w_bar;

    if (total_pixels > max_pixels) {
        double beta = std::sqrt((static_cast<double>(height) * width) / max_pixels);
        h_bar = std::max(factor,
                         static_cast<int>(std::floor(height / beta / factor)) * factor);
        w_bar = std::max(factor,
                         static_cast<int>(std::floor(width / beta / factor)) * factor);
    } else if (total_pixels < min_pixels) {
        double beta = std::sqrt(static_cast<double>(min_pixels) /
                                (static_cast<double>(height) * width));
        h_bar = static_cast<int>(std::ceil(height * beta / factor)) * factor;
        w_bar = static_cast<int>(std::ceil(width * beta / factor)) * factor;
    }
}


void image_preprocess(

    uint8_t* cur_image_ptr,
    std::vector<std::bfloat16_t> & pixel_values, std::vector<std::vector<int32_t>> & image_grid_thw,
    int width, int height, int channels
){
        int resized_height; 
        int resized_width;
        smart_resize(
            height, width,
            resized_height, resized_width,
            QWEN3_PATCH_SIZE * QWEN3_IMAGE_MERGE_SIZE,
            QWEN3_SHORTEST_EDGE,
            QWEN3_LONGEST_EDGE
        );
        // std::cout << "resized_height "<< resized_height << " resized_width " << resized_width <<std::endl;



        auto resize_image =  imgproc::resize_bicubic_antialias_rgb_planar_optimized(
            cur_image_ptr, width, height, resized_width, resized_height, true
        );

        // now apply the rescale

        std::vector<float> patch_vector(resized_height * resized_width * channels* QWEN3_TEMPORAL_PATCH_SIZE, 0);
        imgproc::rescale_and_normalize_optimized(
            resize_image.data(), patch_vector.data(),
            resized_width, resized_height, channels,
            true, QWEN3_VISION_RESCALE_FACTOR,
            true, QWEN3_VISION_RESCALE_IMAGE_MEAN, QWEN3_VISION_RESCALE_IMAGE_STD
        );


        // now, do a memcpy for QWEN_TEMPORAL_PATCH_SIZE
        //Something special for image process
        for(unsigned l = 1; l < QWEN3_TEMPORAL_PATCH_SIZE; l++){
            unsigned int offset_element = l * (resized_height * resized_width * channels);
            memcpy(
                patch_vector.data() + offset_element,    
                patch_vector.data(),
                sizeof(float) * resized_height * resized_width * channels
            );
        }


        uint32_t grid_h = resized_height / QWEN3_PATCH_SIZE;
        uint32_t grid_w = resized_width / QWEN3_PATCH_SIZE;


       // now, push the data back into the pixel_values
        uint32_t prev_pixel_values_size = pixel_values.size();
        pixel_values.resize(
            pixel_values.size() + patch_vector.size()
        );
        
        // now, do the reordering
        imgproc::reorder_patches_inplace(
            patch_vector.data(),
            pixel_values.data() + prev_pixel_values_size,
            1, 1, // something sprficail for image
            QWEN3_TEMPORAL_PATCH_SIZE,
            channels,
            grid_h, grid_w,
            QWEN3_MERGE_SIZE,
            QWEN3_PATCH_SIZE
        );


        std::vector<int32_t> cur_image_thw = {
            static_cast<int32_t>(1),
            static_cast<int32_t>(grid_h),
            static_cast<int32_t>(grid_w)
        };
        image_grid_thw.push_back(cur_image_thw);

}





void simd_add(
    std::bfloat16_t* input1,
    std::bfloat16_t* input2,
    std::bfloat16_t* output,
    size_t size
){  
    int i = 0;
    for (; i + 15 < size; i += 16) {
        // --- UP-CONVERSION from bfloat16 to float ---
        // Load 16 bfloat16s (256 bits) into integer vectors.
        __m256i a_bh_vec = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(input1 + i));
        __m256i b_bh_vec = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(input2 + i));

        // Widen the 16-bit integers to 32-bit integers, filling the lower 16 bits with zeros.
        __m512i a_int_vec = _mm512_cvtepu16_epi32(a_bh_vec);
        __m512i b_int_vec = _mm512_cvtepu16_epi32(b_bh_vec);

        // Shift left by 16 bits. This moves the bfloat16 data into the position
        // of the sign and exponent bits of a 32-bit float, effectively converting it.
        __m512i a_shifted = _mm512_slli_epi32(a_int_vec, 16);
        __m512i b_shifted = _mm512_slli_epi32(b_int_vec, 16);

        // Reinterpret the integer vectors as float vectors without changing the bits.
        __m512 a_ps_vec = _mm512_castsi512_ps(a_shifted);
        __m512 b_ps_vec = _mm512_castsi512_ps(b_shifted);

        // --- FLOATING POINT ADDITION ---
        __m512 sum_ps_vec = _mm512_add_ps(a_ps_vec, b_ps_vec);

        // --- DOWN-CONVERSION from float to bfloat16 ---
        // Convert the 16 resulting floats back to 16 bfloat16s using the available intrinsic.
        // This intrinsic correctly returns a __m256bh vector type.
        __m256bh result_bh_vec = _mm512_cvtneps_pbh(sum_ps_vec);

        // Store the 16 bfloat16 results back to memory.
        // The store intrinsic expects a __m256i*, so we must reinterpret the __m256bh vector.
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(output + i), reinterpret_cast<__m256i>(result_bh_vec));
    }


    // Handle any remaining elements with a standard scalar loop.
    // This loop will run if the size is not a multiple of 16, or if
    // AVX512-BF16 is not supported.
    for (; i < size; ++i) {
        output[i] = static_cast<std::bfloat16_t>(static_cast<float>(input1[i]) + static_cast<float>(input2[i]));
    }
}






void simd_add(
    const float* input1,
    const std::bfloat16_t* input2,
    float* output,
    size_t size
) {
    size_t i = 0;

#if defined(__AVX512BF16__)
    for (; i + 15 < size; i += 16) {
        // Load 16 bf16 values (256 bits) from input2
        __m256i b_bh_vec = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(input2 + i));

        // Convert bf16 → float32
        __m512 b_ps_vec = _mm512_cvtpbh_ps(reinterpret_cast<__m256bh>(b_bh_vec));

        // Load 16 float32 values from input1
        __m512 a_ps_vec = _mm512_loadu_ps(input1 + i);

        // Add them
        __m512 sum_ps_vec = _mm512_add_ps(a_ps_vec, b_ps_vec);

        // Store result as float32
        _mm512_storeu_ps(output + i, sum_ps_vec);
    }
#else
    // Fallback: emulate conversion manually if AVX-512BF16 not available
    for (; i + 15 < size; i += 16) {
        // Load 16 bf16s as 16-bit ints
        __m256i b_bh_vec = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(input2 + i));
        // Zero-extend to 32 bits
        __m512i b_int_vec = _mm512_cvtepu16_epi32(b_bh_vec);
        // Shift left to form valid float32 representation
        __m512i b_shifted = _mm512_slli_epi32(b_int_vec, 16);
        __m512 b_ps_vec = _mm512_castsi512_ps(b_shifted);

        // Load 16 floats
        __m512 a_ps_vec = _mm512_loadu_ps(input1 + i);
        // Add
        __m512 sum_ps_vec = _mm512_add_ps(a_ps_vec, b_ps_vec);
        // Store
        _mm512_storeu_ps(output + i, sum_ps_vec);
    }
#endif

    // Scalar tail
    for (; i < size; ++i) {
        output[i] = input1[i] + static_cast<float>(input2[i]);
    }
}

void simd_add(
    const float* input1,
    const std::bfloat16_t* input2,
    std::bfloat16_t* output,
    size_t size
) {
    size_t i = 0;
    constexpr size_t SIMD_WIDTH = 16;
    
    // AVX-512 vectorized loop
    for (; i + SIMD_WIDTH <= size; i += SIMD_WIDTH) {
        // Load 16 float32 values
        __m512 a_vec = _mm512_loadu_ps(input1 + i);
        
        // Load 16 bfloat16 values and convert to float32
        __m512 b_vec = load_bfloat16_to_m512(input2 + i);
        
        // Add
        __m512 sum_vec = _mm512_add_ps(a_vec, b_vec);
        
        // Store as bfloat16
        store_m512_to_bfloat16(output + i, sum_vec);
    }

    // Scalar tail
    for (; i < size; ++i) {
        float sum = input1[i] + static_cast<float>(input2[i]);
        output[i] = static_cast<std::bfloat16_t>(sum);
    }
}




void simd_add(
    const std::bfloat16_t* input1,
    const std::bfloat16_t* input2,
    float* output,
    size_t size
) {
    size_t i = 0;
    constexpr size_t SIMD_WIDTH = 16;
    
    // AVX-512 vectorized loop
    for (; i + SIMD_WIDTH <= size; i += SIMD_WIDTH) {
        // Load 16 bfloat16 values and convert to float32
        __m512 a_vec = load_bfloat16_to_m512(input1 + i);
        __m512 b_vec = load_bfloat16_to_m512(input2 + i);
        
        // Add
        __m512 sum_vec = _mm512_add_ps(a_vec, b_vec);
        
        // Store as float32
        _mm512_storeu_ps(output + i, sum_vec);
    }

    // Scalar tail
    for (; i < size; ++i) {
        float sum = static_cast<float>(input1[i]) + static_cast<float>(input2[i]);
        output[i] = sum;
    }
}




void simd_fc1_bias_with_gelu(
    std::bfloat16_t* input, 
    std::bfloat16_t* bias, 
    std::bfloat16_t* output, 
    size_t size
){
    int i = 0;
    // Process 16 elements at a time using AVX-512
    for (; i + 15 < size; i += 16) {
        // Load 16 bfloat16 values from input and bias, convert to float
        __m512 input_vec = load_bfloat16_to_m512(input + i);
        __m512 bias_vec = load_bfloat16_to_m512(bias + i);
        
        // Add bias to input
        __m512 sum_vec = _mm512_add_ps(input_vec, bias_vec);
        
        // Apply GELU activation
        __m512 gelu_vec = gelu_tanh_avx512_simd(sum_vec);
        
        // Store result back as bfloat16
        store_m512_to_bfloat16(output + i, gelu_vec);
    }
    
    // Handle remaining elements with scalar loop
    for (; i < size; ++i) {
        float sum = static_cast<float>(input[i]) + static_cast<float>(bias[i]);
        // Scalar GELU approximation: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
        float x = sum;
        float x_cubed = x * x * x;
        float inner = 0.7978845608f * (x + 0.044715f * x_cubed);
        float tanh_approx = std::tanh(inner);
        float gelu = 0.5f * x * (1.0f + tanh_approx);
        output[i] = static_cast<std::bfloat16_t>(gelu);
    }
}




void fc1_bias_with_gelu_scalar_ref(
    const std::bfloat16_t* input,
    const std::bfloat16_t* bias,
    std::bfloat16_t* output,
    size_t size
) {
    size_t i = 0;
    // Process 16 elements at a time using AVX-512
    for (; i + 15 < size; i += 16) {
        // Load 16 bfloat16 values from input and bias, convert to float
        __m512 input_vec = load_bfloat16_to_m512(input + i);
        __m512 bias_vec = load_bfloat16_to_m512(bias + i);
        
        // Add bias to input
        __m512 sum_vec = _mm512_add_ps(input_vec, bias_vec);
        
        // Apply GELU activation
        __m512 gelu_vec = gelu_tanh_avx512_simd(sum_vec);
        
        // Store result back as bfloat16
        store_m512_to_bfloat16(output + i, gelu_vec);
    }

    constexpr double sqrt_2_over_pi = 0.7978845608028654;  // √(2/π)
    constexpr double coeff = 0.044715;

    for (; i < size; ++i) {
        // Convert to double for precision
        double x = static_cast<double>(input[i]);
        double b = static_cast<double>(bias[i]);
        double sum = x + b;

        // GELU approximation (tanh-based, high precision)
        double x_cubed = sum * sum * sum;
        double inner = sqrt_2_over_pi * (sum + coeff * x_cubed);
        double tanh_val = std::tanh(inner);
        double gelu = 0.5 * sum * (1.0 + tanh_val);

        // Store back to bfloat16
        output[i] = static_cast<std::bfloat16_t>(static_cast<float>(gelu));
    }
}






void gelu_bfloat16_ref(
    const float* input,
    std::bfloat16_t* output,
    size_t size
){
    size_t i = 0;
    // Process 16 elements at a time using AVX-512
    for (; i + 15 < size; i += 16) {
        // Load 16 float values from input
        __m512 input_vec = _mm512_loadu_ps(input + i);
        
        // Apply GELU activation
        __m512 gelu_vec = gelu_tanh_avx512_simd(input_vec);
        
        // Store result back as bfloat16
        store_m512_to_bfloat16(output + i, gelu_vec);
    }

    // Constants for the GELU approximation (tanh-based)
    constexpr double sqrt_2_over_pi = 0.7978845608028654;  // √(2/π)
    constexpr double coeff = 0.044715;

    for (; i < size; ++i) {
        // 1. Convert bfloat16 to double for high-precision computation
        double x = static_cast<double>(input[i]);

        // 3. Compute GELU approximation
        double x_cubed = x * x * x;
        double inner = sqrt_2_over_pi * (x + coeff * x_cubed);
        double tanh_val = std::tanh(inner);
        double gelu = 0.5 * x * (1.0 + tanh_val);

        // 4. Store back to bfloat16
        // This involves an intermediate cast to float, as a real bfloat16
        // constructor would typically take a float.
        output[i] = static_cast<std::bfloat16_t>(static_cast<float>(gelu));
    }
}


void gelu_bfloat16_ref(
    const std::bfloat16_t* input,
    std::bfloat16_t* output,
    size_t size
) {
    size_t i = 0;
    // Process 16 elements at a time using AVX-512
    for (; i + 15 < size; i += 16) {
        // Load 16 bfloat16 values from input and convert to float
        __m512 input_vec = load_bfloat16_to_m512(input + i);
        
        // Apply GELU activation
        __m512 gelu_vec = gelu_tanh_avx512_simd(input_vec);
        
        // Store result back as bfloat16
        store_m512_to_bfloat16(output + i, gelu_vec);
    }

    // Constants for the GELU approximation (tanh-based)
    constexpr double sqrt_2_over_pi = 0.7978845608028654;  // √(2/π)
    constexpr double coeff = 0.044715;

    for (; i < size; ++i) {
        // 1. Convert bfloat16 to double for high-precision computation
        double x = static_cast<double>(input[i]);

        // 3. Compute GELU approximation
        double x_cubed = x * x * x;
        double inner = sqrt_2_over_pi * (x + coeff * x_cubed);
        double tanh_val = std::tanh(inner);
        double gelu = 0.5 * x * (1.0 + tanh_val);

        // 4. Store back to bfloat16
        // This involves an intermediate cast to float, as a real bfloat16
        // constructor would typically take a float.
        output[i] = static_cast<std::bfloat16_t>(static_cast<float>(gelu));
    }
}


