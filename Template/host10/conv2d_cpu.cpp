#include "conv2d_cpu.hpp"
#include "typedef.hpp"

void conv2d_nosimd_ptr(
    const float* __restrict img,
    const float* __restrict ker,
    const float* __restrict bias,
    float* __restrict out,
    int C_in, int H, int W,
    int C_out, int K,
    int stride) {

    int H_out = (H - K) / stride + 1;
    int W_out = (W - K) / stride + 1;

    for (int h_out = 0; h_out < H_out; ++h_out) {
        for (int w_out = 0; w_out < W_out; ++w_out) {
            for (int c_out = 0; c_out < C_out; ++c_out) {

                float acc = 0.0f;

                for (int c_in = 0; c_in < C_in; ++c_in) {
                    for (int kh = 0; kh < K; ++kh) {
                        for (int kw = 0; kw < K; ++kw) {

                            int h_in = h_out * stride + kh;
                            int w_in = w_out * stride + kw;

                            int img_idx = c_in * H * W + h_in * W + w_in;
                            int ker_idx = c_out * C_in * K * K + c_in * K * K + kh * K + kw;

                            acc += img[img_idx] * ker[ker_idx];
                        }
                    }
                }

                int out_idx = c_out * H_out * W_out + h_out * W_out + w_out;
                out[out_idx] = acc + bias[c_out];
            }
        }
    }
}
std::vector<std::vector<float>> conv2d_multi_kernel(
    const std::vector<float>& input,
    int C_in, int H_in, int W_in,
    const std::vector<std::vector<float>>& kernels,
    int K, int padding, int stride)
{
    // --- 1. Calculate output dimensions ---
    int C_out = kernels.size();
    int H_out = (H_in + 2 * padding - K) / stride + 1;
    int W_out = (W_in + 2 * padding - K) / stride + 1;

    // --- 2. Create the output structure ---
    std::vector<std::vector<float>> outputs(C_out, std::vector<float>(H_out * W_out, 0.0f));

    // --- 3. Create a padded input tensor that respects the CHW layout ---
    // This is a critical step. Instead of using OpenCV's border function which
    // misinterpreted the layout, we manually create a padded tensor.
    int H_pad = H_in + 2 * padding;
    int W_pad = W_in + 2 * padding;
    std::vector<float> padded_input(C_in * H_pad * W_pad, 0.0f);

    for (int c = 0; c < C_in; ++c) {
        for (int h = 0; h < H_in; ++h) {
            for (int w = 0; w < W_in; ++w) {
                // Index in the original, unpadded input
                int original_idx = c * H_in * W_in + h * W_in + w;
                // Corresponding index in the new, padded input
                int padded_idx = c * H_pad * W_pad + (h + padding) * W_pad + (w + padding);
                padded_input[padded_idx] = input[original_idx];
            }
        }
    }

    // --- 4. Perform convolution with correct CHW indexing ---
    for (int co = 0; co < C_out; ++co) { // Loop over output channels
        const std::vector<float>& current_kernel = kernels[co];

        for (int ho = 0; ho < H_out; ++ho) { // Loop over output height
            for (int wo = 0; wo < W_out; ++wo) { // Loop over output width
                
                float acc = 0.0f; // Accumulator for the dot product

                // Apply the filter by iterating through its dimensions
                for (int ci = 0; ci < C_in; ++ci) { // Loop over input channels
                    for (int kh = 0; kh < K; ++kh) { // Loop over kernel height
                        for (int kw = 0; kw < K; ++kw) { // Loop over kernel width
                            
                            // Calculate the input coordinates in the padded tensor
                            int h_in_padded = ho * stride + kh;
                            int w_in_padded = wo * stride + kw;

                            // Calculate the 1D indices for the padded input and the kernel
                            int input_idx = ci * H_pad * W_pad + h_in_padded * W_pad + w_in_padded;
                            int kernel_idx = ci * K * K + kh * K + kw;

                            // Perform the multiplication and add to the accumulator
                            acc += padded_input[input_idx] * current_kernel[kernel_idx];
                        }
                    }
                }
                // Store the final computed value in the output tensor
                outputs[co][ho * W_out + wo] = acc;
            }
        }
    }

    return outputs;
}








/**
 * @brief Performs 2D convolution using AVX512 with a bfloat16 input, adds a bias, and stores the output as bfloat16.
 *
 * @param image Pointer to the input image data as bfloat16 (layout: C_in, H, W).
 * @param kernel Pointer to the kernel/filter data as float (layout: C_out, C_in, K, K).
 * @param bias Pointer to the bias data as float (layout: C_out).
 * @param output Pointer to the output buffer as bfloat16 (layout: H_out*W_out, C_out).
 * @param C_in Number of input channels.
 * @param H Input image height.
 * @param W Input image width.
 * @param C_out Number of output channels (filters).
 * @param K Kernel size (KxK).
 * @param stride Convolution stride.
 */
void conv2d_avx512_bf16_ptr_bias_hwc_out(
    const std::bfloat16_t* image,
    const float* kernel,
    const float* bias,
    std::bfloat16_t* output,
    int C_in, int H, int W,
    int C_out, int K,
    int stride) {

    // Calculate output dimensions
    int H_out = (H - K) / stride + 1;
    int W_out = (W - K) / stride + 1;
    
    assert(W_out % 16 == 0 && "Output width must be divisible by 16 for this AVX-512 implementation.");
    assert(C_out % 14 == 0 && "Output channels must be divisible by 14 for this implementation.");


    // Use __restrict to indicate that pointers do not alias.
    const std::bfloat16_t* __restrict img = image;
    const float* __restrict ker = kernel;
    const float* __restrict b = bias;
    std::bfloat16_t* __restrict out = output;

    const int C_OUT_BLOCK_SIZE = 14;

    if (stride == 1) {
        // OPTIMIZED PATH FOR STRIDE = 1
        for (int h_out = 0; h_out < H_out; ++h_out) {
            for (int w_out = 0; w_out < W_out; w_out += 16) {
                for (int c_out_b = 0; c_out_b < C_out; c_out_b += C_OUT_BLOCK_SIZE) {
                    
                    int current_block_size = std::min(C_OUT_BLOCK_SIZE, C_out - c_out_b);
                    __m512 acc[C_OUT_BLOCK_SIZE];
                    for (int i = 0; i < current_block_size; ++i) {
                        acc[i] = _mm512_setzero_ps();
                    }

                    for (int c_in = 0; c_in < C_in; ++c_in) {
                        for (int kh = 0; kh < K; ++kh) {
                            for (int kw = 0; kw < K; ++kw) {
                                int h_in = h_out + kh;
                                int w_in = w_out + kw;
                                const std::bfloat16_t* img_ptr = img + c_in * H * W + h_in * W + w_in;
                                
                                __m256i bf16_vals_i = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(img_ptr));
                                __m512 img_vals = _mm512_cvtpbh_ps(reinterpret_cast<__m256bh>(bf16_vals_i));

                                for (int i = 0; i < current_block_size; ++i) {
                                    int c_out = c_out_b + i;
                                    int kernel_idx = c_out * C_in * K * K + c_in * K * K + kh * K + kw;
                                    __m512 ker_val = _mm512_set1_ps(ker[kernel_idx]);
                                    acc[i] = _mm512_fmadd_ps(img_vals, ker_val, acc[i]);
                                }
                            }
                        }
                    }

                    // ### MODIFICATION START ###
                    // Add bias and store results with new [H_out*W_out, C_out] layout.
                    float temp_results[C_OUT_BLOCK_SIZE][16];

                    // Step 1: Add bias and store accumulator results into a temporary FP32 buffer.
                    for (int i = 0; i < current_block_size; ++i) {
                        int c_out = c_out_b + i;
                        __m512 bias_vec = _mm512_set1_ps(b[c_out]);
                        __m512 result_fp32 = _mm512_add_ps(acc[i], bias_vec);
                        _mm512_storeu_ps(temp_results[i], result_fp32);
                    }

                    // Step 2: Transpose data from the temporary buffer to the final output buffer,
                    // converting to bfloat16. This reorders the data for the channels-last layout.
                    for (int j = 0; j < 16; ++j) { // Iterate over the 16 horizontal pixel positions.
                        // Calculate the base index for the current output pixel (h_out, w_out + j).
                        int pixel_base_idx = (h_out * W_out + w_out + j) * C_out;
                        // Get a pointer to the start of the channel block for this pixel.
                        std::bfloat16_t* out_ptr = out + pixel_base_idx + c_out_b;

                        // Write the channel data for this single pixel.
                        for (int i = 0; i < current_block_size; ++i) {
                            out_ptr[i] = static_cast<std::bfloat16_t>(temp_results[i][j]);
                        }
                    }
                    // ### MODIFICATION END ###
                }
            }
        }
    } else {
        // GENERAL PATH FOR STRIDE > 1
        for (int h_out = 0; h_out < H_out; ++h_out) {
            for (int w_out = 0; w_out < W_out; w_out += 16) {
                for (int c_out_b = 0; c_out_b < C_out; c_out_b += C_OUT_BLOCK_SIZE) {
                    
                    int current_block_size = std::min(C_OUT_BLOCK_SIZE, C_out - c_out_b);
                    __m512 acc[C_OUT_BLOCK_SIZE];
                    for (int i = 0; i < current_block_size; ++i) {
                        acc[i] = _mm512_setzero_ps();
                    }

                    for (int c_in = 0; c_in < C_in; ++c_in) {
                        for (int kh = 0; kh < K; ++kh) {
                            for (int kw = 0; kw < K; ++kw) {
                                int h_in = h_out * stride + kh;
                                int w_in = w_out * stride + kw;
                                const std::bfloat16_t* img_ptr = img + c_in * H * W + h_in * W + w_in;

                                float temp_floats[16];
                                for(int j = 0; j < 16; ++j) {
                                    temp_floats[j] = static_cast<float>(img_ptr[j * stride]);
                                }
                                __m512 img_vals = _mm512_loadu_ps(temp_floats);

                                for (int i = 0; i < current_block_size; ++i) {
                                    int c_out = c_out_b + i;
                                    int kernel_idx = c_out * C_in * K * K + c_in * K * K + kh * K + kw;
                                    __m512 ker_val = _mm512_set1_ps(ker[kernel_idx]);
                                    acc[i] = _mm512_fmadd_ps(img_vals, ker_val, acc[i]);
                                }
                            }
                        }
                    }

                    // ### MODIFICATION START ###
                    // Add bias and store results with new [H_out*W_out, C_out] layout.
                    float temp_results[C_OUT_BLOCK_SIZE][16];

                    // Step 1: Add bias and store accumulator results into a temporary FP32 buffer.
                    for (int i = 0; i < current_block_size; ++i) {
                        int c_out = c_out_b + i;
                        __m512 bias_vec = _mm512_set1_ps(b[c_out]);
                        __m512 result_fp32 = _mm512_add_ps(acc[i], bias_vec);
                        _mm512_storeu_ps(temp_results[i], result_fp32);
                    }

                    // Step 2: Transpose data from the temporary buffer to the final output buffer,
                    // converting to bfloat16. This reorders the data for the channels-last layout.
                    for (int j = 0; j < 16; ++j) { // Iterate over the 16 horizontal pixel positions.
                        // Calculate the base index for the current output pixel (h_out, w_out + j).
                        int pixel_base_idx = (h_out * W_out + w_out + j) * C_out;
                        // Get a pointer to the start of the channel block for this pixel.
                        std::bfloat16_t* out_ptr = out + pixel_base_idx + c_out_b;

                        // Write the channel data for this single pixel.
                        for (int i = 0; i < current_block_size; ++i) {
                            out_ptr[i] = static_cast<std::bfloat16_t>(temp_results[i][j]);
                        }
                    }
                    // ### MODIFICATION END ###
                }
            }
        }
    }
}

