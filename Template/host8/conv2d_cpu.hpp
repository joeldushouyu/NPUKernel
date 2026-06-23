#ifndef __CONV2d_CPU__
#define __CONV2d_CPU__
#include <vector>
#include <opencv2/opencv.hpp>
#include <iostream>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdfloat>

#include "typedef.hpp"
#include "npu_utils.hpp"

template <typename T>
void flatten_2d_row_major(const std::vector<std::vector<T>> &input_2d, std::vector<T> &output_flat)
{
    output_flat.clear();

    size_t total_elements = 0;
    for (const auto &row : input_2d)
    {
        total_elements += row.size();
    }
    output_flat.reserve(total_elements);

    for (const auto &row : input_2d)
    {
        output_flat.insert(output_flat.end(), row.begin(), row.end());
    }
}

template <typename T>
void convert_bo_Buffer_to_vector(std::vector<T> &vec_out, buffer<T> &buffer_in,
                                 size_t buffer_in_size, size_t buffer_in_offset)
{
    assert(vec_out.size() == 0);
    for (int i = 0; i < buffer_in_size; i++)
    {
        vec_out.push_back(buffer_in[i + buffer_in_offset]);
    }
}

template <typename T>
void convert_vector_to_bo_buffer(buffer<T> &buffer_out, std::vector<T> &vec_in)
{
    // assume buffer is already allocated
    for (int i = 0; i < vec_in.size(); i++)
    {
        buffer_out[i] = vec_in.at(i);
    }
}


std::vector<std::vector<float>> conv2d_multi_kernel(
    const std::vector<float> &input,
    int C_in, int H_in, int W_in,
    const std::vector<std::vector<float>> &kernels,
    int K, int padding, int stride);

// std::vector<std::vector<float>> conv2d_multi_kernel(
//     const std::vector<float>& input,
//     int C_in, int H_in, int W_in,
//     const std::vector<std::vector<float>>& kernels,
//     int K, int padding, int stride
// ) {
//     int C_out = kernels.size();
//     int H_out = (H_in + 2 * padding - K) / stride + 1;
//     int W_out = (W_in + 2 * padding - K) / stride + 1;

//     std::vector<std::vector<float>> result(C_out, std::vector<float>(H_out * W_out, 0));

//     for (int co = 0; co < C_out; ++co) {
//         const std::vector<float>& kernel = kernels[co];
//         for (int ho = 0; ho < H_out; ++ho) {
//             for (int wo = 0; wo < W_out; ++wo) {
//                 float acc = 0.0f;

//                 for (int ci = 0; ci < C_in; ++ci) {
//                     for (int kh = 0; kh < K; ++kh) {
//                         for (int kw = 0; kw < K; ++kw) {
//                             int ih = ho * stride + kh - padding;
//                             int iw = wo * stride + kw - padding;

//                             if (ih >= 0 && ih < H_in && iw >= 0 && iw < W_in) {
//                                 int input_idx = ci * H_in * W_in + ih * W_in + iw;
//                                 int kernel_idx = ci * K * K + kh * K + kw;
//                                 acc += input[input_idx] * kernel[kernel_idx];
//                             }
//                         }
//                     }
//                 }

//                 result[co][ho * W_out + wo] = acc;
//             }
//         }
//     }

//     return result;
// }
// 3D Convolution for RGB (C=3) single kernel

void dataTransformOnKernelData(
    int K_Row, int K_Column, int C_out, int C_in,
    int r, int s,
    int kernel_in_size_theory, int kernel_in_size_padded,

    std::vector<dtype_in> kernels_cpu_flatten,

    buffer<dtype_in> &kernel_0_reorded, bool print_debug_info);

template <typename T_in, typename T_out>
void print_convolution_details(
    const std::vector<T_in> &input_matrix,
    int C_in, int H_in, int W_in,
    const std::vector<std::vector<T_in>> &kernels,
    int K,
    const std::vector<std::vector<T_out>> &output_results,
    int H_out, int W_out)
{
    // Print Input Matrix
    std::cout << "\n--- Input Matrix (C=" << C_in << ", H=" << H_in << ", W=" << W_in << ") ---\n";
    for (int c = 0; c < C_in; ++c)
    {
        std::cout << "Channel " << c << ":\n";
        for (int i = 0; i < H_in; ++i)
        {
            for (int j = 0; j < W_in; ++j)
            {
                std::cout << std::setw(4) << input_matrix[c * H_in * W_in + i * W_in + j];
            }
            std::cout << "\n";
        }
    }

    // Print Kernels
    std::cout << "\n--- Kernels (Count=" << kernels.size() << ", C_in=" << C_in << ", K=" << K << ") ---\n";
    for (size_t k = 0; k < kernels.size(); ++k)
    {
        std::cout << "Kernel " << k << ":\n";
        const auto &kernel = kernels[k];
        for (int c = 0; c < C_in; ++c)
        {
            std::cout << "  Channel " << c << ":\n";
            for (int i = 0; i < K; ++i)
            {
                for (int j = 0; j < K; ++j)
                {
                    std::cout << std::setw(4) << kernel[c * K * K + i * K + j];
                }
                std::cout << "\n";
            }
        }
        std::cout << "\n";
    }

    // Print Output
    std::cout << "--- Output Results ---\n";
    for (size_t co = 0; co < output_results.size(); ++co)
    {
        std::cout << "Output from Kernel " << co << " (H=" << H_out << ", W=" << W_out << "):\n";
        for (int i = 0; i < H_out; ++i)
        {
            for (int j = 0; j < W_out; ++j)
            {
                std::cout << " "<< std::fixed << std::setprecision(2)  <<  output_results[co][i * W_out + j];
            }
            std::cout << "\n";
        }
        std::cout << "\n";
    }
}

#endif