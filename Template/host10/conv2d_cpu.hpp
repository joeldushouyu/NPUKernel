#ifndef __CONV2d_CPU__
#define __CONV2d_CPU__
#include <vector>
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
#include <immintrin.h>
#include <algorithm> // For std::min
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



/*
std::vector<float> conv2d_avx512(
    const std::vector<float>& image,
    const std::vector<float>& kernel,
    int C_in, int H, int W,
    int C_out, int K,
    int stride);
*/
void conv2d_nosimd_ptr(
     const float* __restrict img,
    const float* __restrict ker,
    const float* __restrict bias,
    float* __restrict out,
    int C_in, int H, int W,
    int C_out, int K,
    int stride);

void conv2d_avx512_bf16_ptr_bias_hwc_out(
    const std::bfloat16_t* image,
    const float* kernel,
    const float* bias,
    std::bfloat16_t* output,
    int C_in, int H, int W,
    int C_out, int K,
    int stride);



#endif