#ifndef __CONV2d_COMMON__H__
#define __CONV2d_COMMON__H__

#include <cmath>

#define NOCPP
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <type_traits>
#include <aie_api/aie.hpp>
#include "../../../mlir-aie/aie_kernels/aie_kernel_utils.h" //TODO: a better method?

// TODO: caller should hanlde if div_by_r and div_by_t issues  by special logics???

template <unsigned r, unsigned s, unsigned t, 
int kernel_row_size, int kernel_col_size,
int kernel_size_ceil_div_s,  int kernel_size, 
int C_in>
void matmul_unligned_rxt_float_large_kernel_4_8_4(
    int CT_input_line_buffer_col, int stride, int CT_output_line_buffer_row,
    const float *kernels_ptr, const float *line_buffer_ptr,
    aie::accum<accfloat, 16> &mat_res)
{
    static_assert(r == 4);
    static_assert(s == 8);
    static_assert(t == 4);
    // const int kernel_size = kernel_row_size * kernel_col_size;
    static_assert(kernel_size == kernel_row_size * kernel_col_size );
    // const int kernel_size_ceil_to_s = (kernel_size + s - 1) / s;
    static_assert(kernel_size_ceil_div_s ==  (kernel_size + s - 1) / s);
    
    //NOTE: CT_output_line_buffer_row should be divisible by r
    static_assert(kernel_size >= s); // Thus, does not work for 2x2 or smaller kernel

    const int line_buffer_row_size = kernel_row_size;

    //  kernels_ptr(the kernel matrix) is a row-major(block form) r x s block that has data layout of
    // [C_in, CT_output_line_buffer_row/r, (kernel_size_ceil_to_s)/s   ]

    // NOTE: line_buffer_row_size == kernel_row_size for line buffer
    //  matrix in is also a row major that is [C_in, line_buffer_row_size* CT_input_line_buffer_col]

    // assume line_buffer_ptr is a row-major of kernel_row x  A_col_size ( >= kernel_col but is not necessarily divisble by kernel_col)

    constexpr int kernel_size_div_s = kernel_size / s; //(kernel_size + s -1)/s;

    for (int C_in_idx = 0; C_in_idx < C_in; C_in_idx++)
    {

        const float *cur_dim_line_buffer_ptr = line_buffer_ptr + C_in_idx * (line_buffer_row_size * CT_input_line_buffer_col);
        const float *cur_dim_kernels_ptr = kernels_ptr + C_in_idx * (CT_output_line_buffer_row * (kernel_size_ceil_div_s* s));

        int s_multiple_idx = 0;
        for (; s_multiple_idx < kernel_size_div_s; s_multiple_idx++)
        {
            // each time process s element

            // form the A matrix of rxs
            // notE: load_v has to be 16 float
            aie::vector<float, 16> A_row_0_1 = aie::load_v(cur_dim_kernels_ptr + s_multiple_idx * (r * s));
            aie::vector<float, 16> A_row_2_3 = aie::load_v(cur_dim_kernels_ptr + s_multiple_idx * (r * s) + 16);
            aie::vector<float, r * s> A_comb = aie::concat(A_row_0_1, A_row_2_3);

            aie::vector<float, s * t> B_comb;
            // Note: B_cols is row major order, so

            for (int i = 0; i < s; i++)
            {

                int ele_index = i + s_multiple_idx * s;
                int offset = (ele_index / kernel_col_size) * CT_input_line_buffer_col + (ele_index % kernel_col_size);
                for (int j = 0; j < t; j++)
                {
                    B_comb.set(*(cur_dim_line_buffer_ptr + offset + j * stride), i * t + j);
                }
            }

            mat_res = mac_4x8_8x4_fp32(A_comb, B_comb, mat_res, false);
        }

        // If have any remainder value
        if (kernel_size % s != 0)
        {
            // s_multiple_idx = kernel_size_div_s;
            //  do normal load for A, but padd zeros on B
            aie::vector<float, 16> A_row_0_1 = aie::load_v(cur_dim_kernels_ptr + s_multiple_idx * (r * s));
            aie::vector<float, 16> A_row_2_3 = aie::load_v(cur_dim_kernels_ptr + s_multiple_idx * (r * s) + 16);

            aie::vector<float, r * s> A_comb = aie::concat(A_row_0_1, A_row_2_3);

            aie::vector<float, s * t> B_comb = aie::zeros<float, s * t>(); // set to zeros, so cancel the invalid values in A_comb
            for (int i = 0; i < kernel_size % s; i++)
            {

                int ele_index = i + s_multiple_idx * s;
                int offset = (ele_index / kernel_col_size) * CT_input_line_buffer_col + (ele_index % kernel_col_size);

                for (int j = 0; j < t; j++)
                {
                    B_comb.set(*(cur_dim_line_buffer_ptr + offset + j * stride), i * t + j);
                }
            }

            mat_res = mac_4x8_8x4_fp32(A_comb, B_comb, mat_res, false);
        }
    }
}

// template< unsigned r, unsigned s, unsigned t>
// void process_line_buffer_float(float *line_buffer_in, float*kernel_in, 
//     int num_of_kernel, int num_line_buffer_col, // column number produced in this line buffer
//     int kernel_row, int kernel_col,
//     int channel_in,
// ){

//     static_assert(r== 4 && s==8 && t== 4); // the only option in MM

//     // assume kernel_in is row-major of #kkernel x kernel_row x kernel_height

//     //note: num_of_kernel is not necessary divisblye by r

//     const int num_kernel_div_r_ceil =(num_of_kernel + r - 1) / r;
    
//     const int num_line_buffer_col_div_t = (num_line_buffer_col+t -1) / t;
//     const int kernel_size =kernel_row * kernel_col;
//     const int num_kernel_size_div_s = ( kernel_size +s -1)/s;

//     for(int ker_row_idx = 0; ker_row_idx< num_kernel_div_r_ceil; ker_row_idx++){

//         for(int line_buf_col_idx = 0; line_buf_col_idx < num_line_buffer_col_div_t; line_buf_col_idx++){

//             for(int  )
//                 // each C_in channel
//                     // then do the MM?
//         }

//     }

// }

// // assume kernel is in column major with size of 

// template<
// typename T,
// unsigned r, unsigned s, unsigned t>
// void conv2d_kernel_common(
//     int kernel_row, int kernel_col, int in_matrix_row, int in_matrix_col, 
//     int C_in, int C_out,

//     int line_buffer_col,
//     T* kernel_ptr, T*in_matrix_ptr
// ){


//     // each line buffer should be size of kernel_row * line_buffer_col
//     // line_buffer_col is a multiple of kernel_col and is divisblye by in_matrix_col
//     const unsigned int line_buffer_row = kernel_row;
//     const unsigned int in_mat_col_div_line_buf_col= in_matrix_col / line_buffer_col;

//     const unsigned int in_mat_row_div_line_buf_row = in_matrix_row / line_buffer_row;



//     for(unsigned int line_buf_row_idx = 0; line_buf_row_idx< in_mat_row_div_line_buf_row; line_buf_row_idx++){

//         // process each linne buffer


//     }



// }

#endif