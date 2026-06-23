#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <aie_api/aie.hpp>
#include "conv2d_common.h"


extern "C"
{
    // // C_out_per_CT, C_in, Kernel_row, kernel_col
    // void conv2d_test_kernel_4_3_3_3_in_4x8x4(const float* kernel_ptr, const float *in_ptr, 
    //     float* res_ptr1,
    //     int32 A_col, int32 stride

    // ){  
    //     constexpr int C_out_per_CT = 4;
    //     constexpr int C_in = 3;
    //     constexpr int  kernel_row = 3;
    //     constexpr int kernel_col = 3;
    //     constexpr int r= 4;
    //     constexpr int s = 8;
    //     constexpr int t = 4;

    //     aie::accum<accfloat, 16> mat_res = aie::zeros<accfloat, 16>();
    //     matmul_unligned_rxt_float_large_kernel_4_8_4<r,s,t, 
    //     kernel_row, kernel_col,
    //     C_in, C_out_per_CT
    //     >(
    //         A_col, stride, kernel_ptr, in_ptr, mat_res
    //     );

    //     //TODO: for now
    //     //DEBUG: stage
    //     // aie::store_unaligned_v( res_ptr1, mat_res.template to_vector<float>());
    
    //     aie::vector<float, 16> res_f = mat_res.template to_vector<float>();
    //     // pass throught that give first 16 data of kernel
    //     for(int i = 0; i < 16; i++){
    //         *(res_ptr1+i) = res_f.get(i);
    //     }
    // }


    // C_in, Kernel_row, kernel_col
    void conv2d_test_kernel_3_14_14_in_4x8x4(const float* kernel_ptr, const float *matrix_in_ptr, 
        float* res_ptr1,
        int32 CT_input_line_buffer_col, int32 CT_output_line_buffer_col,
        int32 CT_input_col_process_per_t,
        int32 stride, int32 padding,
        int32 CT_output_line_buffer_row
    ){  
        //NOTE: CT_in_line_buffer_row should == kernel_row
        constexpr int C_in = 3;
        constexpr int  kernel_row = 14;
        constexpr int kernel_col = 14;
        constexpr int r= 4;
        constexpr int s = 8;
        constexpr int t = 4;


        constexpr int kernel_size = kernel_row * kernel_col;
        constexpr int kernel_size_ceil_div_s = (kernel_size + s - 1) / s;
        
        // CT_output_line_buffer_col=8;
        // CT_input_col_process_per_t = 4;
        
        //TODO: assume CT_output_line_buffer_row is divisible by r and CT_output_line_buffer_col div by t
        //NTOE: the res_ptr is row major for (rxt block), but blocks also is row major col
        for(int output_col_block_idx = 0; output_col_block_idx< CT_output_line_buffer_col/t; output_col_block_idx++){

            const float * cur_matrix_block_ptr = matrix_in_ptr + output_col_block_idx* CT_input_col_process_per_t;

            for(int  output_row_block_idx =0; output_row_block_idx< CT_output_line_buffer_row/r; output_row_block_idx ++ ){
                // each time process `r` kernels
\
                float* res_block_ptr = res_ptr1 +  output_col_block_idx* (r* t )  +  output_row_block_idx*(r *  CT_output_line_buffer_col)   ;  //TODO: t is for now
                
                const float* cur_kernel_block_ptr = kernel_ptr + output_row_block_idx*(r* (s*kernel_size_ceil_div_s) ); 

                aie::accum<accfloat, 16> mat_res = aie::zeros<accfloat, 16>();
                matmul_unligned_rxt_float_large_kernel_4_8_4<r,s,t, 
                kernel_row, kernel_col,
                kernel_size_ceil_div_s,  kernel_size,
                C_in>(
                    CT_input_line_buffer_col, stride, CT_output_line_buffer_row, 
                    cur_kernel_block_ptr, cur_matrix_block_ptr, mat_res
                );

                //TODO: for now
                // aie::store_unaligned_v( res_block_ptr, mat_res.template to_vector<float>());
            
                aie::vector<float, 16> res_f = mat_res.template to_vector<float>();
                // pass throught that give first 16 data of kernel
                for(int i = 0; i < 16; i++){
                    *(res_block_ptr+i) = res_f.get(i);
                }
            }
        }

    }
}