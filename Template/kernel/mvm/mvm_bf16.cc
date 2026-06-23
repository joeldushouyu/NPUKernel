

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "../zero.h"
#include <aie_api/aie.hpp>
#include "../passThroughCommon.hpp"

#include "../common_external.hpp"
#include "mvm_bf16.hpp"
extern "C" {



    void MVM_bf16_block_32_64_16_with_bias(
        bfloat16* mat_in_ping, bfloat16* mat_in_pong, 
        bfloat16* vec_in,  // assume each buffer is store as 1xtotal_mat_col size already
        bfloat16* output_ping, bfloat16* output_pong,
        float* result_acc_ptr, bfloat16* bias_ptr,

        int32_t total_mat_row, int32_t total_mat_col,
        int32_t num_MAT_in_blocks_for_bias, // how many MAT_IN_BLOCK_SIZE to load for bias, should be (total_mat_row + MAT_IN_BLOCK_SIZE-1) / (MAT_IN_BLOCK_SIZE)
        int32_t *input_ping_pong_flag, int32_t *output_ping_pong_flag,

        int32_t mat_in_prod_lock, int32_t mat_in_con_lock,
        int32_t vec_in_prod_lock, int32_t vec_in_con_lock,
        int32_t output_prod_lock, int32_t output_con_lock

    ){
        constexpr int BLOCK_ROWS = 32;
        constexpr int BLOCK_COLS = 64;
        constexpr int TILE_ROWS = 16; // should be factor of BLOCK_ROWS
        
        constexpr int MAT_IN_BLOCK_SIZE = BLOCK_ROWS * BLOCK_COLS;
        //NOTE: each mat_in_ping/pong is size of BLOCK_ROWS X BLOCK_COLS



        // NOTE: assume total_mat_row%BLOCK_ROWS == 0
        // also assume total_mat_col%BLOCK_COLS == 0
        
        bfloat16* cur_output_ptr;
        bfloat16* cur_mat_ptr;

        acquire_greater_equal(vec_in_con_lock, 1);
        
        // At very beginning, the first few  matrix_in_ping/pong is used for loading the bias buffer 
        //Note: bias_ptr is size of 1xtotal_mat_row
        // but bias_ptr is not padded into MAT_IN_BLOCK_SIZE
        {   
            for(int i = 0; i < num_MAT_in_blocks_for_bias; i++){
                if(*input_ping_pong_flag == 0){
                    cur_mat_ptr  = mat_in_ping;
                    *input_ping_pong_flag = 1;
                }else{
                    cur_mat_ptr  = mat_in_pong;
                    *input_ping_pong_flag = 0;
                }

                acquire_greater_equal(mat_in_con_lock, 1);
                copy_bf16_to_bf16<MAT_IN_BLOCK_SIZE>(bias_ptr + i*MAT_IN_BLOCK_SIZE, cur_mat_ptr);
                release(mat_in_prod_lock, 1);
            }   

        }


        for(int row_idx = 0; row_idx< total_mat_row; row_idx += BLOCK_ROWS){
            // instead of loading zero, we load the bias value here
            copy_bf16_to_float<BLOCK_ROWS>(result_acc_ptr, bias_ptr + row_idx);

            acquire_greater_equal(output_prod_lock, 1);

            if(*output_ping_pong_flag == 0 ){
                cur_output_ptr = output_ping;
                *output_ping_pong_flag = 1;
            }else{
                cur_output_ptr = output_pong;
                *output_ping_pong_flag = 0;
            }

            for(int col_idx = 0; col_idx < total_mat_col; col_idx += BLOCK_COLS){

                if(*input_ping_pong_flag == 0){
                    cur_mat_ptr  = mat_in_ping;
                    *input_ping_pong_flag = 1;
                }else{
                    cur_mat_ptr  = mat_in_pong;
                    *input_ping_pong_flag = 0;
                }                

                acquire_greater_equal(mat_in_con_lock, 1);

                matvec_vectorized_Bf16_col_major<BLOCK_ROWS, BLOCK_COLS, TILE_ROWS>(
                    cur_mat_ptr, 
                    vec_in+col_idx,
                    result_acc_ptr
                );
                release(mat_in_prod_lock, 1);                

            } // end of for col_idx

            copy_float_to_bf16<BLOCK_ROWS>(cur_output_ptr + row_idx, result_acc_ptr);
            release(output_con_lock, 1);

        }

        release(vec_in_prod_lock, 1);


    }

    void MVM_bf16_block_32_64_32_with_bias(
        bfloat16* mat_in_ping, bfloat16* mat_in_pong, 
        bfloat16* vec_in,  // assume each buffer is store as 1xtotal_mat_col size already
        bfloat16* output_ping, bfloat16* output_pong,
        float* result_acc_ptr, bfloat16* bias_ptr,

        int32_t total_mat_row, int32_t total_mat_col,
        int32_t num_MAT_in_blocks_for_bias, // how many MAT_IN_BLOCK_SIZE to load for bias, should be (total_mat_row + MAT_IN_BLOCK_SIZE-1) / (MAT_IN_BLOCK_SIZE)
        int32_t *input_ping_pong_flag, int32_t *output_ping_pong_flag,

        int32_t mat_in_prod_lock, int32_t mat_in_con_lock,
        int32_t vec_in_prod_lock, int32_t vec_in_con_lock,
        int32_t output_prod_lock, int32_t output_con_lock

    ){
        constexpr int BLOCK_ROWS = 32;
        constexpr int BLOCK_COLS = 64;
        constexpr int TILE_ROWS = 32; // should be factor of BLOCK_ROWS
        
        constexpr int MAT_IN_BLOCK_SIZE = BLOCK_ROWS * BLOCK_COLS;
        //NOTE: each mat_in_ping/pong is size of BLOCK_ROWS X BLOCK_COLS



        // NOTE: assume total_mat_row%BLOCK_ROWS == 0
        // also assume total_mat_col%BLOCK_COLS == 0
        
        bfloat16* cur_output_ptr;
        bfloat16* cur_mat_ptr;

        acquire_greater_equal(vec_in_con_lock, 1);
        
        // At very beginning, the first few  matrix_in_ping/pong is used for loading the bias buffer 
        //Note: bias_ptr is size of 1xtotal_mat_row
        // but bias_ptr is not padded into MAT_IN_BLOCK_SIZE
        {   
            for(int i = 0; i < num_MAT_in_blocks_for_bias; i++){
                if(*input_ping_pong_flag == 0){
                    cur_mat_ptr  = mat_in_ping;
                    *input_ping_pong_flag = 1;
                }else{
                    cur_mat_ptr  = mat_in_pong;
                    *input_ping_pong_flag = 0;
                }

                acquire_greater_equal(mat_in_con_lock, 1);
                copy_bf16_to_bf16<MAT_IN_BLOCK_SIZE>(bias_ptr + i*MAT_IN_BLOCK_SIZE, cur_mat_ptr);
                release(mat_in_prod_lock, 1);
            }   

        }


        for(int row_idx = 0; row_idx< total_mat_row; row_idx += BLOCK_ROWS){
            // instead of loading zero, we load the bias value here
            copy_bf16_to_float<BLOCK_ROWS>(result_acc_ptr, bias_ptr + row_idx);

            acquire_greater_equal(output_prod_lock, 1);

            if(*output_ping_pong_flag == 0 ){
                cur_output_ptr = output_ping;
                *output_ping_pong_flag = 1;
            }else{
                cur_output_ptr = output_pong;
                *output_ping_pong_flag = 0;
            }

            for(int col_idx = 0; col_idx < total_mat_col; col_idx += BLOCK_COLS){

                if(*input_ping_pong_flag == 0){
                    cur_mat_ptr  = mat_in_ping;
                    *input_ping_pong_flag = 1;
                }else{
                    cur_mat_ptr  = mat_in_pong;
                    *input_ping_pong_flag = 0;
                }                

                acquire_greater_equal(mat_in_con_lock, 1);

                matvec_vectorized_Bf16_col_major<BLOCK_ROWS, BLOCK_COLS, TILE_ROWS>(
                    cur_mat_ptr, 
                    vec_in+col_idx,
                    result_acc_ptr
                );
                release(mat_in_prod_lock, 1);                

            } // end of for col_idx

            copy_float_to_bf16<BLOCK_ROWS>(cur_output_ptr + row_idx, result_acc_ptr);
            release(output_con_lock, 1);

        }

        release(vec_in_prod_lock, 1);


    }

    void MVM_bf16_block_32_64_32(
        bfloat16* mat_in_ping, bfloat16* mat_in_pong, 
        bfloat16* vec_in,  // assume each buffer is store as 1xtotal_mat_col size already
        bfloat16* output_ping, bfloat16* output_pong,
        float* result_acc_ptr,

        int32_t total_mat_row, int32_t total_mat_col,
        int32_t *input_ping_pong_flag, int32_t *output_ping_pong_flag,

        int32_t mat_in_prod_lock, int32_t mat_in_con_lock,
        int32_t vec_in_prod_lock, int32_t vec_in_con_lock,
        int32_t output_prod_lock, int32_t output_con_lock

    ){
        constexpr int BLOCK_ROWS = 32;
        constexpr int BLOCK_COLS = 64;
        constexpr int TILE_ROWS = 32; // should be factor of BLOCK_ROWS

        // NOTE: assume total_mat_row%BLOCK_ROWS == 0
        // also assume total_mat_col%BLOCK_COLS == 0
        
        bfloat16* cur_output_ptr;
        bfloat16* cur_mat_ptr;

        acquire_greater_equal(vec_in_con_lock, 1);

        for(int row_idx = 0; row_idx< total_mat_row; row_idx += BLOCK_ROWS){

            zero_vectorized_512<float, BLOCK_ROWS, 1>(result_acc_ptr);
            acquire_greater_equal(output_prod_lock, 1);

            if(*output_ping_pong_flag == 0 ){
                cur_output_ptr = output_ping;
                *output_ping_pong_flag = 1;
            }else{
                cur_output_ptr = output_pong;
                *output_ping_pong_flag = 0;
            }

            for(int col_idx = 0; col_idx < total_mat_col; col_idx += BLOCK_COLS){

                if(*input_ping_pong_flag == 0){
                    cur_mat_ptr  = mat_in_ping;
                    *input_ping_pong_flag = 1;
                }else{
                    cur_mat_ptr  = mat_in_pong;
                    *input_ping_pong_flag = 0;
                }                

                acquire_greater_equal(mat_in_con_lock, 1);

                matvec_vectorized_Bf16_col_major<BLOCK_ROWS, BLOCK_COLS, TILE_ROWS>(
                    cur_mat_ptr, 
                    vec_in+col_idx,
                    result_acc_ptr
                );
                release(mat_in_prod_lock, 1);                

            } // end of for col_idx

            copy_float_to_bf16<BLOCK_ROWS>(cur_output_ptr + row_idx, result_acc_ptr);
            release(output_con_lock, 1);

        }

        release(vec_in_prod_lock, 1);


    }

}


