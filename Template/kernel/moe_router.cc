
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>


#include <aie_api/aie.hpp>

#include "sort.hpp"
#include "mvm/mvm_bf16.hpp"
#include "common_external.hpp"

#include "NonLinear/lut_based_ops.h"

extern "C" {




    void select_top_k_with_index(
        bfloat16* top_k_data, //top_k_data buffer allocate multiple of 16(even if K_select< 16)
        
        bfloat16* vector_in,  //vector_in  allocate multliple of 16 (even if size <16)
        int32_t* index,   //Index buffer allocate multliple of 16 (even if K_select <16)
        int size, int K_select,
        
        int32_t vector_prod_lock, int32_t vector_con_lock,
        int32_t top_k_data_prod_lock, int32_t top_k_data_con_lock
    ) {
        acquire_greater_equal(vector_con_lock, 1);
        acquire_greater_equal(top_k_data_prod_lock, 1);

        // do not change data_ping_pong_flag value, only read
        bfloat16* cur_vector_ptr =vector_in;

        bubble_sort_largest_to_smallest_bf16_with_index(cur_vector_ptr, index, size);
        float exp_sum = 0.0;
        int k_select_ceil_16_multiple = (K_select + 16 -1)/16 *16;
        for(int i = 0; i <k_select_ceil_16_multiple; i+= 16 ){
            aie::vector<bfloat16, 16> top_16_vec = aie::load_v<16>(cur_vector_ptr+ i);

            aie::accum<accfloat, 16> exp_res_acc = getExpBf16(top_16_vec);
            aie::store_v((top_k_data + i), exp_res_acc.template to_vector<bfloat16>());

            for(int l = 0; l < 16 && (i + l) < K_select; l++){
                exp_sum += top_k_data[i + l];
            }

        }
        // normalize
        float inv_exp_sum = 1.0f/ exp_sum;
        
        for(int i = 0; i <K_select; i++ ){
            top_k_data[i]  = top_k_data[i] * inv_exp_sum;

        }

        // if(index[0] == 31){
        //     top_k_data[0 ] =31.0f;
        // }
        // if(index[1] == 21){
        //     top_k_data[1 ] =21.0f;
        // }
        // if(index[2] == 22){
        //     top_k_data[2 ] =22.0f;
        // }
        // if(index[3] == 6){
        //     top_k_data[3 ] =6.0f;
        // }
        release(top_k_data_con_lock, 1);
        release(vector_prod_lock, 1);


    }

    void MVM_bf16_block_32_64_16_with_bias_slave(
        bfloat16* mat_in_ping, bfloat16* mat_in_pong,  
        bfloat16* vec_in,  // assume each buffer is store as 1xtotal_mat_col size already

        float* result_acc_ptr, 
        int32_t *input_ping_pong_flag, // slave need to know which buffer of matrix_block to use
        
        int32_t total_mat_row, int32_t total_mat_col,
        
        int32_t master_produce_slave_consume_lock, int32_t master_consume_slave_produce_lock
    ){
        constexpr int BLOCK_ROWS = 32;
        constexpr int BLOCK_COLS = 64;
        constexpr int TILE_ROWS = 16; // should be factor of BLOCK_ROWS
        static_assert(BLOCK_ROWS%TILE_ROWS == 0);
        for(int row_idx = 0; row_idx< total_mat_row; row_idx += BLOCK_ROWS){

   
            for(int col_idx = 0; col_idx < total_mat_col; col_idx += BLOCK_COLS){
                bfloat16* cur_mat_ptr;
                
                acquire_greater_equal(master_produce_slave_consume_lock, 1);   
                volatile int32_t current_input_ping_pong = *input_ping_pong_flag;             
                if(current_input_ping_pong == 0){
                    cur_mat_ptr  = mat_in_ping;
                }else{
                    cur_mat_ptr  = mat_in_pong;
                }                

                // here, release a lock to slave to signal the slave can process
                matvec_vectorized_Bf16_col_major<BLOCK_ROWS/2, BLOCK_COLS, TILE_ROWS>(
                    cur_mat_ptr + (BLOCK_ROWS/2)*BLOCK_COLS, // different for slave
                    vec_in+col_idx,
                    result_acc_ptr +BLOCK_ROWS/2     // different for slave
                );
                // here wait for slave to finish
                release(master_consume_slave_produce_lock, 1);                

            } // end of for col_idx
        }
    }


    // This master version responsible for acquire data
    // This master version should process the first 16 value of 32 BLOCK_ROWS
    void MVM_bf16_block_32_64_16_with_bias_master(
        bfloat16* mat_in_ping, bfloat16* mat_in_pong, 
        bfloat16* vec_in,  // assume each buffer is store as 1xtotal_mat_col size already
        bfloat16* vector_out, // size of 1x BLOCK_ROWS
        float* result_acc_ptr, bfloat16* bias_ptr,

        int32_t total_mat_row, int32_t total_mat_col,
        int32_t num_MAT_in_blocks_for_bias, // how many MAT_IN_BLOCK_SIZE to load for bias, should be (total_mat_row + MAT_IN_BLOCK_SIZE-1) / (MAT_IN_BLOCK_SIZE)
        int32_t *input_ping_pong_flag, 

        int32_t mat_in_prod_lock, int32_t mat_in_con_lock,
        int32_t vec_in_prod_lock, int32_t vec_in_con_lock,
        int32_t output_prod_lock, int32_t output_con_lock,

        int32_t master_produce_slave_consume_lock, int32_t master_consume_slave_produce_lock
    ){
        constexpr int BLOCK_ROWS = 32;
        constexpr int BLOCK_COLS = 64;
        constexpr int TILE_ROWS = 16; // should be factor of BLOCK_ROWS
        
        constexpr int MAT_IN_BLOCK_SIZE = BLOCK_ROWS * BLOCK_COLS;
        //NOTE: each mat_in_ping/pong is size of BLOCK_ROWS X BLOCK_COLS



        // NOTE: assume total_mat_row%BLOCK_ROWS == 0
        // also assume total_mat_col%BLOCK_COLS == 0
        
        bfloat16* cur_output_ptr = vector_out;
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


            for(int col_idx = 0; col_idx < total_mat_col; col_idx += BLOCK_COLS){

                if(*input_ping_pong_flag == 0){
                    cur_mat_ptr  = mat_in_ping;
                }else{
                    cur_mat_ptr  = mat_in_pong;
                }                

                acquire_greater_equal(mat_in_con_lock, 1);
                // here, release a lock to slave to signal the slave can process
                release(master_produce_slave_consume_lock, 1);
                matvec_vectorized_Bf16_col_major<BLOCK_ROWS/2, BLOCK_COLS, TILE_ROWS>(
                    cur_mat_ptr, // different for slave
                    vec_in+col_idx,
                    result_acc_ptr      // different for slave
                );
                acquire_greater_equal(master_consume_slave_produce_lock, 1);
                // here wait for slave to finish
                release(mat_in_prod_lock, 1);  
                
                
                // Then, change the input_ping_pong flag here
                if(*input_ping_pong_flag == 0){
                    *input_ping_pong_flag = 1;
                }else{
                    *input_ping_pong_flag = 0;
                }     

            } // end of for col_idx

            copy_float_to_bf16<BLOCK_ROWS>(cur_output_ptr + row_idx, result_acc_ptr);
            release(output_con_lock, 1);

        }

        release(vec_in_prod_lock, 1);


    }




}