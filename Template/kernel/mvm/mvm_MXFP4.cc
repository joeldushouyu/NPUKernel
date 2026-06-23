

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "../zero.h"
#include <aie_api/aie.hpp>


#include "mvm_MXFP4.hpp"
#include "../../../mlir-aie/aie_kernels/aie_kernel_utils.h" //TODO: a better method?
#include "../passThroughCommon.hpp"
#include "../common_external.hpp"



extern "C"{




    void MVM_Q4NX_MFP4_block_32_256_16(
        uint8_t * scalar_data_ping, uint8_t *scalar_data_pong,

        bfloat16* vec_in, // assume single buffer stores 1x q4nx_mat_col size already
        bfloat16* output_ping, bfloat16* output_pong,  // Each is size of 1xQ4NX_ROW
        
        float* result_acc_ptr,

        int32_t q4nx_mat_row, int32_t q4nx_mat_col,
        int32_t * input_ping_pong_flag, int32_t *output_ping_pong_flag,


        int32_t scalar_data_prod_lock, int32_t scalar_data_con_lock,
        int32_t vec_in_prod_lock, int32_t vec_in_con_lock,
        int32_t output_prod_lock, int32_t output_con_lock
    ){


        constexpr int Q4NX_ROW = 32;
        constexpr int Q4NX_COL = 256;
        constexpr int Q4NX_COL_STRIDE = 16;        
        constexpr int  data_block_offset =   Q4NX_ROW * (Q4NX_COL/32) * 4;
        
        uint8_t* cur_scalar_ptr;
        uint8_t* cur_data_block_ptr;
        bfloat16 * cur_output_ptr;

        acquire_greater_equal(vec_in_con_lock, 1);

        for(int row_idx = 0; row_idx <q4nx_mat_row; row_idx +=Q4NX_ROW  ){
            
            // zero pit the acc for new row
            zero_vectorized_512<float, Q4NX_ROW, 1>(result_acc_ptr);
            acquire_greater_equal(output_prod_lock, 1);            
            if(*output_ping_pong_flag == 0 ){
                cur_output_ptr = output_ping;
                *output_ping_pong_flag = 1;
            }else{
                cur_output_ptr = output_pong;
                *output_ping_pong_flag = 0;
            }


            for(int col_idx = 0; col_idx <q4nx_mat_col; col_idx += Q4NX_COL ){

                if(*input_ping_pong_flag == 0){
                    cur_scalar_ptr = scalar_data_ping;
                    cur_data_block_ptr= scalar_data_ping + data_block_offset;
        
                    *input_ping_pong_flag = 1;
                }else{
                    cur_scalar_ptr = scalar_data_pong;
                    cur_data_block_ptr= scalar_data_pong + data_block_offset;
                    *input_ping_pong_flag=0;
                }                

                acquire_greater_equal(scalar_data_con_lock, 1);

                mvm_MXFP4<Q4NX_ROW, Q4NX_COL, Q4NX_COL_STRIDE >(
                    cur_scalar_ptr,  cur_data_block_ptr,
                    vec_in+col_idx,
                    Q4NX_ROW, Q4NX_COL,
                    result_acc_ptr
                );

                release(scalar_data_prod_lock, 1);
            }
            
            // now, save to result
            copy_float_to_bf16<Q4NX_ROW>(cur_output_ptr, result_acc_ptr );
            release(output_con_lock, 1);
        }
        release(vec_in_prod_lock,1);


    }
}