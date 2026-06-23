

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "../zero.h"
#include <aie_api/aie.hpp>
#include "../passThroughCommon.hpp"

#include "../common_external.hpp"
#include "mvm_q80.hpp"

#include "../lock_util.hpp"


//TODO: align with the python code definition of the lock


constexpr int scalar_data_prod_lock = 0;
constexpr int scalar_data_con_lock = 1;
constexpr int vec_in_prod_lock = 2;
constexpr int vec_in_con_lock = 3;
constexpr int output_prod_lock = 4;
constexpr int output_con_lock = 5;

extern "C" {



    void MVM_q80_block_32_128_16(

        int8_t * scalar_data_block_ping, int8_t*scalar_data_block_pong, // q80 block of Q4NX_ROWxQ4NX_COL 
        bfloat16* vec_in, // size of 1 x vec_in_size
        bfloat16* output_ping, bfloat16* output_pong, // size of Q4NX_ROWx1
        float* result_acc_ptr, // size of Q4NX_ROWx1 

        int32_t * rtp_ptr,

        int32_t *input_ping_pong_flag, int32_t *output_ping_pong_flag
    ){


        constexpr uint32_t  Q4NX_ROW = 32;
        constexpr uint32_t  Q4NX_COL =128;
        constexpr uint32_t  Q4NX_COL_STRIDE = 16;
        
        constexpr int  data_block_offset =   Q4NX_ROW * (Q4NX_COL/Q80_group_size) * sizeof(bfloat16);




        int32_t block_row_per_CT = *rtp_ptr; // multiple of Q4NX_ROW
        int32_t vec_in_size = *(rtp_ptr+1);


        int8_t* cur_scalar_ptr;
        int8_t* cur_data_block_ptr;
        bfloat16 * cur_output_ptr;

        _lock_acquire(vec_in_con_lock, 1);

        for(int row = 0; row <block_row_per_CT; row+= Q4NX_ROW ){
            zero_vectorized_512<float, Q4NX_ROW, 1>(result_acc_ptr);
            
            _lock_acquire(output_prod_lock, 1);

            if(*output_ping_pong_flag == 0 ){
                cur_output_ptr = output_ping;
                *output_ping_pong_flag = 1;
            }else{
                cur_output_ptr = output_pong;
                *output_ping_pong_flag = 0;
            }


            for(int col_idx = 0; col_idx < vec_in_size; col_idx +=Q4NX_COL ){

                if(*input_ping_pong_flag == 0){
                    cur_scalar_ptr = scalar_data_block_ping;
                    cur_data_block_ptr= cur_scalar_ptr + data_block_offset;
        
                    *input_ping_pong_flag = 1;
                }else{
                    cur_scalar_ptr = scalar_data_block_pong;
                    cur_data_block_ptr= cur_scalar_ptr + data_block_offset;
                    *input_ping_pong_flag=0;
                }                
                _lock_acquire(scalar_data_con_lock, 1);

                mvm_Q80<Q4NX_ROW, Q4NX_COL, Q4NX_COL_STRIDE>(
                    (bfloat16*)cur_scalar_ptr, cur_data_block_ptr,
                    vec_in + col_idx,
                    result_acc_ptr
                );

                _lock_release(scalar_data_prod_lock, 1);

            }
            // now, save to result
            copy_float_to_bf16<Q4NX_ROW>( cur_output_ptr, result_acc_ptr);
            _lock_release(output_con_lock, 1);

        }



        _lock_release(vec_in_prod_lock, 1);
    
    
    
    }








}