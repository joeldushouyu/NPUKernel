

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



template<int vector_size, int D>
void rms_norm(
    bfloat16 * y,
    const bfloat16 * x, 
    const bfloat16 * w,
    const float epsilon
){
    bfloat16 *it_y = const_cast<bfloat16*>(y);
    bfloat16 *it_x = const_cast<bfloat16*>(x);
    bfloat16 *it_w = const_cast<bfloat16*>(w);
    

    float one_over_D = 1.0f / (float)D;

    aie::accum<accfloat, vector_size> sum_squares = aie::zeros<accfloat>();
    aie::vector<float, vector_size> mx_vec;

    const int F = D / vector_size;
    AIE_PREPARE_FOR_PIPELINING
    AIE_LOOP_RANGE(F, F)
    for (int i = 0; i < F; i++){
        auto x_vec = aie::load_v<vector_size>(it_x);
        sum_squares = aie::mac_square(sum_squares, x_vec);
        it_x += vector_size;
    }

    it_x = const_cast<bfloat16*>(x);

    mx_vec = sum_squares.template to_vector<float>();
    float sum = aie::reduce_add(mx_vec);
    sum = sum * one_over_D;
    // bfloat16 mean_square = aie::div(sum, bfloat16(D));
    // bfloat16 rms = aie::sqrt(mean_square + epsilon);
    // bfloat16 divrms = aie::div(1, (bfloat16)32);
    // compute 1 / sqrt(sum + epsilon), use magic 
    sum = sum + epsilon;
    float x2, divrms;
	const float threehalfs = 1.5F;
    uint32_t i_u32;

    x2 = sum * 0.5F;
    divrms  = sum;
    i_u32  = * ( uint32_t * ) &divrms;                       // evil floating point bit level hacking
    i_u32  = 0x5f3759df - ( i_u32 >> 1 );                    // what the fuck?
    divrms  = * ( float * ) &i_u32;
	divrms  = divrms * ( threehalfs - ( x2 * divrms * divrms ) );   // 1st iteration
	divrms  = divrms * ( threehalfs - ( x2 * divrms * divrms ) );   // 2nd iteration, this can be removed
    // bfloat16 divrms_bfloat16 = (bfloat16)divrms;

    AIE_PREPARE_FOR_PIPELINING
    AIE_LOOP_RANGE(F, F)
    for (int i = 0; i < F; i++){
        aie::vector<bfloat16, vector_size> x_vec = aie::load_v<vector_size>(it_x);
        aie::vector<bfloat16, vector_size> w_vec = aie::load_v<vector_size>(it_w);
        aie::vector<float, vector_size> wx_vec = aie::mul(x_vec, w_vec);
        aie::vector<bfloat16, vector_size> o_vec = aie::mul(wx_vec, divrms);
        aie::store_v(it_y, o_vec);
        it_x += vector_size;
        it_y += vector_size;
        it_w += vector_size;
    }
  
}

extern "C" {



    void MVM_q80_4096_rmsnorm_block_32_256_16(

        int8_t * scalar_data_block_ping, int8_t*scalar_data_block_pong, // q80 block of Q4NX_ROWxQ4NX_COL 
        bfloat16* vec_in, // size of 2 x vec_in_size, first vec_in_size is vector, 2nd is weights for rms norm
        bfloat16* output_ping, bfloat16* output_pong, // size of Q4NX_ROWx1
        float* result_acc_ptr, // size of Q4NX_ROWx1 

        int32_t * rtp_ptr,

        int32_t *input_ping_pong_flag, int32_t *output_ping_pong_flag
    ){


        constexpr uint32_t  Q4NX_ROW = 32;
        constexpr uint32_t  Q4NX_COL =256;
        constexpr uint32_t  Q4NX_COL_STRIDE = 16;
        constexpr int D = 4096;

        static_assert(D %Q4NX_COL_STRIDE ==0);
        
        constexpr int  data_block_offset =   Q4NX_ROW * (Q4NX_COL/Q80_group_size) * sizeof(bfloat16);




        int32_t block_row_per_CT = *rtp_ptr; // multiple of Q4NX_ROW
        constexpr int32_t vec_in_size = D;


        int8_t* cur_scalar_ptr;
        int8_t* cur_data_block_ptr;
        bfloat16 * cur_output_ptr;


        _lock_acquire(vec_in_con_lock, 1);
        //NOTE: this assume the vec_in_size is divisible by Q4NX_COL_STRIDE
        rms_norm<Q4NX_COL_STRIDE, D>(
            vec_in, vec_in, vec_in+vec_in_size,  1e-6 
        );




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