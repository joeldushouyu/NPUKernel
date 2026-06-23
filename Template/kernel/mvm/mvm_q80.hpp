




#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include <aie_api/aie.hpp>



#ifndef __MVM_Q80__
#define __MVM_Q80__


constexpr size_t Q80_group_size = 32; //32 elements per group scales

// The scalar is size of Q4NX_ROW x (Q4NX_COL/Q80_group_size) in column major order of Q4NX_ROW stride
// The data is size of Q4NX_ROW x Q4NX_COL in column major oder of stride Q4NX_COL_STRIDE 
template <unsigned int Q4NX_ROW, unsigned int Q4NX_COL, unsigned int Q4NX_COL_STRIDE>
void mvm_Q80(
    bfloat16 * scalar, int8_t* data_block,     bfloat16 * vec_in,  
    float* result_acc_ptr

){




    static_assert(Q4NX_ROW % Q4NX_COL_STRIDE == 0);

    static_assert( (Q4NX_COL)%(Q80_group_size) == 0);


    float* c_ptr =result_acc_ptr;
    // int8_t *cur_data_block_ptr = (int8_t *)data_block; // Moved inside loop

    AIE_PREPARE_FOR_PIPELINING
    AIE_LOOP_RANGE(Q4NX_ROW/Q4NX_COL_STRIDE,   Q4NX_ROW/Q4NX_COL_STRIDE)
    for(int row = 0; row < Q4NX_ROW; row += Q4NX_COL_STRIDE){

        bfloat16 *cur_vec_ptr = vec_in;
        // int8_t *cur_data_block_ptr = (int8_t *)data_block + row;
        // New Data layout: row_div_r col_div_c (r_div_parallel c parallel)
        int8_t *cur_data_block_ptr = (int8_t *)data_block + row * Q4NX_COL;

        aie::accum<accfloat, Q4NX_COL_STRIDE> c_accum;
        c_accum.from_vector(aie::load_v<Q4NX_COL_STRIDE>(c_ptr));
        
        bfloat16* scales_ptr =scalar + row;




        AIE_PREPARE_FOR_PIPELINING
        AIE_LOOP_RANGE(Q4NX_COL / Q80_group_size, Q4NX_COL / Q80_group_size)
        for(int sub_chunk = 0; sub_chunk < Q4NX_COL / Q80_group_size; sub_chunk++){

            aie::vector<bfloat16, Q80_group_size> vec_col = aie::load_v<Q80_group_size>(cur_vec_ptr);
            cur_vec_ptr+= Q80_group_size;


            aie::vector<bfloat16, Q4NX_COL_STRIDE> a_scales = aie::load_v<Q4NX_COL_STRIDE>(scales_ptr);
            scales_ptr += Q4NX_ROW;

            aie::accum<accfloat, Q4NX_COL_STRIDE> c_local_accum;
            c_local_accum.from_vector(aie::zeros<float,Q4NX_COL_STRIDE>() );

            AIE_PREPARE_FOR_PIPELINING
            AIE_LOOP_UNROLL_FULL
            for(int t = 0; t <Q80_group_size; t++ ){
                aie::vector<int8, Q4NX_COL_STRIDE> a_cc_0 = aie::load_v<Q4NX_COL_STRIDE>(cur_data_block_ptr);
                // cur_data_block_ptr+= Q4NX_ROW;
                cur_data_block_ptr+= Q4NX_COL_STRIDE;


                aie::vector<float, Q4NX_COL_STRIDE> a_col_float = aie::to_float(a_cc_0, 0);
                // convert to bfloat16
                aie::accum<accfloat, Q4NX_COL_STRIDE> a_col_accum;
                a_col_accum.from_vector(a_col_float);

                aie::vector<bfloat16, Q4NX_COL_STRIDE> a_col_bf16 = a_col_accum.template to_vector<bfloat16>();


                c_local_accum = aie::mac(c_local_accum, a_col_bf16, vec_col.get(t));
            }
            c_accum = aie::mac(c_accum,c_local_accum.template to_vector<bfloat16>(),a_scales );

        }

        aie::vector<float, Q4NX_COL_STRIDE> c_accum_f32 = c_accum.template to_vector<float>();
        aie::store_v(c_ptr, c_accum_f32);
        c_ptr += Q4NX_COL_STRIDE;
    }







}



#endif