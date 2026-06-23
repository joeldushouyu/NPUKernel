


#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include <aie_api/aie.hpp>
#include "../quantization/MXFP4.h"

//Note: similar to dequant_Q4NX_BLOCK_MXFP4
// the Matrix is in Q4NX format and in column major order with stride of Q4NX_COL_STRIDE
// Scalar is in column major, with stride of Q4NX_ROW

//Eachtime, we expect a vector of [q4nx_mat_col x 1] 
// Each time, we produce a [q4nx_mat_row x 1] vector as output

template<unsigned int Q4NX_ROW, unsigned int Q4NX_COL, unsigned int Q4NX_COL_STRIDE>
void mvm_MXFP4(uint8_t* scalar, uint8_t* data_block, bfloat16*vec_in,
    uint32_t q4nx_mat_row, uint32_t q4nx_mat_col,
    float* result_acc_ptr
) {
    //NOTE: for now. don't consider the bias yet


    //matrix is size of q4nx_mat_row x q4nx_mat_col
    // assume q4nx_mat_row% Q4NX_ROW == 0
    // and q4nx_mat_row% Q4NX_COL_STRIDE == 0
    // vec_in is size of q4nx_mat_colx1
    static_assert(Q4NX_ROW % Q4NX_COL_STRIDE == 0);
    static_assert(Q4NX_COL_STRIDE == 16);// the most effecitve and what we build on
    static_assert( (Q4NX_COL)%(2*32) == 0);



    uint8_t *cur_block_ptr = (uint8_t *)data_block; // each uint8 contains two 4bit data

    for(size_t row_idx= 0; row_idx<  q4nx_mat_row; row_idx += Q4NX_COL_STRIDE){

        bfloat16 *cur_vec_ptr = vec_in;



        aie::vector<float, Q4NX_COL_STRIDE> _res_vec= aie::load_v<Q4NX_COL_STRIDE>(result_acc_ptr);
        aie::accum<accfloat, Q4NX_COL_STRIDE> res_acc;
        res_acc.from_vector(_res_vec);

        for(size_t col_idx = 0; col_idx<q4nx_mat_col; col_idx += 32 ){


            aie::vector<bfloat16, 32> in_vec_scalar = aie::load_v<32>(cur_vec_ptr);
            cur_vec_ptr+=32;
            
            // 16 q4nx_value = 8byre, 
            uint8_t *cur_scalar_ptr = (uint8_t *)scalar + (col_idx/32) * Q4NX_ROW + row_idx ;
            aie::vector<uint8_t, Q4NX_COL_STRIDE> scalar_vec_in = aie::load_v<16>(cur_scalar_ptr);
            aie::vector<bfloat16, Q4NX_COL_STRIDE> scalar_dequant = mxfp4_scalar_to_bf16(scalar_vec_in); 

            // recall the MXFP4 data is arrange: one scalar<-> 32 data value

            for(int k = 0; k < 16; k++){   // repeat for 16 = (32/2) times, each times load 16 value = Q4NX_COL_STRIDEx2

                bfloat16 scalar_a = in_vec_scalar.get(k*2);
                bfloat16 scalar_b = in_vec_scalar.get(k*2+ 1);
              
                aie::vector<uint8_t, Q4NX_COL_STRIDE> block_vec_in_0 = aie::load_v<Q4NX_COL_STRIDE>(cur_block_ptr);
                cur_block_ptr+= Q4NX_COL_STRIDE;
                aie::vector<bfloat16, Q4NX_COL_STRIDE*2> data_dequant_0 = mxfp4_to_bf16(block_vec_in_0); // because 1 byte has 2 int4 data value



                aie::vector<bfloat16, Q4NX_COL_STRIDE> part1 = aie::filter_even(data_dequant_0);
                aie::vector<bfloat16, Q4NX_COL_STRIDE> part2 = aie::filter_odd(data_dequant_0);
                aie::accum<accfloat, Q4NX_COL_STRIDE> deq_res1 = aie::mul( scalar_dequant, part1 );
                aie::accum<accfloat, Q4NX_COL_STRIDE> deq_res2 = aie::mul( scalar_dequant, part2 );
            
                res_acc = aie::mac(res_acc,  deq_res1.template to_vector<bfloat16>(), scalar_a);
                res_acc = aie::mac(res_acc, deq_res2.template to_vector<bfloat16>(), scalar_b);
            }
        }
        aie::store_v(result_acc_ptr, res_acc.template to_vector<float>());
        result_acc_ptr+=16;        

    }



}


