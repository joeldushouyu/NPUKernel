#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <type_traits>

#include <aie_api/aie.hpp>
#include "MXFP4.h"





//Note: When data is store in Q4NX 
// Each Q4NX block isQ Q4NX_ROW x Q4NX_Column
// The data in Q4NX is in column_major order, with Q4NX_COL_STRIDE

//ALSO NOTEL the Q4NX is one-scalar share with 32 data blocks
//NOTE: but scalar is in column major order, with stride of Q4NX_ROW instead
template<unsigned int Q4NX_ROW, unsigned int Q4NX_COL, unsigned int Q4NX_COL_STRIDE>
void dequant_Q4NX_BLOCK_MXFP4_to_bfloat16(
     const uint8_t * data_block_ptr, const  uint8_t* scalar_ptr, bfloat16* output_ptr
){

    static_assert(Q4NX_ROW % Q4NX_COL_STRIDE == 0);
    static_assert(Q4NX_COL_STRIDE == 16);// the most effecitve and what we build on
    static_assert( (Q4NX_COL)%(2*32) == 0);
    // because each call mxfp4_to_bf16 process 16 uint8, aka 32 data blocks


    uint8_t *cur_block_ptr = (uint8_t *)data_block_ptr; // each uint8 contains two 4bit data


    for(size_t row_idx = 0; row_idx < Q4NX_ROW; row_idx += Q4NX_COL_STRIDE){
            bfloat16 *cur_output_ptr = output_ptr + row_idx;
        for(size_t col_idx = 0; col_idx < Q4NX_COL; col_idx += 32){


            // 16 q4nx_value = 8byte, thus we actually look at two column of Q4NX_COL_STRIDE(16) at a time
            
            uint8_t *cur_scalar_ptr = (uint8_t *)scalar_ptr + (col_idx/32) * Q4NX_ROW + row_idx ;
            aie::vector<uint8_t, 16> scalar_vec_in = aie::load_v<16>(cur_scalar_ptr);
            cur_scalar_ptr+=16;
            aie::vector<bfloat16, 16> scalar_dequant = mxfp4_scalar_to_bf16(scalar_vec_in);

            for(int k = 0; k < 16; k++){
                // repeat for 16 = (32/2) times, each times load 16 value = Q4NX_COL_STRIDEx2
                aie::vector<uint8_t, 16> block_vec_in_0 = aie::load_v<16>(cur_block_ptr);
                cur_block_ptr+= 16;
                aie::vector<bfloat16, 32> data_dequant_0 = mxfp4_to_bf16(block_vec_in_0);



                aie::vector<bfloat16, 16> part1 = aie::filter_even(data_dequant_0);
                aie::vector<bfloat16, 16> part2 = aie::filter_odd(data_dequant_0);
                
                
                aie::accum<accfloat, 16> res1 = aie::mul( scalar_dequant, part1 );
                aie::accum<accfloat, 16> res2 = aie::mul( scalar_dequant, part2 );

                aie::store_v(cur_output_ptr,res1.template to_vector<bfloat16>());
                cur_output_ptr+=Q4NX_ROW;
                aie::store_v(cur_output_ptr,res2.template to_vector<bfloat16>());
                cur_output_ptr+=Q4NX_ROW;
            }


        }   

    }





}



extern "C"{
  

    // // input 16 uint8, which represnt 32 values (4 bit per value in MXFP4)
    // // dequant and store 32 bfloat16 data 
    // void dequant_32_MXFP4_data_to_bfloat16(uint8_t *input, 
    //     bfloat16* output
    // ){  
    //     aie::vector<uint8_t, 16> vec_in = aie::load_v<16>(input);
    //     aie::vector<bfloat16, 32> res =  mxfp4_to_bf16(vec_in);

    //     aie::store_v(output,res );
  
    // }



    // input 16 uint8, which represnt 32 values (4 bit per value in MXFP4)
    // dequant and store 32 bfloat16 data 
    void dequant_32_MXFP4_data_to_bfloat16(uint8_t *input, 
        bfloat16* output
    ){  
        aie::vector<uint8_t, 16> vec_in = aie::load_v<16>(input);
        aie::vector<bfloat16, 16> res =  mxfp4_scalar_to_bf16(vec_in); // only store 16 of it

        aie::store_v(output,res );
  
    }




    void dequant_Q4NX_MXFP4_block_32_256_16(uint8_t* data_scalar_block, bfloat16* output){
        constexpr int Q4NX_ROW = 32;
        constexpr int Q4NX_COL = 256;
        constexpr int Q4NX_COL_STRIDE = 16;
        
        constexpr int  data_block_offset =   Q4NX_ROW * (Q4NX_COL/32) * 4;
        
        dequant_Q4NX_BLOCK_MXFP4_to_bfloat16<Q4NX_ROW, Q4NX_COL, Q4NX_COL_STRIDE>(
            data_scalar_block + data_block_offset, 
            data_scalar_block, output);
        // for(int i = 0; i < 32*256; i++){
        //     *(output + i) = 1.0; // for debugging
        // }
    
    }

    void dequant_Q4NX_MXFP4_block_32_128_16(uint8_t* data_scalar_block, bfloat16* output){
        constexpr int Q4NX_ROW = 32;
        constexpr int Q4NX_COL = 128;
        constexpr int Q4NX_COL_STRIDE = 16;
        
        constexpr int  data_block_offset =   Q4NX_ROW * (Q4NX_COL/32) * 4;
        
        dequant_Q4NX_BLOCK_MXFP4_to_bfloat16<Q4NX_ROW, Q4NX_COL, Q4NX_COL_STRIDE>(
            data_scalar_block + data_block_offset, 
            data_scalar_block, output);
        // for(int i = 0; i < 32*256; i++){
        //     *(output + i) = 1.0; // for debugging
        // }
    
    }

}





