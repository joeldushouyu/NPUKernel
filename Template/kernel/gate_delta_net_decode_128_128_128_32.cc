#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <type_traits>

#include <aie_api/aie.hpp>

#include "common_external.hpp"
#include "lock_util.hpp"
#include "zero.h"
//TODO: align with python or pass in 
#include "../../mlir-aie/aie_kernels/aie_kernel_utils.h" //TODO: a better method?

constexpr int CT_S_IN_prod_lock = 0;
constexpr int CT_S_IN_con_lock = 1;

constexpr int CT_Q_prod_lock = 2;
constexpr int CT_Q_con_lock = 3;

constexpr int CT_K_prod_lock = 4;
constexpr int CT_K_con_lock = 5;

constexpr int CT_V_prod_lock = 6;
constexpr int CT_V_con_lock = 7;

constexpr int CT_S_O_out_prod_lock = 8;

constexpr int CT_S_O_out_con_lock = 11;




template<typename T>
T* determine_ping_pong_buffer(
    T* ping_buffer, T* pong_buffer,
    int* ping_pong_flag
){
    if(*ping_pong_flag == 0){
        *ping_pong_flag=1;
        return ping_buffer;
    }
    else{
        *ping_pong_flag=0;
        return pong_buffer;
    }

}






constexpr float csqrt(float x)
{
    float r = x;
    for (int i = 0; i < 10; ++i)
        r = 0.5f * (r + x / r);
    return r;
}



extern "C" {


    //TODO: for now
    constexpr int DK = 128;
    constexpr int DV = 128;
    constexpr int DQ = 128;
    constexpr int V_chunk = 32;

    static constexpr bfloat16 inv_sqrt_DH = 1.0f / csqrt(static_cast<float>(DQ));

    ///TODO: have the lock id sync with python version
    // dq, dk, dv, chunk_size
    void gate_delta_net_decode_128_128_128_32(
        float * S_in_chunk, float * S_out_chunk,// size of V_chunk x DK  in col-major
        bfloat16* Q_ping, bfloat16* Q_pong, // size of DQ + 2, 2 is padding in this case
        bfloat16* K_ping, bfloat16* K_pong, // size of DK +2, 2 for a scalar of float of alpha
        bfloat16* V_ping, bfloat16* V_pong, // size of DV +2, 2 for a scalar of float of beta
        bfloat16* out_vec, // size of V_chunk,

        int chunk_idx, // which chunk of V to process, assume chunk_idx <= DV/V_chunk
        int* ping_pong_flag// size of 16 ints, 0 for ping, 1 for pong
    ){



        _lock_acquire(CT_S_IN_con_lock, 1);
        _lock_acquire(CT_K_con_lock, 1);
        _lock_acquire(CT_V_con_lock, 1);





        
        _lock_acquire(CT_Q_con_lock, 1);
        _lock_acquire(CT_S_O_out_prod_lock,1);



        bfloat16* cur_Q_buffer = determine_ping_pong_buffer(Q_ping, Q_pong, &ping_pong_flag[1]);
        bfloat16* cur_K_buffer = determine_ping_pong_buffer(K_ping, K_pong, &ping_pong_flag[2]);
        bfloat16* cur_V_buffer = determine_ping_pong_buffer(V_ping, V_pong, &ping_pong_flag[3]);
        bfloat16* cur_out_buffer = out_vec;
        

        float* alpha_ptr = (float*)(cur_K_buffer + DK); // the last 2 bfloat16 is alpha
        float* beta_ptr = (float*)(cur_V_buffer + DV); // the last 2 bfloat16 is beta



        constexpr int vec_len = 32;
        aie::vector<float, vec_len> alpha_vec = aie::broadcast<float, vec_len>(*alpha_ptr);
        aie::vector<float, vec_len> beta_vec = aie::broadcast<float, vec_len>(*beta_ptr);



   
        static_assert(V_chunk%vec_len == 0, "V_chunk must be divisible by vec_len for this simple implementation");

        aie::accum<accfloat, vec_len> intermediate_acc[V_chunk/vec_len];
        aie::accum<accfloat, vec_len> o_acc[V_chunk/vec_len];
        AIE_PREPARE_FOR_PIPELINING
        AIE_LOOP_UNROLL_FULL
        for(int row_idx = 0; row_idx < V_chunk/vec_len; row_idx++)AIE_LOOP_FLATTEN{
            intermediate_acc[ row_idx] = aie::zeros<accfloat, vec_len>();
            o_acc[row_idx] = aie::zeros<accfloat, vec_len>();
        }

        event0();
        AIE_PREPARE_FOR_PIPELINING
        AIE_LOOP_RANGE(DK, DK) // although it's a loop, we only have
        for(int col = 0; col < DK; col++){
            float scalar = (float)cur_K_buffer[col];
            aie::vector<float, vec_len> scalar_vec = aie::broadcast<float, vec_len>(scalar);

            AIE_PREPARE_FOR_PIPELINING
            AIE_LOOP_UNROLL_FULL
            for(int row_idx = 0; row_idx < V_chunk/vec_len; row_idx++) AIE_LOOP_FLATTEN{
                aie::vector<float, vec_len> mat_vec = aie::load_v<vec_len>(S_in_chunk + col*V_chunk + row_idx*vec_len);

                intermediate_acc[row_idx] = aie::mac( intermediate_acc[row_idx], scalar_vec, mat_vec);  //mac_elem_16_accuracy_safe(scalar_vec,  mat_vec,  intermediate_acc[row/vec_len], 0, 0, 0);
            }

        }
        event1();

        // now, intermediate_acc has the value of S@K,
        event0();

        AIE_PREPARE_FOR_PIPELINING
        AIE_LOOP_UNROLL_FULL
        for(int row_idx = 0; row_idx < V_chunk/vec_len; row_idx++) AIE_LOOP_FLATTEN{

            aie::vector<bfloat16, vec_len> v_vec = aie::load_v<vec_len>(cur_V_buffer + chunk_idx * V_chunk + row_idx*vec_len);
            aie::accum<accfloat, vec_len> v_acc;
            v_acc.from_vector(v_vec);
            
            
            intermediate_acc[row_idx] = aie::msc(v_acc, intermediate_acc[row_idx].template to_vector<float>(), alpha_vec );//   msc_elem_16_accuracy_safe(intermediate_acc[row/vec_len].template to_vector<float>(), alpha_vec , v_acc, 0, 0, 0);
            // multiple beta
            intermediate_acc[row_idx] =aie::mul(beta_vec, intermediate_acc[row_idx].template to_vector<float>() );//  mul_elem_16_accuracy_safe(beta_vec, intermediate_acc[row/vec_len].template to_vector<float>());

        }  
        event1();         
        // now: intermediate_acc holds beta * (v - alpha* S@K) 

        
        event0();
        AIE_PREPARE_FOR_PIPELINING
        AIE_LOOP_RANGE(DK, DK) // although it's a loop, we only have 128 iteration with static bound, so it's basically unrolled
        for(int col = 0; col < DK; col++ ){
            bfloat16 q_scalar = cur_Q_buffer[col] * inv_sqrt_DH; // scale the q by 1/sqrt(DH
            float k_scalar = (float)cur_K_buffer[col];

            AIE_PREPARE_FOR_PIPELINING
            AIE_LOOP_UNROLL_FULL
            for(int row_idx = 0; row_idx < V_chunk/vec_len; row_idx++) AIE_LOOP_FLATTEN{
                int S_offset =  col*V_chunk + row_idx*vec_len;

                aie::vector<float, vec_len> S_vec = aie::load_v<vec_len>(S_in_chunk +S_offset);
                aie::vector<float, vec_len> k_vec = aie::broadcast<float, vec_len>(k_scalar);

                // aie::accum<accfloat, vec_len> new_S_acc = mac_elem_16_accuracy_safe(k_vec, intermediate_acc[row/vec_len].template to_vector<float>(), mul_elem_16_accuracy_safe(alpha_vec,S_vec ), 0, 0, 0);


                aie::accum<accfloat, vec_len> new_S_acc = aie::mac( aie::mul(alpha_vec,S_vec ),   k_vec, intermediate_acc[row_idx].template to_vector<float>() );


                // now vec_out has the update S value

                
                // store new S_value for next iteration
                aie::store_v( S_out_chunk + S_offset, new_S_acc.template to_vector<float>());

                // at the same time, also calculate the output for this chunk
                o_acc[row_idx] = aie::mac(o_acc[row_idx],   q_scalar,new_S_acc.template to_vector<bfloat16>());
            }
        }
        event1();           
        event0();
        // store o buffer
        //TODO: output =  S @ Q
        AIE_PREPARE_FOR_PIPELINING
        AIE_LOOP_UNROLL_FULL
        for(int row_idx = 0; row_idx < V_chunk/vec_len; row_idx ++) AIE_LOOP_FLATTEN{
            aie::store_v(cur_out_buffer + row_idx*vec_len, o_acc[row_idx].template to_vector<bfloat16>());
        }

        event1();

        _lock_release(CT_S_O_out_con_lock, 1);
        _lock_release(CT_Q_prod_lock, 1);
        _lock_release(CT_V_prod_lock, 1);
        _lock_release(CT_K_prod_lock, 1);
        _lock_release(CT_S_IN_prod_lock, 1);

    }
} // ex