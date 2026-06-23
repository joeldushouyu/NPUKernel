#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>


#include <aie_api/aie.hpp>

#include "../common_external.hpp"

#include "mm_optimize_common_2.h"

template<int m>
void copy_y(bfloat16 * y, const float * y_acc) {
    static_assert(m%32 == 0);
    AIE_PREPARE_FOR_PIPELINING
    AIE_LOOP_UNROLL_FULL
    for (int i = 0; i < m / 32; i++){
        aie::vector<float, 32> y_vec = aie::load_v<32>(y_acc + i * 32);
        aie::accum<accfloat, 32> acc;
        acc.from_vector(y_vec);
        aie::store_v(y + i * 32, acc.template to_vector<bfloat16>());
    }
}





template <unsigned m, unsigned k, unsigned n, bool is_b_row_maj>
static inline void
matmul_vectorized_8x8x8_bf16_f32(const bfloat16 *__restrict pA,
                                 const bfloat16 *__restrict pB,
                                 float *__restrict pC) {
  constexpr int r = 8;
  constexpr int s = 8;
  constexpr int t = 8;

  static_assert(m % (2 * r) == 0);
  static_assert(k % s == 0);
  static_assert(n % (2 * t) == 0);

  return matmul_vectorized_2x2_mmul_short_a_b_buffer<bfloat16, float, (m / r), (k / s), (n / t),
                                    r, s, t, is_b_row_maj, true>(pA, pB, pC);
}


extern "C"{




    void matmul_64_64_64_8_8_8_ping_pong_float_acc( 
        bfloat16*a_pin, bfloat16*a_pon, 
        bfloat16 *b_pin, bfloat16 *b_pon,
        float *y_acc,
        bfloat16 * y_out,
        int32_t* ping_pong_turn,
        int32_t K_div_k,
        int32_t a_prod_lock,
        int32_t a_con_lock,
        int32_t b_prod_lock,
        int32_t b_con_lock,
        int32_t y_prod_lock,
        int32_t y_con_lock
    ){
        //M,K,N is 64
        
        constexpr int M = 64;
        constexpr int K = 64;
        constexpr int N = 64;
        
        // first, zero out the y_acc value
        // becaused called for 8x8x8, so 
        zero_vectorized_512<float, M,N>(y_acc);
        // zero_vectorized<float, M*N>(y_acc);


        int k = 0;
        do{
            acquire_greater_equal(a_con_lock, 1);
            acquire_greater_equal(b_con_lock, 1);
            if((*ping_pong_turn) ==0){
                matmul_vectorized_8x8x8_bf16_f32<M, K, N, true>(a_pin, b_pin, y_acc);
                *ping_pong_turn = 1;
            }else{
                matmul_vectorized_8x8x8_bf16_f32<M, K, N, true>(a_pon, b_pon, y_acc);
                *ping_pong_turn = 0;
            }
            release(a_prod_lock, 1);
            release(b_prod_lock, 1);
            k++;

        }while(k < K_div_k);

        acquire_greater_equal(y_prod_lock, 1);
        // bfloat16 *y_o = reinterpret_cast<bfloat16 *>(y_out); //` not necessary?
        copy_y<M*N>(y_out, y_acc);
        release(y_con_lock, 1);

    }




    void matmul_64_64_64_8_8_8_ping_pong_float_acc_col_major( 
        bfloat16*a_pin, bfloat16*a_pon, 
        bfloat16 *b_pin, bfloat16 *b_pon,
        float *y_acc,
        bfloat16 * y_out,
        int32_t* ping_pong_turn,
        int32_t K_div_k,
        int32_t a_prod_lock,
        int32_t a_con_lock,
        int32_t b_prod_lock,
        int32_t b_con_lock,
        int32_t y_prod_lock,
        int32_t y_con_lock
    ){
        //M,K,N is 64
        
        constexpr int M = 64;
        constexpr int K = 64;
        constexpr int N = 64;
        
        // first, zero out the y_acc value
        // becaused called for 8x8x8, so 
        zero_vectorized_512<float, M,N>(y_acc);
        // zero_vectorized<float, M*N>(y_acc);


        int k = 0;
        do{
            acquire_greater_equal(a_con_lock, 1);
            acquire_greater_equal(b_con_lock, 1);
            if((*ping_pong_turn) ==0){
                matmul_vectorized_8x8x8_bf16_f32<M, K, N, false>(a_pin, b_pin, y_acc);
                *ping_pong_turn = 1;
            }else{
                matmul_vectorized_8x8x8_bf16_f32<M, K, N, false>(a_pon, b_pon, y_acc);
                *ping_pong_turn = 0;
            }
            release(a_prod_lock, 1);
            release(b_prod_lock, 1);
            k++;

        }while(k < K_div_k);

        acquire_greater_equal(y_prod_lock, 1);
        // bfloat16 *y_o = reinterpret_cast<bfloat16 *>(y_out); //` not necessary?
        copy_y<M*N>(y_out, y_acc);
        release(y_con_lock, 1);

    }






}