#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "zero.h"
#include <aie_api/aie.hpp>
#include "../../mlir-aie/aie_kernels/aie_kernel_utils.h" //TODO: a better method?



template<int m>
void copy_y(bfloat16 * y, const float * y_acc) {
    static_assert(m%16 == 0);
    AIE_PREPARE_FOR_PIPELINING
    AIE_LOOP_UNROLL_FULL
    for (int i = 0; i < m / 16; i++){
        aie::vector<float, 16> y_vec = aie::load_v<16>(y_acc + i * 16);
        aie::accum<accfloat, 16> acc;
        acc.from_vector(y_vec);
        aie::store_v(y + i * 16, acc.template to_vector<bfloat16>());
    }
}

// template<int m>
// void copy_y(bfloat16 * y, const float * y_acc) {
//     static_assert(m%32 == 0);
//     AIE_PREPARE_FOR_PIPELINING
//     AIE_LOOP_UNROLL_FULL
//     for (int i = 0; i < m / 32; i++){


//         aie::vector<float, 32> y_vec = aie::load_v<32>(y_acc + i * 32);
//         aie::accum<accfloat, 32> acc;
//         acc.from_vector(y_vec);
//         aie::vector<bfloat16,32> acc_b16 = to_v32bfloat16(acc);
//         aie::store_v(y + i * 32, acc_b16);
//     }
// }


template <typename T_in, typename T_out, unsigned rowA, unsigned colA,
          unsigned colB, unsigned r, unsigned s, unsigned t,
          bool b_row_maj = true>
static inline void matmul_vectorized_2x2_mmul(const T_in *__restrict pA,
                                              const T_in *__restrict pB,
                                              T_out *__restrict pC) {

  using MMUL = aie::mmul<r, s, t, T_in, T_in, accauto>;

  event0();
  AIE_PREPARE_FOR_PIPELINING
  AIE_LOOP_MAX_ITERATION_COUNT(rowA/2)
  for (unsigned z = 0; z < rowA; z += 2) {
      T_out *__restrict pC1 = pC + (z * colB) * MMUL::size_C;
      T_out *__restrict pC2 = pC + ((z + 1) * colB) * MMUL::size_C;

      AIE_PREPARE_FOR_PIPELINING
      AIE_LOOP_MAX_ITERATION_COUNT(colB/2)
      for (unsigned j = 0; j < colB; j += 2)
        AIE_LOOP_FLATTEN
        {
          const T_in *__restrict pA1 = pA + (z * colA) * MMUL::size_A;
          const T_in *__restrict pA2 = pA + ((z + 1) * colA) * MMUL::size_A;
          const T_in *__restrict pB1;
          const T_in *__restrict pB2;
          if constexpr (b_row_maj) {
            pB1 = pB + (j)*MMUL::size_B;
            pB2 = pB + (j + 1) * MMUL::size_B;
          } else {
            pB1 = pB + (j * colA) * MMUL::size_B;
            pB2 = pB + ((j + 1) * colA) * MMUL::size_B;
          }
          aie::vector<T_in, MMUL::size_A> A0 = aie::load_v<MMUL::size_A>(pA1);
          pA1 += MMUL::size_A;
          aie::vector<T_in, MMUL::size_A> A1 = aie::load_v<MMUL::size_A>(pA2);
          pA2 += MMUL::size_A;
          aie::vector<T_in, MMUL::size_B> B0;
          aie::vector<T_in, MMUL::size_B> B1;
          if constexpr (b_row_maj) {
            B0 = aie::load_v<MMUL::size_B>(pB1);
            pB1 += MMUL::size_B * colB;
            B1 = aie::load_v<MMUL::size_B>(pB2);
            pB2 += MMUL::size_B * colB;
          } else {
            B0 = aie::transpose(aie::load_v<MMUL::size_B>(pB1), t, s);
            pB1 += MMUL::size_B;
            B1 = aie::transpose(aie::load_v<MMUL::size_B>(pB2), t, s);
            pB2 += MMUL::size_B;
          }

          // Load partial results from C buffer for accumulation in-place. The
          // zero.cc function handles the zeroing of data when a new
          // accumulation is needed (after the 'K' reduction dimension)
          aie::vector<T_out, MMUL::size_C> acc_C00 =
              aie::load_v<MMUL::size_C>(pC1);
          aie::vector<T_out, MMUL::size_C> acc_C01 =
              aie::load_v<MMUL::size_C>(pC1 + MMUL::size_C);
          aie::vector<T_out, MMUL::size_C> acc_C10 =
              aie::load_v<MMUL::size_C>(pC2);
          aie::vector<T_out, MMUL::size_C> acc_C11 =
              aie::load_v<MMUL::size_C>(pC2 + MMUL::size_C);

          MMUL C00(acc_C00);
          MMUL C01(acc_C01);
          MMUL C10(acc_C10);
          MMUL C11(acc_C11);

          C00.mac(A0, B0);
          C01.mac(A0, B1);
          C10.mac(A1, B0);
          C11.mac(A1, B1);

          AIE_PREPARE_FOR_PIPELINING
          AIE_LOOP_MAX_ITERATION_COUNT(colA)
          for (unsigned i = 1; i < colA; ++i)
            AIE_LOOP_FLATTEN
            {
              A0 = aie::load_v<MMUL::size_A>(pA1);
              pA1 += MMUL::size_A;
              A1 = aie::load_v<MMUL::size_A>(pA2);
              pA2 += MMUL::size_A;
              if constexpr (b_row_maj) {
                B0 = aie::load_v<MMUL::size_B>(pB1);
                pB1 += MMUL::size_B * colB;
                B1 = aie::load_v<MMUL::size_B>(pB2);
                pB2 += MMUL::size_B * colB;
              } else {
                B0 = aie::transpose(aie::load_v<MMUL::size_B>(pB1), t, s);
                pB1 += MMUL::size_B;
                B1 = aie::transpose(aie::load_v<MMUL::size_B>(pB2), t, s);
                pB2 += MMUL::size_B;
              }

              C00.mac(A0, B0);
              C01.mac(A0, B1);
              C10.mac(A1, B0);
              C11.mac(A1, B1);
            }

          // TODO make shift right here to keep most significat bits
          // when lowering the output
          // example below shows how to shift right 10 bits
          // #define SHIFT 10
          // aie::store_v(pC1, C00.template to_vector<T_out>(SHIFT));
          aie::store_v(pC1, C00.template to_vector<T_out>());
          pC1 += MMUL::size_C;
          aie::store_v(pC1, C01.template to_vector<T_out>());
          pC1 += MMUL::size_C;
          aie::store_v(pC2, C10.template to_vector<T_out>());
          pC2 += MMUL::size_C;
          aie::store_v(pC2, C11.template to_vector<T_out>());
          pC2 += MMUL::size_C;
        }
    }

  event1();
}


// #ifdef B_COL_MAJ
// constexpr bool is_b_row_maj = false;
// #else
// constexpr bool is_b_row_maj = true;
// #endif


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

  return matmul_vectorized_2x2_mmul<bfloat16, float, (m / r), (k / s), (n / t),
                                    r, s, t, is_b_row_maj>(pA, pB, pC);
}


extern "C"{

// void matmul_64_64_64_8_8_8_ping_pong_float_acc(
//                 const bfloat16 *__restrict pA,
//                 const bfloat16 *__restrict pB,
//                 float *__restrict pC
//                                  ){


//   matmul_vectorized_8x8x8_bf16_f32<64, 64, 64>(pA, pB, pC);
// }

// void convert_64_64_float_to_bfloat16(const float *in, bfloat16*out){


//     // bfloat16 *y_o = reinterpret_cast<bfloat16 *>(y_out); //` not necessary?
//     copy_y<64*64>(out, in);
// }

// void zero_float_64_64(float *in){

//     zero_vectorized<float, 64*64>(in);
// }

// yacc, a, b, y all need be size of 64x64 elements
void zero_int32_1(int32 *pt){
  *pt = 0;
}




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