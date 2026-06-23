#ifndef __MM_OPTIMIZE_COMMON_H__
#define __MM_OPTIMIZE_COMMON_H__
#define NOCPP
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <type_traits>
#include "../zero.h"
#include <aie_api/aie.hpp>
#include "../../../mlir-aie/aie_kernels/aie_kernel_utils.h" //TODO: a better method?

/* Blocked MatMul kernel (vectorized) utilizing the aie::mmul class.
 * The matrices are assumed to be pre-tiled with the following shapes
 * for the aie:mmul class: A => rxs, B => sxt, C => rxt.
 *
 * The matrix dimensions of the kernel are defined by rowA, colA and colB.
 * In this particular kernel we expand the aie::mmul two times in each
 * input matrices A (in 'm' dimension, or rowA) and B (in 'n' dimension, or
 * ColB), leading to a 2x2 expansion in output matrix C (see C00, C01, C10, C11
 * below). This expansion helps with accumulator registers usage, which leads in
 * attaining high kernel efficiency (SIMD utilization).
 *
 * Data within each tile (rxs, sxt and rxt) are assumed to be in row-major
 * order. Also, the entire tiles themselves are stored in row-major order, as
 * shown in the example below for matrix A:
 *
 *      <-s->
 *    _  ________________________
 * 	  r |  1 |  2 |  3 | ...
 * 	  _ |____|____|____|
 * 	    |  x | x+1| x+2| ...
 * 	    |____|____|____|
 * 	    |.
 * 	    |.
 * 	    |.
 *
 * A simplified example of this kernel can be found in the AIE-API
 * documentation: https://xilinx.github.io/aie_api/group__group__mmul.html
 */
// template <typename T_in, typename T_out, unsigned rowA, unsigned colA,
//           unsigned colB, unsigned r, unsigned s, unsigned t,
//           bool b_row_maj = true, bool c_row_maj = true>
// static inline void matmul_vectorized_2x2_mmul(const T_in *__restrict pA,
//                                               const T_in *__restrict pB,
//                                               T_out *__restrict pC) {

//   using MMUL = aie::mmul<r, s, t, T_in, T_in, accauto>;

//   event0();

//   for (unsigned z = 0; z < rowA; z += 2)
//     chess_prepare_for_pipelining chess_loop_range(4, ) {

//       T_out *__restrict pC1;
//       T_out *__restrict pC2;
//       if constexpr (c_row_maj) {
//         pC1 = pC + (z * colB) * MMUL::size_C;
//         pC2 = pC + ((z + 1) * colB) * MMUL::size_C;
//       }

//       for (unsigned j = 0; j < colB; j += 2)
//         chess_flatten_loop
//         {

//           if constexpr (!c_row_maj) {
//             pC1 = pC + j * rowA * MMUL::size_C + z * MMUL::size_C;
//             pC2 = pC + (j + 1) * rowA * MMUL::size_C + z * MMUL::size_C;
//           }
//           const T_in *__restrict pA1 = pA + (z * colA) * MMUL::size_A;
//           const T_in *__restrict pA2 = pA + ((z + 1) * colA) * MMUL::size_A;
//           const T_in *__restrict pB1;
//           const T_in *__restrict pB2;
//           if constexpr (b_row_maj) {
//             pB1 = pB + (j)*MMUL::size_B;
//             pB2 = pB + (j + 1) * MMUL::size_B;
//           } else {
//             pB1 = pB + (j * colA) * MMUL::size_B;
//             pB2 = pB + ((j + 1) * colA) * MMUL::size_B;
//           }

//           aie::vector<T_in, MMUL::size_A> A0;
//           aie::vector<T_in, MMUL::size_A> A1;
//           aie::vector<T_in, MMUL::size_B> B0;
//           aie::vector<T_in, MMUL::size_B> B1;

//           // Load partial results from C buffer for accumulation in-place. The
//           // zero.cc function handles the zeroing of data when a new
//           // accumulation is needed (after the 'K' reduction dimension)
//           aie::vector<T_out, MMUL::size_C> acc_C00;
//           aie::vector<T_out, MMUL::size_C> acc_C01;
//           aie::vector<T_out, MMUL::size_C> acc_C10;
//           aie::vector<T_out, MMUL::size_C> acc_C11;
//           if constexpr (c_row_maj) {
//             acc_C00 = aie::load_v<MMUL::size_C>(pC1);
//             acc_C01 = aie::load_v<MMUL::size_C>(pC1 + MMUL::size_C);
//             acc_C10 = aie::load_v<MMUL::size_C>(pC2);
//             acc_C11 = aie::load_v<MMUL::size_C>(pC2 + MMUL::size_C);
//           } else {
//             acc_C00 = aie::transpose(aie::load_v<MMUL::size_C>(pC1), t, r);
//             acc_C01 = aie::transpose(aie::load_v<MMUL::size_C>(pC2), t, r);
//             acc_C10 = aie::transpose(
//                 aie::load_v<MMUL::size_C>(pC1 + MMUL::size_C), t, r);
//             acc_C11 = aie::transpose(
//                 aie::load_v<MMUL::size_C>(pC2 + MMUL::size_C), t, r);
//           }

//           MMUL C00(acc_C00);
//           MMUL C01(acc_C01);
//           MMUL C10(acc_C10);
//           MMUL C11(acc_C11);

//           for (unsigned i = 0; i < colA; ++i)
//             chess_flatten_loop
//             {
//               A0 = aie::load_v<MMUL::size_A>(pA1);
//               pA1 += MMUL::size_A;
//               A1 = aie::load_v<MMUL::size_A>(pA2);
//               pA2 += MMUL::size_A;
//               if constexpr (b_row_maj) {
//                 B0 = aie::load_v<MMUL::size_B>(pB1);
//                 pB1 += MMUL::size_B * colB;
//                 B1 = aie::load_v<MMUL::size_B>(pB2);
//                 pB2 += MMUL::size_B * colB;
//               } else {
//                 B0 = aie::transpose(aie::load_v<MMUL::size_B>(pB1), t, s);
//                 pB1 += MMUL::size_B;
//                 B1 = aie::transpose(aie::load_v<MMUL::size_B>(pB2), t, s);
//                 pB2 += MMUL::size_B;
//               }

//               C00.mac(A0, B0);
//               C01.mac(A0, B1);
//               C10.mac(A1, B0);
//               C11.mac(A1, B1);
//             }

//           // TODO make shift right here to keep most significat bits
//           // when lowering the output
//           // example below shows how to shift right 10 bits
//           // #define SHIFT 10
//           // aie::store_v(pC1, C00.template to_vector<T_out>(SHIFT));

//           if constexpr (c_row_maj) {
//             aie::store_v(pC1, C00.template to_vector<T_out>());
//             pC1 += MMUL::size_C;
//             aie::store_v(pC1, C01.template to_vector<T_out>());
//             pC1 += MMUL::size_C;
//             aie::store_v(pC2, C10.template to_vector<T_out>());
//             pC2 += MMUL::size_C;
//             aie::store_v(pC2, C11.template to_vector<T_out>());
//             pC2 += MMUL::size_C;
//           } else {
//             aie::store_v(pC1,
//                          aie::transpose(C00.template to_vector<T_out>(), r, t));
//             pC1 += MMUL::size_C;
//             aie::store_v(pC2,
//                          aie::transpose(C01.template to_vector<T_out>(), r, t));
//             pC2 += MMUL::size_C;
//             aie::store_v(pC1,
//                          aie::transpose(C10.template to_vector<T_out>(), r, t));
//             pC1 += MMUL::size_C;
//             aie::store_v(pC2,
//                          aie::transpose(C11.template to_vector<T_out>(), r, t));
//             pC2 += MMUL::size_C;
//           }
//         }
//     }

//   event1();
// }








template <typename T_in, typename T_out, unsigned rowA, unsigned colA,
          unsigned colB, unsigned r, unsigned s, unsigned t,
          bool b_row_maj = true, bool c_row_maj = true>
static inline void matmul_vectorized_2x2_mmul_short_a_b_buffer(const T_in *__restrict pA,
                                              const T_in *__restrict pB,
                                              T_out *__restrict pC) {

  using MMUL = aie::mmul<r, s, t, T_in, T_in, accauto>;

  event0();

  for (unsigned z = 0; z < rowA; z += 2)
    chess_prepare_for_pipelining chess_loop_range(4, ) {

      T_out *__restrict pC1;
      T_out *__restrict pC2;
      if constexpr (c_row_maj) {
        pC1 = pC + (z * colB) * MMUL::size_C;
        pC2 = pC + ((z + 1) * colB) * MMUL::size_C;
      }

      for (unsigned j = 0; j < colB; j += 2)
        chess_flatten_loop
        {

          if constexpr (!c_row_maj) {
            pC1 = pC + j * rowA * MMUL::size_C + z * MMUL::size_C;
            pC2 = pC + (j + 1) * rowA * MMUL::size_C + z * MMUL::size_C;
          }
          const T_in *__restrict pA1 = pA + (z * colA) * MMUL::size_A;
          const T_in *__restrict pA2 = pA + ((z + 1) * colA) * MMUL::size_A;
          const T_in *__restrict pB1;
          const T_in *__restrict pB2;
          //if constexpr (b_row_maj) {
          //  pB1 = pB + (j)*MMUL::size_B;
          //  pB2 = pB + (j + 1) * MMUL::size_B;
          //} else {
            pB1 = pB + (j * colA) * MMUL::size_B;
            pB2 = pB + ((j + 1) * colA) * MMUL::size_B;
          //

          aie::vector<T_in, MMUL::size_A> A0;
          aie::vector<T_in, MMUL::size_A> A1;
          aie::vector<T_in, MMUL::size_B> B0;
          aie::vector<T_in, MMUL::size_B> B1;

          // Load partial results from C buffer for accumulation in-place. The
          // zero.cc function handles the zeroing of data when a new
          // accumulation is needed (after the 'K' reduction dimension)
          aie::vector<T_out, MMUL::size_C> acc_C00;
          aie::vector<T_out, MMUL::size_C> acc_C01;
          aie::vector<T_out, MMUL::size_C> acc_C10;
          aie::vector<T_out, MMUL::size_C> acc_C11;
          if constexpr (c_row_maj) {
            acc_C00 = aie::load_v<MMUL::size_C>(pC1);
            acc_C01 = aie::load_v<MMUL::size_C>(pC1 + MMUL::size_C);
            acc_C10 = aie::load_v<MMUL::size_C>(pC2);
            acc_C11 = aie::load_v<MMUL::size_C>(pC2 + MMUL::size_C);
          } else {
            acc_C00 = aie::transpose(aie::load_v<MMUL::size_C>(pC1), t, r);
            acc_C01 = aie::transpose(aie::load_v<MMUL::size_C>(pC2), t, r);
            acc_C10 = aie::transpose(
                aie::load_v<MMUL::size_C>(pC1 + MMUL::size_C), t, r);
            acc_C11 = aie::transpose(
                aie::load_v<MMUL::size_C>(pC2 + MMUL::size_C), t, r);
          }

          MMUL C00(acc_C00);
          MMUL C01(acc_C01);
          MMUL C10(acc_C10);
          MMUL C11(acc_C11);

          for (unsigned i = 0; i < colA; ++i)
            chess_flatten_loop
            {
              A0 = aie::load_v<MMUL::size_A>(pA1);
              pA1 += MMUL::size_A;
              A1 = aie::load_v<MMUL::size_A>(pA2);
              pA2 += MMUL::size_A;
              if constexpr (b_row_maj) {
                B0 = aie::load_v<MMUL::size_B>(pB1);
                pB1 += MMUL::size_B;
                B1 = aie::load_v<MMUL::size_B>(pB2);
                pB2 += MMUL::size_B;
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

          if constexpr (c_row_maj) {
            aie::store_v(pC1, C00.template to_vector<T_out>());
            pC1 += MMUL::size_C;
            aie::store_v(pC1, C01.template to_vector<T_out>());
            pC1 += MMUL::size_C;
            aie::store_v(pC2, C10.template to_vector<T_out>());
            pC2 += MMUL::size_C;
            aie::store_v(pC2, C11.template to_vector<T_out>());
            pC2 += MMUL::size_C;
          } else {
            aie::store_v(pC1,
                         aie::transpose(C00.template to_vector<T_out>(), r, t));
            pC1 += MMUL::size_C;
            aie::store_v(pC2,
                         aie::transpose(C01.template to_vector<T_out>(), r, t));
            pC2 += MMUL::size_C;
            aie::store_v(pC1,
                         aie::transpose(C10.template to_vector<T_out>(), r, t));
            pC1 += MMUL::size_C;
            aie::store_v(pC2,
                         aie::transpose(C11.template to_vector<T_out>(), r, t));
            pC2 += MMUL::size_C;
          }
        }
    }

  event1();
}




#endif