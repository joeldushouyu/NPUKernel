#ifndef COMMON_H
#define COMMON_H

#include <aie_api/aie.hpp>

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>


typedef bfloat16 bf16;





inline void _lock_acquire(int lock_id, int num_locks = 1){
    acquire_greater_equal(lock_id + 48, num_locks);
}

inline void _lock_release(int lock_id, int num_locks = 1){
    release(lock_id + 48, num_locks);
}

inline void _left_lock_acquire(int lock_id, int num_locks = 1){
    acquire_greater_equal(lock_id + 16, num_locks);
}

inline void _left_lock_release(int lock_id, int num_locks = 1){
    release(lock_id + 16, num_locks);
}

inline void _up_lock_acquire(int lock_id, int num_locks = 1){
    acquire_greater_equal(lock_id + 32, num_locks);
}

inline void _up_lock_release(int lock_id, int num_locks = 1){
    release(lock_id + 32, num_locks);
}

inline void _down_lock_acquire(int lock_id, int num_locks = 1){
    acquire_greater_equal(lock_id, num_locks);
}

inline void _down_lock_release(int lock_id, int num_locks = 1){
    release(lock_id, num_locks);
    
}



// Common to slave and master CT for router

constexpr uint32_t M_WEIGHT_PROD_LOCK = 2;
constexpr uint32_t M_WEIGHT_CON_LOCK = 3;
constexpr uint32_t M_D_PROD_LOCK = 0;
constexpr uint32_t M_D_CON_LOCK = 1;
constexpr uint32_t M_SCORE_PROD_LOCK = 4;
constexpr uint32_t M_SCORE_CON_LOCK = 5;
constexpr uint32_t M_Prod_S_Con_LOCK = 10;
constexpr uint32_t M_Con_S_Prod_LOCK = 11;

// template <typename T, int M>
// void zero_vectorized(T *__restrict c) {
//     constexpr int r = 256 / (sizeof(T) * 8); // one 256 bit store unit
//     static_assert((M) % r == 0);
//     const aie::vector<T, r> zeros = aie::zeros<T, r>();
//     const T *__restrict c_end = c + M;
//     for (; c < c_end; c += r) {
//         aie::store_v(c, zeros);
//     }
// }



// template <typename T_in, typename T_out, int N>
// void passThrough_aie(T_in *restrict in0, T_out *restrict out) {
//     event0();
//     const int vec_factor = 16;

//     aie::vector<T_out, vec_factor> Out;

//     const int F = N / vec_factor;
//     for (int i = 0; i < F; i++)
//     chess_flatten_loop{
//             aie::accum<accfloat, vec_factor> c_acc_in;
//             c_acc_in.from_vector(aie::load_v<vec_factor>(in0));
//             aie::store_v(out, c_acc_in.template to_vector<T_out>());
//             in0 += vec_factor;
//             out += vec_factor;
//         }
//     event1();
// }




// ///@brief  rms norm: y = nrom(x) * w;
// ///@brief                    x_buf = x
// ///@param y: output
// ///@param x_buf: copy of x
// ///@param x: input
// ///@param w: weight
// void rms_norm(
//     bf16 * y,
//      bf16 * x,
//      bf16 * w,
//      const float epsilon 
// ){
//     bf16 *it_y = (y);
//     bf16 *it_x =(x);
//     bf16 *it_w = (w);
    

//     constexpr uint32 vec_lane_size = 16;
//     constexpr float one_over_D = 1.0f / (float)D;

//     aie::accum<accfloat, vec_lane_size> sum_squares = aie::zeros<accfloat>();
//     aie::vector<float, vec_lane_size> mx_vec;

//     const int F = D / vec_lane_size;
//     for (int i = 0; i < F; i++){
//         auto x_vec = aie::load_v<vec_lane_size>(it_x);
//         sum_squares = aie::mac_square(sum_squares, x_vec);
//         it_x += vec_lane_size;
//     }

//     it_x = (x);

//     mx_vec = sum_squares.template to_vector<float>();
//     float sum = aie::reduce_add(mx_vec);
//     sum = sum * one_over_D;
//     // bf16 mean_square = aie::div(sum, bf16(D));
//     // bf16 rms = aie::sqrt(mean_square + epsilon);
//     // bf16 divrms = aie::div(1, (bf16)32);
//     // compute 1 / sqrt(sum + epsilon), use magic 
//     sum = sum + epsilon;
//     float x2, divrms;
// 	const float threehalfs = 1.5F;
//     uint32_t i_u32;

//     x2 = sum * 0.5F;
//     divrms  = sum;
//     i_u32  = * ( uint32_t * ) &divrms;                       // evil floating point bit level hacking
//     i_u32  = 0x5f3759df - ( i_u32 >> 1 );                    // what the fuck?
//     divrms  = * ( float * ) &i_u32;
// 	divrms  = divrms * ( threehalfs - ( x2 * divrms * divrms ) );   // 1st iteration
// 	divrms  = divrms * ( threehalfs - ( x2 * divrms * divrms ) );   // 2nd iteration, this can be removed
//     // bf16 divrms_bf16 = (bf16)divrms;

//     for (int i = 0; i < F; i++){
      
//         aie::vector<bf16, vec_lane_size> x_vec = aie::load_v<vec_lane_size>(it_x);
//         aie::vector<bf16, vec_lane_size> w_vec = aie::load_v<vec_lane_size>(it_w);
        
//         // aie::vector<float, 16> x_vec_float  = x_vec.template to_vector<float>();
//         // aie::vector<float, 16> w_vec_float = w_vec.template to_vector<float>();

//         aie::accum<accfloat, 16> wx_vec = aie::mul(x_vec, w_vec);

    
//         aie::vector<float, 16>  divrms_vector = aie::broadcast<float, 16>(divrms);
//         aie::accum<accfloat, 16> o_vec_acc =  mul_elem_16( wx_vec.template to_vector<float>(), divrms_vector);
        
        
        
//         // aie::accum<accfloat, vec_lane_size> o_vec_acc = aie::mul(wx_vec, divrms_vector);
//         // aie::vector<float, vec_lane_size> o_vec_float = o_vec_acc.template to_vector<float>();
  
//         aie::vector<bfloat16, 16> acc_b16 = to_v16bfloat16(o_vec_acc);
//         aie::store_v(it_y,acc_b16);
//         it_x += vec_lane_size;
//         it_y += vec_lane_size;
//         it_w += vec_lane_size;
//     }

// }

#endif