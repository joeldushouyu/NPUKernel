#include <bits/stdc++.h>
#include <boost/program_options.hpp>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>

#include <cassert>
#include <stdfloat>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <bit>
#include <cstdint>
#include <vector>
#include <thread>
#include <cinttypes>

#include "debug_utils.hpp"

#include "typedef.hpp"
#include "npu_utils.hpp"
#include "vm_args.hpp"
#include "utils.hpp"

#include "experimental/xrt_kernel.h"
#include "experimental/xrt_queue.h"

namespace po = boost::program_options;
#include "error_measure.hpp"
#include <immintrin.h>
#include <algorithm>

// Helper function to compute ceiling division
int ceil_div(int a, int b) {
    return (a + b - 1) / b;
}


void flash_attention(
    std::bfloat16_t* q_buffer,
    std::bfloat16_t* k_buffer,
    std::bfloat16_t* v_buffer,
    std::bfloat16_t* output_buffer,
    int L_SEQ,
    int S_SEQ,
    int D_H,
    const int BLOCK_L_Q,
    const int BLOCK_L_V

){

    
    float scale = 1.0f / std::sqrt((float)D_H);

    // Initialize Output Accumulator to 0
    std::vector<float> O_accum(L_SEQ * D_H, 0.0f);

    // m_i (running max) and l_i (running sum)
    std::vector<float> m_i(L_SEQ, -std::numeric_limits<float>::infinity());
    std::vector<float> l_i(L_SEQ, 0.0f);

    // Loop over Q blocks
    for (int i_start = 0; i_start < L_SEQ; i_start += BLOCK_L_Q) {
        int i_end = std::min(i_start + BLOCK_L_Q, L_SEQ);
        int current_block_q_len = i_end - i_start;

        // Loop over K/V blocks
        for (int j_start = 0; j_start < S_SEQ; j_start += BLOCK_L_V) {
            int j_end = std::min(j_start + BLOCK_L_V, S_SEQ);
            int current_block_v_len = j_end - j_start;

            // Process each row in the current Q block
            for (int i = 0; i < current_block_q_len; ++i) {
                int global_i = i_start + i;
                
                // 1. Compute Attention Score Block (S_ij) for this row
                std::vector<float> S_ij_row(current_block_v_len);
                for (int j = 0; j < current_block_v_len; ++j) {
                    int global_j = j_start + j;
                    float dot = 0.0f;
                    for (int d = 0; d < D_H; ++d) {
                        dot += (float)q_buffer[global_i * D_H + d] * (float)k_buffer[global_j * D_H + d];
                    }
                    S_ij_row[j] = dot * scale;
                }

                // 2. Apply FlashAttention Tiling Trick
                // Find max of this row segment (m_ij_block)
                float m_ij_block = -std::numeric_limits<float>::infinity();
                for (int j = 0; j < current_block_v_len; ++j) {
                    if (S_ij_row[j] > m_ij_block) m_ij_block = S_ij_row[j];
                }

                // Update running statistics
                float m_i_old = m_i[global_i];
                float m_new = std::max(m_i_old, m_ij_block);
                
                float exp_old = std::exp(m_i_old - m_new);
                
                // Calculate P_ij_unnormalized
                std::vector<float> P_ij_unnorm(current_block_v_len);
                for(int j=0; j<current_block_v_len; ++j) {
                    P_ij_unnorm[j] = std::exp(S_ij_row[j] - m_new);
                }

                // Update L_i
                float row_sum_P = 0.0f;
                for(int j=0; j<current_block_v_len; ++j) {
                    row_sum_P += P_ij_unnorm[j];
                }
                float l_new = exp_old * l_i[global_i] + row_sum_P;

                // 3. Update Output Block (O_i)
                // First compute P_ij * V_j (this is the new contribution)
                std::vector<float> PV_contribution(D_H, 0.0f);
                for (int d = 0; d < D_H; ++d) {
                    for (int j = 0; j < current_block_v_len; ++j) {
                        int global_j = j_start + j;
                        PV_contribution[d] += P_ij_unnorm[j] * (float)v_buffer[global_j * D_H + d];
                    }
                }

                // Then update O_accum
                for (int d = 0; d < D_H; ++d) {
                    O_accum[global_i * D_H + d] = exp_old * O_accum[global_i * D_H + d] + PV_contribution[d];
                }

                // Save state
                m_i[global_i] = m_new;
                l_i[global_i] = l_new;
            }
        }
    }

    // 4. Final normalization
    for (int i = 0; i < L_SEQ; ++i) {
        for (int d = 0; d < D_H; ++d) {
            output_buffer[i * D_H + d] = (std::bfloat16_t)(O_accum[i * D_H + d] / l_i[i]);
        }
    }
}
void attention_reference(
    std::bfloat16_t* q_buffer,
    std::bfloat16_t* k_buffer,
    std::bfloat16_t* v_buffer,
    std::bfloat16_t* output_buffer,
    int L_SEQ,
    int S_SEQ,
    int D_H

){
    // 1. Compute Scores S = Q * K^T / sqrt(D_H)
    std::vector<float> S(L_SEQ * S_SEQ);
    float scale = 1.0f / std::sqrt((float)D_H);

    for (int i = 0; i < L_SEQ; ++i) {
        for (int j = 0; j < S_SEQ; ++j) {
            float dot = 0.0f;
            for (int d = 0; d < D_H; ++d) {
                dot += (float)q_buffer[i * D_H + d] * (float)k_buffer[j * D_H + d];
            }
            S[i * S_SEQ + j] = dot * scale;
        }
    }

    // 2. Softmax row-wise
    std::vector<float> P(L_SEQ * S_SEQ);
    for (int i = 0; i < L_SEQ; ++i) {
        float max_val = -std::numeric_limits<float>::infinity();
        for (int j = 0; j < S_SEQ; ++j) {
            if (S[i * S_SEQ + j] > max_val) max_val = S[i * S_SEQ + j];
        }

        float sum_exp = 0.0f;
        for (int j = 0; j < S_SEQ; ++j) {
            float val = std::exp(S[i * S_SEQ + j] - max_val);
            P[i * S_SEQ + j] = val;
            sum_exp += val;
        }

        for (int j = 0; j < S_SEQ; ++j) {
            P[i * S_SEQ + j] /= sum_exp;
        }
    }

    // 3. Output O = P * V
    for (int i = 0; i < L_SEQ; ++i) {
        for (int d = 0; d < D_H; ++d) {
            float val = 0.0f;
            for (int j = 0; j < S_SEQ; ++j) {
                val += P[i * S_SEQ + j] * (float)v_buffer[j * D_H + d];
            }
            output_buffer[i * D_H + d] = (std::bfloat16_t)val;
        }
    }
}









void flash_attention_progressive(
    std::bfloat16_t* q_buffer,
    std::bfloat16_t* k_buffer,
    std::bfloat16_t* v_buffer,
    std::bfloat16_t* output_buffer,
    int L_SEQ,
    int S_SEQ,
    int D_H,
    const int BLOCK_L_Q,
    const int BLOCK_L_V,

    // debug parameter: Now holds the full block (Q_len * V_len)
    std::vector<float> & S_ij_row,
    std::vector<float> & m_i,
    std::vector<float> & m_new_vec,
    std::vector<float> &exp_old_vec,
    std::vector<float> & l_i,
    std::vector<float> &P_ij_unnorm_flat,
    std::vector<float> &O_accum
){

    float scale = 1.0f / std::sqrt((float)D_H);
    //NOTE: for debug, set scale to 1
    //float scale = 1.0f;
    // Loop over Q blocks
    for (int i_start = 0; i_start < L_SEQ; i_start += BLOCK_L_Q) {
        int i_end = std::min(i_start + BLOCK_L_Q, L_SEQ);
        int current_block_q_len = i_end - i_start;

        // Initialize Output Accumulator to 0
        O_accum.resize(current_block_q_len * D_H);
        for(int i =0; i< current_block_q_len * D_H; ++i){
            O_accum[i] = 0.0f;
        }
        
        // m_i (running max) and l_i (running sum) for the current block
        m_i.resize(current_block_q_len);
        l_i.resize(current_block_q_len);        
        for(int i = 0; i<current_block_q_len; ++i){
            m_i[i] = -std::numeric_limits<float>::infinity();
            l_i[i] = 0.0f;
        }


        // //FIXME:
        // // TODO: note, debug p urpose, sync with hose
        // for(int i = 0; i < current_block_q_len * D_H; ++i){
        //    O_accum[i] =0.5f;
        // }
        // for(int i = 0; i < current_block_q_len; ++i){
        //     m_i[i]  =(i*3)%20;
        // }

        // Loop over K/V blocks
        for (int j_start = 0; j_start < S_SEQ; j_start += BLOCK_L_V) {
            int j_end = std::min(j_start + BLOCK_L_V, S_SEQ);
            int current_block_v_len = j_end - j_start;

            // ---------------------------------------------------------
            // STEP 1: Resize and Compute the FULL Block of Scores
            // ---------------------------------------------------------
            
            // Resize buffer to hold the Q_block * V_block matrix
            S_ij_row.resize(current_block_q_len * current_block_v_len);

            for (int i = 0; i < current_block_q_len; ++i) {
                int global_i = i_start + i;
                for (int j = 0; j < current_block_v_len; ++j) {
                    int global_j = j_start + j;
                    
                    float dot = 0.0f;
                    for (int d = 0; d < D_H; ++d) {
                        dot += (float)q_buffer[global_i * D_H + d] * (float)k_buffer[global_j * D_H + d];
                    }
                    
                    // Store in the flat vector (row-major: i * width + j)
                    S_ij_row[i * current_block_v_len + j] = dot * scale;
                }
            }

            // ---------------------------------------------------------
            // STEP 2: Apply FlashAttention Tiling Trick (Block-wise)
            // ---------------------------------------------------------
            
            // 2.1 Find max of S_ij for each row in the block
            std::vector<float> m_ij_block_vec(current_block_q_len);
            for (int i = 0; i < current_block_q_len; ++i) {
                float max_val = -std::numeric_limits<float>::infinity();
                for (int j = 0; j < current_block_v_len; ++j) {
                    float val = S_ij_row[i * current_block_v_len + j];
                    if (val > max_val) max_val = val;
                }
                m_ij_block_vec[i] = max_val;
            }

            // 2.2 Compute m_new and exp_old for each row
            m_new_vec.resize(current_block_q_len);
            exp_old_vec.resize(current_block_q_len);
            for (int i = 0; i < current_block_q_len; ++i) {
                // int global_i = i_start + i;
                float m_old = m_i[i];
                float m_new = std::max(m_old, m_ij_block_vec[i]);
                m_new_vec[i] = m_new;
                exp_old_vec[i] = std::exp(m_old - m_new);
            }

            // 2.3 Compute P_ij_unnormalized for the whole block
            P_ij_unnorm_flat.resize(current_block_q_len * current_block_v_len);
            for (int i = 0; i < current_block_q_len; ++i) {
                float m_new = m_new_vec[i];
                for (int j = 0; j < current_block_v_len; ++j) {
                    float s = S_ij_row[i * current_block_v_len + j];
                    P_ij_unnorm_flat[i * current_block_v_len + j] = std::exp(s - m_new);
                }
            }

            // 2.4 Update L_i for all rows
            for (int i = 0; i < current_block_q_len; ++i) {
                // int global_i = i_start + i;
                float row_sum = 0.0f;
                for (int j = 0; j < current_block_v_len; ++j) {
                    row_sum += P_ij_unnorm_flat[i * current_block_v_len + j];
                }
                l_i[i] = exp_old_vec[i] * l_i[i] + row_sum;
            }

            // 2.5 Update O_accum for all rows
            for (int i = 0; i < current_block_q_len; ++i) {
                int global_i = i_start + i;
                float exp_old = exp_old_vec[i];
                
                // Scale old O
                for (int d = 0; d < D_H; ++d) {
                    O_accum[i * D_H + d] *= exp_old;
                }
  
                // Add P * V contribution
                for (int d = 0; d < D_H; ++d) {
                    float pv_sum = 0.0f;
                    for (int j = 0; j < current_block_v_len; ++j) {
                        int global_j = j_start + j;
                        float p_val = P_ij_unnorm_flat[i * current_block_v_len + j];
                        float v_val = (float)v_buffer[global_j * D_H + d];
                        pv_sum += p_val * v_val;
                    }
                    O_accum[i * D_H + d] += pv_sum;
                }
            }

            // 2.6 Update m_i state
            for (int i = 0; i < current_block_q_len; ++i) {
                m_i[i] = m_new_vec[i];
            }
        }

        // 4. Final normalization for this block
        for (int i = 0; i < current_block_q_len; ++i) {
            int global_i = i_start + i;
            for (int d = 0; d < D_H; ++d) {
                output_buffer[global_i * D_H + d] = (std::bfloat16_t)(O_accum[i * D_H + d] / l_i[i]);
            }
        }
    }
}


int main(int argc, const char *argv[]) {
    // Fix the seed to ensure reproducibility in CI.
    srand(0);
    // // Program arguments parsing
    po::options_description desc("Allowed options");
    po::variables_map vm;
    arg_utils::add_default_options(desc);


    int TRACE_SIZE = 2048*1024; // in byte
    
    // Note: for now, do a single head attentiom implemetnation first
    //NOTE: sync with the python version 
    constexpr int D_H = 72;
    const int LQ = 32;
    const int LK = 512;

    constexpr int L_SEQ = LQ;
    constexpr int S_SEQ = LK*2;

    //NOTE: for now
    int L_SEQ_padded = ceil_div(L_SEQ, LQ)* LQ; // query length
    int S_SEQ_padded = ceil_div(S_SEQ, LK)* LK; // key/value length   
    
    assert(L_SEQ_padded % LQ ==0);
    assert(S_SEQ_padded % LK ==0);
    std::cout << "L_SEQ_padded is: " << L_SEQ_padded << std::endl;
    std::cout << "S_SEQ_padded is: " << S_SEQ_padded <<std::endl;






    constexpr int DEBUG_NPU_OUTPUT_OFFSEt = LQ*LK;
    // let us now allocate the buffer and randomly assign value to it
    std::bfloat16_t* q_buffer = (std::bfloat16_t*) malloc( L_SEQ_padded * D_H * sizeof(std::bfloat16_t));
    std::bfloat16_t* k_buffer = (std::bfloat16_t*) malloc( S_SEQ_padded * D_H * sizeof(std::bfloat16_t));
    std::bfloat16_t* v_buffer = (std::bfloat16_t*) malloc( S_SEQ_padded * D_H * sizeof(std::bfloat16_t));
    std::bfloat16_t* ref_attention_output_buffer = (std::bfloat16_t*) malloc( L_SEQ_padded * D_H * sizeof(std::bfloat16_t));
    std::bfloat16_t* ref_flash_attention_output_buffer = (std::bfloat16_t*) malloc( L_SEQ_padded * D_H * sizeof(std::bfloat16_t));


    {
        // assign random value  of -1 to 1
        float min_val = -5.0f;
        float max_val = 5.0f;
        for ( int i = 0; i < L_SEQ * D_H; i++ ) {
            float val = ((float) rand() / RAND_MAX) * (max_val - min_val) + min_val;
            q_buffer[i] = std::bfloat16_t(val);
        }
        for ( int i = 0; i < S_SEQ * D_H; i++ ) {
            float val = ((float) rand() / RAND_MAX) * (max_val - min_val) + min_val;
            k_buffer[i] = std::bfloat16_t(val);
        }
        for ( int i = 0; i < S_SEQ * D_H; i++ ) {
            float val = ((float) rand() / RAND_MAX) * (max_val - min_val) + min_val;
            v_buffer[i] = std::bfloat16_t(val);
        }
    }

    // now, let us call the both implementation 
    std::vector<float> S_ij_row;
    std::vector<float> m_i;
    std::vector<float> m_i_new;
    std::vector<float> exp_old_vec;
    std::vector<float> l_i;
    std::vector<float> P_ij_unnorm_flat; 
    std::vector<float> O_accum;
    flash_attention_progressive(
        q_buffer,
        k_buffer,
        v_buffer,
        ref_flash_attention_output_buffer,
        L_SEQ,
        S_SEQ,
        D_H,
        LQ,
        LK,
        S_ij_row,
        m_i,
        m_i_new,
        exp_old_vec,
        l_i,
        P_ij_unnorm_flat,
        O_accum
    );
    attention_reference(
        q_buffer,
        k_buffer,
        v_buffer,
        ref_attention_output_buffer,
        L_SEQ,
        S_SEQ,
        D_H
    );


    std::cout <<"S_ij_row size is: " << S_ij_row.size() << std::endl;
    //compare the error 
    print_error_metrics<std::bfloat16_t, std::bfloat16_t>(
        ref_flash_attention_output_buffer,
        ref_attention_output_buffer,
        1,
        L_SEQ,
        D_H,
        L_SEQ,
        D_H

    );

    std::cout << "************************"<< std::endl;

    //load the npu instance

// NPU instance
    npu_manager npu_instance(npu_device::device_npu2);
    if (VERBOSE >= 1){
        npu_instance.get_npu_power(true);
        npu_instance.print_npu_info();
    }

    std::string xclbin_name = "build/xclbins/attention_bf16.xclbin";
    npu_app_desc accel_desc_0, accel_desc_1;
    accel_desc_0.xclbin_name = xclbin_name;
    accel_desc_0.app_name = "attention_bf16";


    npu_app app_0 = npu_instance.create_app(accel_desc_0);

    app_0.instr_seq->from_file("build/insts/attention_bf16.txt");
    buffer<float> seq_0 = app_0.instr_seq->dump().cast_to<float>();



    buffer<std::bfloat16_t> q_buffer_npu = app_0.create_bo_buffer<std::bfloat16_t>(L_SEQ_padded * D_H, 3);
    buffer<std::bfloat16_t> k_v_buffer_npu = app_0.create_bo_buffer<std::bfloat16_t>(S_SEQ_padded * D_H * 2, 4);
    //buffer<std::bfloat16_t> output_buffer_npu = app_0.create_bo_buffer<std::bfloat16_t>(L_SEQ * D_H, 5);
    //large buffer for debug
    buffer<std::bfloat16_t> output_buffer_npu = app_0.create_bo_buffer<std::bfloat16_t>(L_SEQ_padded * D_H + DEBUG_NPU_OUTPUT_OFFSEt, 5);    
    
    buffer<char> trace_res = app_0.create_bo_buffer<char>(TRACE_SIZE, 6);
    {
        memcpy(q_buffer_npu.data(), q_buffer, L_SEQ_padded * D_H * sizeof(std::bfloat16_t));
        memcpy(k_v_buffer_npu.data(), k_buffer, S_SEQ_padded * D_H * sizeof(std::bfloat16_t));
        std::bfloat16_t* v_buffer_ptr = k_v_buffer_npu.data() + S_SEQ_padded * D_H;
        memcpy(v_buffer_ptr, v_buffer, S_SEQ_padded * D_H * sizeof(std::bfloat16_t));

    }
    if (TRACE_SIZE > 0){
        memset(trace_res.data(), 0, TRACE_SIZE);
        trace_res.sync_to_device();
    }

    q_buffer_npu.sync_to_device();
    k_v_buffer_npu.sync_to_device();
    trace_res.sync_to_device();
    header_print("info", "Running runtime test.");
    header_print("info", "Running kernel with bare call (direct based).");
    time_utils::time_with_unit npu_time = {0.0, "us"};
    time_utils::time_point start = time_utils::now();
    app_0(q_buffer_npu, k_v_buffer_npu, output_buffer_npu, trace_res);
    time_utils::time_point stop = time_utils::now();

    npu_time.first += time_utils::duration_us(start, stop).first;

    MSG_BONDLINE(60);
    MSG_BOX_LINE(60, "NPU time with bare call: " << npu_time.first << " us");
    MSG_BONDLINE(60);
    output_buffer_npu.sync_from_device();   


    if (TRACE_SIZE > 0){
        trace_res.sync_from_device();
        npu_instance.write_out_trace( (char*)trace_res.data(), TRACE_SIZE, "trace.txt");
    }


    // compare the error
    // print first 10 value of the two buffer

    // for ( int i = 0; i <S_ij_row.size(); i++ ) {
    //     std::cout << "NPU output[" << i << "] = " << (output_buffer_npu.data()[i]) << ", " << " Reference output[" << i << "] = " << static_cast<float>(S_ij_row.data()[i]) << "\n";
    // }
    
    // print_error_metrics<std::bfloat16_t,float>(
    //     output_buffer_npu.data(),
    //     S_ij_row.data(),
    //     1, 
    //     1, S_ij_row.size(),
    //     1, S_ij_row.size()
    // );

    
    // // //print m_i with the reference
    // // for(int i = 0; i < m_i_new.size(); i++){
    // //     std::cout << "NPU output[" << i << "] = " << (output_buffer_npu.data()[i]) << ", " << " Reference output[" << i << "] = " << static_cast<float>(m_i_new.data()[i]) << "\n";

    // // }
    // print_error_metrics<std::bfloat16_t, float>(
    //     output_buffer_npu.data(),
    //     m_i_new.data(),
    //     1,
    //     1,  m_i_new.size(),
    //     1, m_i_new.size()

    // );


    
      
    // //print m_i with the reference
    // for(int i = 0; i < exp_old_vec.size(); i++){
    //     std::cout << "NPU output[" << i << "] = " << (output_buffer_npu.data()[i]) << ", " << " Reference output[" << i << "] = " << static_cast<float>(exp_old_vec.data()[i]) << "\n";

    // }
    // print_error_metrics<std::bfloat16_t, float>(
    //     output_buffer_npu.data(),
    //     exp_old_vec.data(),
    //     1,
    //     1,          exp_old_vec.size(),
    //     1, exp_old_vec.size()

    // );    

    
    // print_error_metrics<std::bfloat16_t,float>(
    //     output_buffer_npu.data(),
    //     P_ij_unnorm_flat.data(),
    //     1, 
    //     1, P_ij_unnorm_flat.size(),
    //     1, P_ij_unnorm_flat.size()
    // );



    // print_error_metrics<std::bfloat16_t,float>(
    //     output_buffer_npu.data(),
    //     l_i.data(),
    //     1, 
    //     1, l_i.size(),
    //     1, l_i.size()
    // );



    // // print the first 10 value

    // for(int i = 0; i < 400; i++){
    //     std::cout << "NPU output[" << i << "] = " << (output_buffer_npu.data()[i]) << ", " << " Reference output[" << i << "] = " << static_cast<float>(O_accum.data()[i]) << "\n";

    // }
    // print_error_metrics<std::bfloat16_t,float>(
    //     output_buffer_npu.data(),
    //     O_accum.data(),
    //     1, 
    //     1, O_accum.size(),
    //     1, O_accum.size()
    // );




    // // print the first 10 value

    // for(int i = 0; i < 400; i++){
    //     std::cout << "NPU output[" << i << "] = " << (output_buffer_npu.data()[i]) << ", " << " Reference output[" << i << "] = " << static_cast<float>(ref_flash_attention_output_buffer[i]) << "\n";

    // }
    // print_error_metrics<std::bfloat16_t,std::bfloat16_t>(
    //     output_buffer_npu.data(),
    //     ref_flash_attention_output_buffer,
    //     1, 
    //     1, ref_flash_attention_output_buffer.size(),
    //     1, ref_flash_attention_output_buffer.size()
    // );



    // // print first 10 value of m_i
    // for(int i = 0; i < 10; i++){
    //     std::cout << "NPU output[" << i << "] = " << (output_buffer_npu.data()[i]) << ", " << " Reference output[" << i << "] = " << static_cast<float>(m_i[i]) << "\n";
    // }
    // print_error_metrics<std::bfloat16_t, float>(
    //     output_buffer_npu.data(),
    //     m_i.data(),
    //     1,
    //     1,  m_i.size(),
    //     1, m_i.size()

    // );



    std::bfloat16_t* npu_output_ptr = output_buffer_npu.data() + DEBUG_NPU_OUTPUT_OFFSEt;
    // print the first 10 value
    for(int i = 0; i < 10; i++){
        std::cout << "NPU output[" << i << "] = " << (npu_output_ptr[i]) << ", " << " Reference output[" << i << "] = " << static_cast<float>(ref_flash_attention_output_buffer[i]) << "\n";

    }
    print_error_metrics<std::bfloat16_t, std::bfloat16_t>(
        npu_output_ptr,
        ref_flash_attention_output_buffer,
        1,
        L_SEQ,
        D_H,
        L_SEQ,
        D_H

    );



    



    return 0;
}

