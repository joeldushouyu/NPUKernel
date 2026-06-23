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

size_t get_file_size(const std::string& filename) {
    std::ifstream file(filename, std::ios::binary | std::ios::ate);
    if (!file.is_open()) {
        std::cerr << "Error: Cannot open file " << filename << std::endl;
        return 0;
    }
    return file.tellg();
}


// S is stored row-major as DK x DV (i.e. S^T in the equation, since eq uses S as DV x DK)
// u = S_{t-1} * k  =>  shape: DV  (MVM: DV x DK  *  DK)
// S_t = alpha*(S_{t-1} - beta * u * k^T) + beta * v * k^T
//      = alpha*S_{t-1} + beta*(v - alpha*u)*k^T   <-- your current form, correct

void gate_delta_net_ref(
    float alpha, float beta,
    const std::vector<std::bfloat16_t>& _q,   // Query:  size DK
    const std::vector<std::bfloat16_t>& k,   // Key:    size DK
    const std::vector<std::bfloat16_t>& v,   // Value:  size DV
    std::vector<std::bfloat16_t>& out,        // Output: size DV
    std::vector<float>& S,                    // State:  row-major DV x DK
    int DV, int DK
) {
    assert((int)S.size()   == DV * DK);
    assert((int)_q.size()   == DK);
    assert((int)k.size()   == DK);
    assert((int)v.size()   == DV);
    assert((int)out.size() == DV);


    std::vector<std::bfloat16_t> q_scaled(_q.size());
    // first, do the Q * 1/sqrt(DQ)
    for (int j = 0; j < DK; j++) {
      
        q_scaled[j] =  std::bfloat16_t(_q[j] * 1/std::sqrt(DK));
    }


    // Step 1: u = S_{t-1} * k,  shape: DV
    // Corresponds to S_{t-1} k_t in the equation
    std::vector<float> u(DV, 0.0f);
    for (int i = 0; i < DV; ++i) {
        float sum = 0.0f;
        for (int j = 0; j < DK; ++j) {
            sum += S[i * DK + j] * static_cast<float>(k[j]);
        }
        u[i] = sum;
    }

    // Step 2: S_t = alpha * S_{t-1} + beta * (v - alpha*u) * k^T
    // Directly from expanding: S_{t-1} * (alpha*(I - beta*k*k^T)) + beta*v*k^T
    for (int i = 0; i < DV; ++i) {
        // w_i = beta * (v_i - alpha * u_i)  -- scalar per row
        float w = beta * (static_cast<float>(v[i]) - alpha * u[i]);
        for (int j = 0; j < DK; ++j) {
            float kj = static_cast<float>(k[j]);
            // alpha decays old state, w*kj adds rank-1 update
            S[i * DK + j] = alpha * S[i * DK + j] + w * kj;
        }
    }

    // Step 3: out = S_t * q,  shape: DV
    for (int i = 0; i < DV; ++i) {
        float sum = 0.0f;
        for (int j = 0; j < DK; ++j) {
            sum += S[i * DK + j] * static_cast<float>(q_scaled[j]);
        }
        out[i] = static_cast<std::bfloat16_t>(sum);
    }
}











void initalize_alpha_beta_q_k_v_s(

    std::vector<float>& alpha_list,
    std::vector<float>& beta_list,
    std::vector<std::vector<std::bfloat16_t>>& q_list,
    std::vector<std::vector<std::bfloat16_t>>& k_list,
    std::vector<std::vector<std::bfloat16_t>>& v_list,
    std::vector<std::vector<float>>& S_after_update_list,
    std::vector<std::vector<float>>& S_before_update_list,

    int num_head, int DQ, int DK, int DV

){



    for(int i = 0; i < num_head; i++){

        float min_val = 0.1f;
        float max_val = 0.99f;        
        alpha_list[i] = ((float) rand() / RAND_MAX) * (max_val - min_val) + min_val;
        beta_list[i] = ((float) rand() / RAND_MAX) * (max_val - min_val) + min_val;
    }

    float min_val = -20.0f;
    float max_val = 20.0f;
    {
        // initalize q, k, v
        for(int i = 0; i < num_head; i++){
            for(int j = 0; j < DK; j++){
                float val_k =  ((float) rand() / RAND_MAX) * (max_val - min_val) + min_val;
                k_list[i][j] = std::bfloat16_t(val_k);
            }
            for(int j = 0; j < DV; j++){
                float val_v =  ((float) rand() / RAND_MAX) * (max_val - min_val) + min_val;
                v_list[i][j] = std::bfloat16_t(val_v);
            }
            for(int j = 0; j < DQ; j++){
                float val_q =  ((float) rand() / RAND_MAX) * (max_val - min_val) + min_val;
                q_list[i][j] = std::bfloat16_t(val_q);
            }
            // do a energy normalization for q to avoid overflow in exponential, this is a common practice in attention implementation, and also helps to create more stable S values for testing

            float q_energy = 0.0f;
            for (int j = 0; j < DK; j++) {
                float q = (float)q_list[i][j];
                q_energy += q * q;
            }
            float q_norm = std::sqrt(q_energy);
            for (int j = 0; j < DK; j++) {
                float q = (float)q_list[i][j];
                q_list[i][j] = std::bfloat16_t(q / q_norm);
            }


            // similary, do it on k norm
            float k_energy = 0.0f;
            for (int j = 0; j < DK; j++) {
                float k = (float)k_list[i][j];
                k_energy += k * k;
            }
            float k_norm = std::sqrt(k_energy);
            for (int j = 0; j < DK; j++) {
                float k = (float)k_list[i][j];
                k_list[i][j] = std::bfloat16_t(k / k_norm);
            }
        }
        // now random initalize S, note S and S_before_update_list will be used as reference
        for(int i = 0; i < num_head; i++){
            for(int j = 0; j < DV * DK; j++){
                float val_S =  ((float) rand() / RAND_MAX) * (max_val - min_val) + min_val;
                S_after_update_list[i][j] = val_S;
                S_before_update_list[i][j] = val_S;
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


    

    npu_manager npu_instance(npu_device::device_npu2);
    if (VERBOSE >= 1){
        npu_instance.get_npu_power(true);
        npu_instance.print_npu_info();
    }
    std::string xclbin_name = "build/xclbins/MVM_q80.xclbin";
    npu_app_desc accel_desc_0, accel_desc_1;
    accel_desc_0.xclbin_name = xclbin_name;
    accel_desc_0.app_name = "MVM_q80";


    npu_app app_0 = npu_instance.create_app(accel_desc_0);

    app_0.instr_seq->from_file("build/insts/MVM_q80.txt");
    buffer<float> seq_0 = app_0.instr_seq->dump().cast_to<float>();

    

    int num_head = 4;
    int DQ = 128;
    int DK = 128;
    int DV = 128;

    int TRACE_SIZE = 2048*1024; // in byte


    std::vector<float> alpha_list(num_head);
    std::vector<float> beta_list(num_head);


    std::vector<std::vector<float>> S_after_update_list(num_head, std::vector<float>(DV * DK));
    std::vector<std::vector<float>> S_before_update_list(num_head, std::vector<float>(DV * DK));


    std::vector<std::vector<std::bfloat16_t>> q_list(num_head, std::vector<std::bfloat16_t>(DK));
    std::vector<std::vector<std::bfloat16_t>> k_list(num_head, std::vector<std::bfloat16_t>(DK));
    std::vector<std::vector<std::bfloat16_t>> v_list(num_head, std::vector<std::bfloat16_t>(DV));
    std::vector<std::vector<std::bfloat16_t>> out_list(num_head, std::vector<std::bfloat16_t>(DV));



    initalize_alpha_beta_q_k_v_s(
        alpha_list, beta_list,
        q_list, k_list, v_list,
        S_after_update_list, S_before_update_list,
        num_head, DQ, DK, DV
    );
    for(int h = 0; h < num_head; h++){
        gate_delta_net_ref(
            alpha_list[h], beta_list[h],
            q_list[h], k_list[h], v_list[h],
            out_list[h],
            S_after_update_list[h],
            DV, DK
        );
    }

    // now, execute the functions

    buffer<float> S_buffer = app_0.create_bo_buffer<float>(
        num_head* DV* DK, 3
    );

    buffer<std::bfloat16_t> qkv_buffer = app_0.create_bo_buffer<std::bfloat16_t>(
        num_head* ( 3* (DQ+2)), 4 // plus 2 for scalar
    );
    buffer<std::bfloat16_t> out_buffer = app_0.create_bo_buffer<std::bfloat16_t>(
        num_head* DV, 5
    );
    buffer<char> trace_res = app_0.create_bo_buffer<char>(TRACE_SIZE, 6);
    // first, convert all the S_before_update_list from row major to column major
    std::vector<std::vector<float>> S_before_update_col_major_list(num_head, std::vector<float>(DV * DK));
    std::vector<std::vector<float>> S_after_update_col_major_list(num_head, std::vector<float>(DV *DK));
    for(int h = 0; h< num_head; h++){
        for(int i = 0; i < DV; i++){
            for(int j = 0; j < DK; j++){
                S_before_update_col_major_list[h][j * DV + i] = S_before_update_list[h][i * DK + j];
                S_after_update_col_major_list[h][j * DV + i] = S_after_update_list[h][i * DK + j];
            }
        }
    }

    {
        // now, copy the S_before_update_col_major_list to S_buffer
        for(int h = 0; h < num_head; h++){
            memcpy(S_buffer.data() + h * DV * DK, S_before_update_col_major_list[h].data(), DV * DK * sizeof(float));
        }
    }

    {
        // now, do the trick of copy q, k, v to buffer, the order is 
        // k(128), alpha, v(128), beta, q(128), padding for each head
        for(int h = 0; h < num_head; h++){
            uint32_t qkv_buffer_offset = h*  (3* (DQ+2)) ;

            memcpy( qkv_buffer.data() + qkv_buffer_offset, k_list[h].data(), DK * sizeof(std::bfloat16_t));
            qkv_buffer_offset += DK;

            // copy alpha 
            // note: although alpha is float, we treat it as 2 bfloat16 bits for explict copy without value conversion
            float* alpha_ptr = (float*)(alpha_list.data() + h);
            memcpy(qkv_buffer.data() + qkv_buffer_offset, alpha_ptr, sizeof(float));
            qkv_buffer_offset += 2; // move by 2 bfloat16


            memcpy(qkv_buffer.data() + qkv_buffer_offset, v_list[h].data(), DV * sizeof(std::bfloat16_t));
            qkv_buffer_offset += DV;
            // copy beta
            float * beta_ptr = (float*)(beta_list.data() + h);
            memcpy(qkv_buffer.data() + qkv_buffer_offset, beta_ptr, sizeof(float));
            qkv_buffer_offset += 2; // move by 2 bfloat16


            // now copy q
            memcpy(qkv_buffer.data() + qkv_buffer_offset, q_list[h].data(), DQ * sizeof(std::bfloat16_t));
            qkv_buffer_offset += DQ;
            qkv_buffer_offset += 2;// padding, nothing is needed
        }

    }


    

    if (TRACE_SIZE > 0){
        memset(trace_res.data(), 0, TRACE_SIZE);
        trace_res.sync_to_device();
    }

    // now, sync to npu 
    time_utils::time_with_unit npu_time = {0.0, "us"};
    time_utils::time_point start = time_utils::now();    
    S_buffer.sync_to_device();
    qkv_buffer.sync_to_device();
    trace_res.sync_to_device();    
    app_0(S_buffer, qkv_buffer, out_buffer, trace_res);
    out_buffer.sync_from_device();
    S_buffer.sync_from_device();
    time_utils::time_point stop = time_utils::now();
    npu_time.first += time_utils::duration_us(start, stop).first;
    // prin the time
    MSG_BONDLINE(60);
    MSG_BOX_LINE(60, "NPU time with bare call: " << npu_time.first << " us");
    MSG_BONDLINE(60);    



    if (TRACE_SIZE > 0){
        trace_res.sync_from_device();
        npu_instance.write_out_trace( (char*)trace_res.data(), TRACE_SIZE, "trace.txt");
    }


    std::cout << "Printing error metrics for each head...\n";

    for(int h = 0; h < num_head; h++){
        std::cout << "Head " << h << ":\n";
        // compare S
        print_error_metrics<float, float>(
            S_buffer.data() + h*DV*DK, S_after_update_col_major_list[h].data(),
            1,
            DV, DK,
            DV, DK
        );
    }

    // // print 2nd head output
    // for(int i = 0; i < DV; i++){
    //     std::cout << "Output[" << i << "] = " << (float)out_buffer.data()[DV + i] << " Reference " << out_list[1][i] <<  "\n";
    // }

    std::cout << "Printing output error metrics for each head...\n";
    for(int h = 0; h < num_head; h++){
        std::cout << "Head " << h << " output:\n";
        print_error_metrics<std::bfloat16_t, std::bfloat16_t>(
            out_buffer.data() + h*DV, out_list[h].data(),
            1,
            DV, 1,
            DV, 1
        );
    }


        // for(int i = 0; i < DV; i++){
    //     std::cout << "Output[" << i << "] = " << (float)out_buffer.data()[DV + i] << " Reference " << out_list[1][i] <<  "\n";
    // }
    // print first head V, and O
    // for(int i = 0; i < DV; i++){
    //     std::cout << "Head 0, V[" << i << "] = "  << "reference " << v_list[0][i] << "\n";
    // }



    // for(int i = 0; i < DV; i++){
    //     std::cout << "Output[" << i << "] = " << (float)out_buffer.data()[ i] << " Reference " << out_list[0][i] <<  "\n";
    // }


    return 0;
}

