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

#include <immintrin.h>

void linear(buffer<dtype_out>& y, buffer<dtype_in>& x, buffer<dtype_in>& w, int M, int K, int N){
    assert((M * K) == x.size());
    assert((K * N) == w.size());
    assert((M * N) == y.size());
    for (int row = 0; row < M; row++){
        for (int col = 0; col < N; col++){
            float sum = 0;
            for (int k = 0; k < K; k++){
                sum = sum + (x[row * K + k] * w[k * N + col]);
            }
            y[row * N + col] = (dtype_out)sum;
        }
    }
}

void linear_with_bias(buffer<dtype_out>& y, buffer<dtype_in>& x, buffer<dtype_in>& w, int M, int K, int N){
    assert((M * K) == x.size());
    assert((K * N + N) == w.size());  // w contains bias (first N elements) + weights (K*N elements)
    assert((M * N) == y.size());
    
    const dtype_in* bias = &w[0];           // First N elements are bias
    const dtype_in* weights = &w[N];        // Remaining K*N elements are weights
    
    for (int row = 0; row < M; row++){
        for (int col = 0; col < N; col++){
            float sum = bias[col];  // Initialize with bias
            for (int k = 0; k < K; k++){
                sum = sum + (x[row * K + k] * weights[k * N + col]);
            }
            y[row * N + col] = (dtype_out)sum;
        }
    }
}

template<typename dtype_out, typename dtype_in>
void linear_colMajorW(buffer<dtype_out>& y,
                      const buffer<dtype_in>& x,
                      const buffer<dtype_in>& w,
                      int M, int K, int N)
{
    assert(static_cast<size_t>(M) * K == x.size());
    assert(static_cast<size_t>(K) * N == w.size());   // still K×N elements
    assert(static_cast<size_t>(M) * N == y.size());

    // Iterate over columns of W first so each w‑column is fetched linearly.
    for (int col = 0; col < N; ++col)
    {
        const dtype_in* w_col = &w[col * K];  // start of this column in column‑major layout

        for (int row = 0; row < M; ++row)
        {
            const dtype_in* x_row = &x[row * K];   // start of this row in x
            float sum = 0.0f;

            // Dot‑product of x_row and w_col
            for (int k = 0; k < K; ++k)
                sum += x_row[k] * w_col[k];        // w index is col*K + k

            y[row * N + col] = static_cast<dtype_out>(sum);
        }
    }
}

template<typename dtype_out, typename dtype_in>
void linear_colMajorW_with_bias(buffer<dtype_out>& y,
                                 const buffer<dtype_in>& x,
                                 const buffer<dtype_in>& w,
                                 int M, int K, int N)
{
    assert(static_cast<size_t>(M) * K == x.size());
    assert(static_cast<size_t>(K) * N + N == w.size());   // w contains bias (first N elements) + weights (K*N elements)
    assert(static_cast<size_t>(M) * N == y.size());

    const dtype_in* bias = &w[0];           // First N elements are bias
    const dtype_in* weights = &w[N];        // Remaining K*N elements are weights (column-major)

    // Iterate over columns of W first so each w‑column is fetched linearly.
    for (int col = 0; col < N; ++col)
    {
        const dtype_in* w_col = &weights[col * K];  // start of this column in column‑major layout
        const float bias_val = bias[col];           // bias for this column

        for (int row = 0; row < M; ++row)
        {
            const dtype_in* x_row = &x[row * K];   // start of this row in x
            float sum = bias_val;                   // Initialize with bias

            // Dot‑product of x_row and w_col
            for (int k = 0; k < K; ++k)
                sum += x_row[k] * w_col[k];        // w index is col*K + k

            y[row * N + col] = static_cast<dtype_out>(sum);
        }
    }
}


float get_relativeL2(buffer<dtype_out>& y, buffer<dtype_out>& y_ref){
    float rmse = 0;
    float ref_sum = 0;
    for (int i = 0; i < y.size(); i++){
        ref_sum += y_ref[i] * y_ref[i];
        rmse += (y[i] - y_ref[i]) * (y[i] - y_ref[i]);
    }
    return sqrt(rmse / y.size()) / sqrt(ref_sum / y.size());
}

float get_relativeL1(buffer<dtype_out>& y, buffer<dtype_out>& y_ref){
    float l1 = 0;
    float ref_sum = 0;
    for (int i = 0; i < y.size(); i++){
        ref_sum += abs(y_ref[i]);
        l1 += abs(y[i] - y_ref[i]);
    }
    return l1 / ref_sum;
}

float get_rmse(buffer<dtype_out>& y, buffer<dtype_out>& y_ref){
    float rmse = 0;
    for (int i = 0; i < y.size(); i++){
        rmse += (y[i] - y_ref[i]) * (y[i] - y_ref[i]);
    }
    return sqrt(rmse / y.size());
}

float get_cosine_similarity(buffer<dtype_out>& y, buffer<dtype_out>& y_ref){
    float dot_product = 0;
    float norm_y = 0;
    float norm_y_ref = 0;
    for (int i = 0; i < y.size(); i++){
        dot_product += y[i] * y_ref[i];
        norm_y += y[i] * y[i];
        norm_y_ref += y_ref[i] * y_ref[i];
    }
    return dot_product / (sqrt(norm_y) * sqrt(norm_y_ref));
}

int main(int argc, const char *argv[]) {
    // Fix the seed to ensure reproducibility in CI.
    srand(0);
    // // Program arguments parsing
    po::options_description desc("Allowed options");
    po::variables_map vm;
    arg_utils::add_default_options(desc);

    // // Add custom options
    // desc.add_options()("Device", po::value<std::string>()->default_value(""), "device type");
    // desc.add_options()("Trace Size", po::value<int>()->default_value(0), "TraceSize");
    // desc.add_options()("I,i", po::value<int>()->default_value(32), "Iterations");

    // arg_utils::parse_options(argc, argv, desc, vm);
    
    // // User logic
    // int M = vm["M"].as<int>();
    // int K = vm["K"].as<int>();
    // int Iterations = vm["I"].as<int>();
    // int N = 1;
    // int Y_VOLUME = M * 1;
    // int W_VOLUME = M * K;
    // int X_VOLUME = 1 * K;
    //TODO: pass as command line argument in the future

    int TRACE_SIZE = 64*1024; // in byte
    bool B_row_major = true;
    int ENABLE_BIAS = 1;
    int OUTPUT_MODE = 1;
    int M = 2048;
    int K = 2048;
    int N = 2048;
    int W_VOLUME = M*K;
    int X_VOLUME = K*N +N; //N is the bias
    
    int Y_VOLUME = M*N;
    int Iterations = 1;

    bool BFLOAT_OUT_TY = true;

    if(BFLOAT_OUT_TY){
        assert( sizeof(dtype_out)==2); // bfloat16 type
    }else{
        assert( sizeof(dtype_out)==4); // float type
    }

    bool pass = true;
    // NPU instance
    npu_manager npu_instance(npu_device::device_npu2);
    if (VERBOSE >= 1){
        npu_instance.get_npu_power(true);
        npu_instance.print_npu_info();
    }

    std::string xclbin_name = "build/xclbins/mm_bf16_accf32.xclbin";
    npu_app_desc accel_desc_0, accel_desc_1;
    accel_desc_0.xclbin_name = xclbin_name;
    accel_desc_0.app_name = "mm_bf16_accf32";


    npu_app app_0 = npu_instance.create_app(accel_desc_0);


    app_0.instr_seq->from_file("build/insts/mm_bf16_accf32.txt");

    buffer<float> seq_0 = app_0.instr_seq->dump().cast_to<float>();




    buffer<dtype_in> w_0 = app_0.create_bo_buffer<dtype_in>(W_VOLUME, 3);
    buffer<dtype_in> x_0 = app_0.create_bo_buffer<dtype_in>(X_VOLUME, 4);
    buffer<dtype_out> y_0 = app_0.create_bo_buffer<dtype_out>(Y_VOLUME, 5);

    buffer<char> trace_res = app_0.create_bo_buffer<char>(TRACE_SIZE, 6);

    for (int i = 0; i < W_VOLUME; i++){
        w_0[i] =  static_cast<std::bfloat16_t>(utils::getRand(-1, 1));

    }

    for (int i = 0; i < X_VOLUME; i++){
        x_0[i] =  static_cast<std::bfloat16_t>(utils::getRand(-1, 1));
    }
    if(ENABLE_BIAS == 0){
        // set fors N value to zero for no bias
        for(int i = 0; i < N; i++){
            x_0[i] = static_cast<std::bfloat16_t>(0.0);
        }
    }

    if (TRACE_SIZE > 0){
        memset(trace_res.data(), 0, TRACE_SIZE);
        trace_res.sync_to_device();
    }

    app_0.instr_seq->interpret();
    header_print("info", "Calculate reference for " << M << "x" << K << "x" << N);



    w_0.sync_to_device();
    x_0.sync_to_device();
    y_0.sync_to_device();


	
    header_print("info", "Running runtime test.");
    header_print("info", "Running kernel with bare call (direct based).");
    time_utils::time_with_unit npu_time = {0.0, "us"};
	// 
    time_utils::time_point start = time_utils::now();
    app_0(w_0, x_0, y_0, trace_res);

    time_utils::time_point stop = time_utils::now();
    npu_time.first += time_utils::duration_us(start, stop).first;

    MSG_BONDLINE(60);
    MSG_BOX_LINE(60, "NPU time with bare call: " << npu_time.first << " us");
    MSG_BONDLINE(60);
    y_0.sync_from_device();    
    if (TRACE_SIZE > 0){
        trace_res.sync_from_device();
        npu_instance.write_out_trace( (char*)trace_res.data(), TRACE_SIZE, "trace.txt");
    }

    buffer<dtype_out> y_ref_0(Y_VOLUME);    
    if(B_row_major){
        linear_with_bias(y_ref_0, w_0, x_0, M, K, N);
    }else{
        linear_colMajorW_with_bias(y_ref_0, w_0, x_0, M, K, N);
    }

    if(OUTPUT_MODE == 1){
        // now, do gelu on yref_0
        for (int i = 0; i < Y_VOLUME; i++){
            float x = static_cast<float>(y_ref_0[i]);
            float x_cubed = x * x * x;
            float inner = sqrt(2.0f / M_PI) * (x + 0.044715f * x_cubed);
            float gelu_val = 0.5f * x * (1.0f + tanh(inner));
            y_ref_0[i] = static_cast<dtype_out>(gelu_val);
        }
    }

    
    if (utils::compare_vectors(y_0, y_ref_0, -1, 1e-1, 1e-1) > 0){
        pass = false;
    }

    header_print("info", "Finished running kernel");
    header_print("info", "Running kernel with bare call (run based).");

    if (pass){
        header_print("info", "PASSED ");
    } else {
        header_print("info", "FAILED!");
    }
    header_print("INFO", "y res");
    utils::print_matrix(y_0, N);
    header_print("INFO", "y ref");
    utils::print_matrix(y_ref_0, N);    
    float rmse = get_rmse(y_0, y_ref_0);
    float relativeL1 = get_relativeL1(y_0, y_ref_0);
    float relativeL2 = get_relativeL2(y_0, y_ref_0);
    float cosine_similarity = get_cosine_similarity(y_0, y_ref_0);

    header_print("info", "Relative L1: " << relativeL1);
    header_print("info", "Relative L2: " << relativeL2);
    header_print("info", "Cosine similarity: " << cosine_similarity);
    header_print("info", "RMSE: " << rmse);
    header_print("info", "Finished running kernel");
    header_print("info", "Running kernel with bare call (run based).");

    return 0;
}

