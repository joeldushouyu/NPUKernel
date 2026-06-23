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
#include "VecScalarRuntimeSequence.hpp"
namespace po = boost::program_options;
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

    int total_vector_size = 4096;
    int Iterations = 1;


    bool pass = true;
    // NPU instance
    npu_manager npu_instance(npu_device::device_npu2);
    if (VERBOSE >= 1){
        npu_instance.get_npu_power(true);
        npu_instance.print_npu_info();
    }

    std::string xclbin_name = "build/xclbins/vec_scalar_add.xclbin";
    npu_app_desc accel_desc_0, accel_desc_1;
    accel_desc_0.xclbin_name = xclbin_name;
    accel_desc_0.app_name = "vec_scalar_add";


    npu_app app_0 = npu_instance.create_app(accel_desc_0);


    // app_0.instr_seq->from_file("build/insts/vec_scalar_add.txt");
    int SHM_0_control_packet_id = 20;
    generate_vector_scalar_runtime_sequence(
        *app_0.instr_seq,
        total_vector_size,
        SHM_0_control_packet_id
    );

    buffer<float> seq_0 = app_0.instr_seq->dump().cast_to<float>();




    buffer<dtype_in> vec_in_0 = app_0.create_bo_buffer<dtype_in>(total_vector_size, 3);
    buffer<dtype_out> vec_out_0 = app_0.create_bo_buffer<dtype_out>(total_vector_size, 4);
    buffer<dtype_in> emp_vec = app_0.create_bo_buffer<dtype_in>(1, 5); //NOTE: not used in this example at all, so`
    buffer<char> trace_res = app_0.create_bo_buffer<char>(TRACE_SIZE, 6);

    buffer<dtype_out> y_ref(total_vector_size);


    for (int i = 0; i < total_vector_size; i++){
        vec_in_0[i] =  static_cast<std::bfloat16_t>(utils::getRand(-1, 1));
        y_ref[i] = vec_in_0[i] + static_cast<std::bfloat16_t>(1.0);
    }


    if (TRACE_SIZE > 0){
        memset(trace_res.data(), 0, TRACE_SIZE);
        trace_res.sync_to_device();
    }

    app_0.instr_seq->interpret();
    

    vec_in_0.sync_to_device();
 
    header_print("info", "Running runtime test.");
    header_print("info", "Running kernel with bare call (direct based).");
    time_utils::time_with_unit npu_time = {0.0, "us"};


    time_utils::time_point start = time_utils::now();
    app_0(vec_in_0, vec_out_0, emp_vec, trace_res);

    time_utils::time_point stop = time_utils::now();
    npu_time.first += time_utils::duration_us(start, stop).first;

    MSG_BONDLINE(60);
    MSG_BOX_LINE(60, "NPU time with bare call: " << npu_time.first << " us");
    MSG_BONDLINE(60);
    vec_out_0.sync_from_device();    
    if (TRACE_SIZE > 0){
        trace_res.sync_from_device();
        npu_instance.write_out_trace( (char*)trace_res.data(), TRACE_SIZE, "trace.txt");
    }


    // // debug, the first 2 bfloat16 of vec_out_0 is actually a uint32_ address
    // // Cast the pointer from bfloat16_t* to uint32_t* and then read the value
    // uint32_t addr = *reinterpret_cast<uint32_t*>(vec_out_0.data());
    // std::cout <<"CT output addr is " << std::hex << addr << std::dec << std::endl;

    // std::bfloat16_t *vec_in_0_ptr = vec_in_0.data();
    // std::cout << "Refenrece addr is " << std::hex << reinterpret_cast<std::uintptr_t>(vec_in_0_ptr) << std::dec << std::endl;
   
   
    if (utils::compare_vectors(vec_out_0, y_ref, -1, 1e-1, 1e-1) > 0){
        pass = false;
    }

    header_print("info", "Finished running kernel");
    header_print("info", "Running kernel with bare call (run based).");

    if (pass){
        header_print("info", "PASSED ");
    } else {
        header_print("info", "FAILED!");
    }

    float rmse = get_rmse(vec_out_0, y_ref);
    float relativeL1 = get_relativeL1(vec_out_0, y_ref);
    float relativeL2 = get_relativeL2(vec_out_0, y_ref);
    float cosine_similarity = get_cosine_similarity(vec_out_0, y_ref);

    header_print("info", "Relative L1: " << relativeL1);
    header_print("info", "Relative L2: " << relativeL2);
    header_print("info", "Cosine similarity: " << cosine_similarity);
    header_print("info", "RMSE: " << rmse);
    header_print("info", "Finished running kernel");
    header_print("info", "Running kernel with bare call (run based).");

    return 0;
}

