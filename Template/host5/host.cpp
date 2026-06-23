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
#include <chrono>
#include <iostream>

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
#include <immintrin.h> // For AVX-512 intrinsics
#include "debug_utils.hpp"

#include "typedef.hpp"
#include "npu_utils.hpp"
#include "vm_args.hpp"
#include "utils.hpp"

#include "xrt/xrt_bo.h"
#include "xrt/xrt_device.h"
#include "xrt/xrt_kernel.h"
#include "experimental/xrt_kernel.h"
#include "experimental/xrt_queue.h"

namespace po = boost::program_options;

/* ---------- Struct that holds every argument --------- */
struct MatmulArgs {
    std::string arch;
    int trace_size;
    int M_size, K_size, N_size;
    int m, k, n;
    int IS_B_ROW_MAJOR;
    int total_row, total_col;
};

/* ---------- Argument‑parsing helper (no try/catch) ---- */
bool parse_matmul_args(int argc, char* argv[], MatmulArgs& args)
{
    po::options_description desc("Run matmul with command line arguments");
    desc.add_options()
        ("arch",          po::value<std::string>(&args.arch)->required(),              "Architecture type")
        ("trace_size",    po::value<int>(&args.trace_size)->required(),                "Trace buffer size")
        ("M_size",        po::value<int>(&args.M_size)->required(),                    "Global M size")
        ("K_size",        po::value<int>(&args.K_size)->required(),                    "Global K size")
        ("N_size",        po::value<int>(&args.N_size)->required(),                    "Global N size")
        ("m",             po::value<int>(&args.m)->required(),                         "Tile‑local m")
        ("k",             po::value<int>(&args.k)->required(),                         "Tile‑local k")
        ("n",             po::value<int>(&args.n)->required(),                         "Tile‑local n")
        ("IS_B_ROW_MAJOR",po::value<int>(&args.IS_B_ROW_MAJOR)->required(),            "B matrix layout")
        ("total_row",     po::value<int>(&args.total_row)->required(),                 "Total row tiles")
        ("total_col",     po::value<int>(&args.total_col)->required(),                 "Total col tiles");

    po::positional_options_description pos;
    pos.add("arch", 1).add("trace_size", 1).add("M_size", 1).add("K_size", 1)
       .add("N_size", 1).add("m", 1).add("k", 1).add("n", 1)
       .add("IS_B_ROW_MAJOR", 1).add("total_row", 1).add("total_col", 1);

    po::variables_map vm;
    po::store(po::command_line_parser(argc, argv).options(desc).positional(pos).run(), vm);

    // Manually ensure every required argument is present
    const bool ok =
        vm.count("arch")          && vm.count("trace_size") &&
        vm.count("M_size")        && vm.count("K_size")     && vm.count("N_size") &&
        vm.count("m")             && vm.count("k")          && vm.count("n") &&
        vm.count("IS_B_ROW_MAJOR")&& vm.count("total_row")  && vm.count("total_col");

    if (!ok) {
        std::cerr << "Error: missing required positional arguments.\n\n" << desc << '\n';
        return false;
    }

    po::notify(vm);   // safe because everything required is present
    return true;
}


// void linear(buffer<dtype_out>& y, buffer<dtype_in>& x, buffer<dtype_in>& w, int M, int K, int N){
//     assert((M * K) == x.size());
//     assert((K * N) == w.size());
//     assert((M * N) == y.size());
//     for (int row = 0; row < M; row++){
//         for (int col = 0; col < N; col++){
//             float sum = 0;
//             for (int k = 0; k < K; k++){
//                 sum = sum + (x[row * K + k] * w[k * N + col]);
//             }
//             y[row * N + col] = (dtype_out)sum;
//         }
//     }
// }

// template<typename dtype_out, typename dtype_in>
// void linear_colMajorW(buffer<dtype_out>& y,
//                       const buffer<dtype_in>& x,
//                       const buffer<dtype_in>& w,
//                       int M, int K, int N)
// {
//     assert(static_cast<size_t>(M) * K == x.size());
//     assert(static_cast<size_t>(K) * N == w.size());   // still K×N elements
//     assert(static_cast<size_t>(M) * N == y.size());

//     // Iterate over columns of W first so each w‑column is fetched linearly.
//     for (int col = 0; col < N; ++col)
//     {
//         const dtype_in* w_col = &w[col * K];  // start of this column in column‑major layout

//         for (int row = 0; row < M; ++row)
//         {
//             const dtype_in* x_row = &x[row * K];   // start of this row in x
//             float sum = 0.0f;

//             // Dot‑product of x_row and w_col
//             for (int k = 0; k < K; ++k)
//                 sum += x_row[k] * w_col[k];        // w index is col*K + k

//             y[row * N + col] = static_cast<dtype_out>(sum);
//         }
//     }
// }
void linear_simd_bf16(std::bfloat16_t* y,
                       const std::bfloat16_t* x,
                       const std::bfloat16_t* w,
                       int M, int K, int N) {
    assert(static_cast<size_t>(M) * K > 0);
    assert(static_cast<size_t>(K) * N > 0);
    assert(static_cast<size_t>(M) * N > 0);

    constexpr int VEC_WIDTH_PS = 16; 

    for (int row = 0; row < M; ++row) {
        int col = 0;
        for (; col <= N - VEC_WIDTH_PS; col += VEC_WIDTH_PS) {
            __m512 y_vec_ps = _mm512_setzero_ps();

            for (int k = 0; k < K; ++k) {
                __m512 x_broadcast_ps = _mm512_set1_ps(static_cast<float>(x[row * K + k]));

                // Load 16 bfloat16s from w's row into a generic 256-bit integer vector.
                __m256i w_vec_int = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(&w[k * N + col])
                );

                // **FIX**: Cast the integer vector to a bfloat16 vector before conversion.
                __m512 w_vec_ps = _mm512_cvtpbh_ps(reinterpret_cast<__m256bh>(w_vec_int));

                y_vec_ps = _mm512_fmadd_ps(x_broadcast_ps, w_vec_ps, y_vec_ps);
            }
            
            // Convert the final float32 accumulator back to a bfloat16 vector type.
            __m256bh y_vec_bf16 = _mm512_cvtneps_pbh(y_vec_ps);

            // **FIX**: Cast the bfloat16 vector to an integer vector for the store instruction.
            _mm256_storeu_si256(
                reinterpret_cast<__m256i*>(&y[row * N + col]),
                reinterpret_cast<__m256i>(y_vec_bf16)
            );
        }

        // Remainder loop for columns (if N is not a multiple of 16)
        for (; col < N; ++col) {
            float sum = 0.0f;
            for (int k = 0; k < K; ++k) {
                sum += static_cast<float>(x[row * K + k]) * static_cast<float>(w[k * N + col]);
            }
            y[row * N + col] = static_cast<std::bfloat16_t>(sum);
        }
    }
}
void linear_row_major_w_modified(std::bfloat16_t* y,
                                 const std::bfloat16_t* x,
                                 const std::bfloat16_t* w,
                                 int M, int K, int N) {
    assert(static_cast<size_t>(M) * K > 0);
    assert(static_cast<size_t>(K) * N > 0);
    assert(static_cast<size_t>(M) * N > 0);

    // AVX512 processes 16 float32 values at once.
    constexpr int VEC_WIDTH_PS = 16; 

    for (int row = 0; row < M; ++row) {
        int col = 0;
        // Process 16 columns of the output matrix at a time.
        for (; col <= N - VEC_WIDTH_PS; col += VEC_WIDTH_PS) {
            // Initialize a vector of 16 floats to accumulate results.
            __m512 y_vec_ps = _mm512_setzero_ps();

            for (int k = 0; k < K; ++k) {
                // 1. Load a single bfloat16 value from x, convert it to float, and broadcast it 
                //    across a 16-element float vector.
                __m512 x_broadcast_ps = _mm512_set1_ps(static_cast<float>(x[row * K + k]));

                // 2. Load 16 bfloat16 values from the k-th row of w.
                __m256i w_vec_bf16_raw = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(&w[k * N + col])
                );

                // 3. Convert the bfloat16 vector from w to a float32 vector.
                __m512 w_vec_ps = _mm512_cvtpbh_ps(reinterpret_cast<__m256bh>(w_vec_bf16_raw));

                // 4. Perform fused multiply-add on float32 vectors. The accumulation happens here.
                y_vec_ps = _mm512_fmadd_ps(x_broadcast_ps, w_vec_ps, y_vec_ps);
            }
            
            // 5. Convert the final float32 accumulator vector back to a bfloat16 vector.
            __m256bh y_vec_bf16 = _mm512_cvtneps_pbh(y_vec_ps);

            // 6. Store the 16 bfloat16 results back into the output matrix y.
            _mm256_storeu_si256(
                reinterpret_cast<__m256i*>(&y[row * N + col]),
                reinterpret_cast<__m256i>(y_vec_bf16)
            );
        }

        // Remainder loop for columns where N is not a multiple of 16.
        // This part performs the same logic using scalar float calculations.
        for (; col < N; ++col) {
            float sum = 0.0f;
            for (int k = 0; k < K; ++k) {
                sum += static_cast<float>(x[row * K + k]) * static_cast<float>(w[k * N + col]);
            }
            y[row * N + col] = static_cast<std::bfloat16_t>(sum);
        }
    }
}

void linear_colMajorW_simd_bf16(std::bfloat16_t* y,
                                 const std::bfloat16_t* x,
                                 const std::bfloat16_t* w,
                                 int M, int K, int N) {
    assert(static_cast<size_t>(M) * K > 0);
    assert(static_cast<size_t>(K) * N > 0);
    assert(static_cast<size_t>(M) * N > 0);

    constexpr int VEC_WIDTH_BF16 = 32;

    for (int row = 0; row < M; ++row) {
        for (int col = 0; col < N; ++col) {
            const auto* x_row = &x[row * K];
            const auto* w_col = &w[col * K];

            __m512 sum_vec_ps = _mm512_setzero_ps();
            
            int k = 0;
            for (; k <= K - VEC_WIDTH_BF16; k += VEC_WIDTH_BF16) {
                // Load 32 bfloat16s into generic 512-bit integer vectors.
                __m512i x_vec_int = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(&x_row[k]));
                __m512i w_vec_int = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(&w_col[k]));

                // **FIX**: Cast the integer vectors to bfloat16 vectors for the dot product instruction.
                sum_vec_ps = _mm512_dpbf16_ps(sum_vec_ps,
                                              reinterpret_cast<__m512bh>(x_vec_int),
                                              reinterpret_cast<__m512bh>(w_vec_int));
            }

            float sum = _mm512_reduce_add_ps(sum_vec_ps);

            // Remainder loop
            for (; k < K; ++k) {
                sum += static_cast<float>(x_row[k]) * static_cast<float>(w_col[k]);
            }

            y[row * N + col] = static_cast<std::bfloat16_t>(sum);
        }
    }
}
// use float for calculation
void linear_col_major_w_modified(std::bfloat16_t* y,
                                 const std::bfloat16_t* x,
                                 const std::bfloat16_t* w,
                                 int M, int K, int N) {
    assert(static_cast<size_t>(M) * K > 0);
    assert(static_cast<size_t>(K) * N > 0);
    assert(static_cast<size_t>(M) * N > 0);
    
    // A 512-bit vector can hold 32 bfloat16 values.
    constexpr int VEC_WIDTH_BF16 = 32;

    for (int row = 0; row < M; ++row) {
        for (int col = 0; col < N; ++col) {
            const auto* x_row = &x[row * K];
            // For column-major w, the entire column is contiguous in memory.
            const auto* w_col = &w[col * K];

            // Initialize a float32 vector to accumulate dot product results.
            __m512 sum_vec_ps = _mm512_setzero_ps();
            
            int k = 0;
            // Process K in chunks of 32 bfloat16 values.
            for (; k <= K - VEC_WIDTH_BF16; k += VEC_WIDTH_BF16) {
                // 1. Load 32 bfloat16s from the input row and weight column.
                __m512bh x_vec_bf16 = reinterpret_cast<__m512bh>(_mm512_loadu_si512(&x_row[k]));
                __m512bh w_vec_bf16 = reinterpret_cast<__m512bh>(_mm512_loadu_si512(&w_col[k]));

                // 2. Compute dot product of bfloat16 vectors, accumulating in a float32 vector.
                // This intrinsic handles the conversion and accumulation internally.
                sum_vec_ps = _mm512_dpbf16_ps(sum_vec_ps, x_vec_bf16, w_vec_bf16);
            }

            // 3. Horizontally add the partial sums in the float32 accumulator vector to get a single float.
            float sum = _mm512_reduce_add_ps(sum_vec_ps);

            // Remainder loop for K not a multiple of 32.
            // Calculation continues with scalar floats.
            for (; k < K; ++k) {
                sum += static_cast<float>(x_row[k]) * static_cast<float>(w_col[k]);
            }
            
            // 4. Cast the final float sum back to bfloat16 and store in the output matrix.
            y[row * N + col] = static_cast<std::bfloat16_t>(sum);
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

int main(int argc,  char *argv[]) {
    // Fix the seed to ensure reproducibility in CI.
    srand(0);
    // // Program arguments parsing
    MatmulArgs args;
    if (!parse_matmul_args(argc, argv, args))
        return 1;  // parsing failed; message already printed

    /* ---- Parsed values are now in 'args' ---- */
    std::cout << "arch: " << args.arch << '\n'
              << "trace_size: " << args.trace_size << '\n'
              << "M_size: " << args.M_size << ", K_size: " << args.K_size
              << ", N_size: " << args.N_size << '\n'
              << "m: " << args.m << ", k: " << args.k << ", n: " << args.n << '\n'
              << "IS_B_ROW_MAJOR: " << args.IS_B_ROW_MAJOR << '\n'
              << "total_row: " << args.total_row << ", total_col: " << args.total_col << '\n';

    bool B_row_major = args.IS_B_ROW_MAJOR==1;
    std::cout << "IS B_row_major" <<B_row_major << "!!"<< std::endl;
    int M = args.M_size;
    int K = args.K_size;
    int N = args.N_size;

    int W_VOLUME = M*K;
    int X_VOLUME = K*N;
    int Y_VOLUME = M*N;
    int Iterations = 100;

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

    for (int i = 0; i < W_VOLUME; i++){
        w_0[i] =  static_cast<std::bfloat16_t>(utils::getRand(-1, 1));

    }
    for (int i = 0; i < X_VOLUME; i++){
        x_0[i] =  static_cast<std::bfloat16_t>(utils::getRand(-1, 1));
    }


    header_print("info", "Calculate reference for " << M << "x" << K << "x" << N);
    buffer<dtype_out> y_ref_0(Y_VOLUME);    
    buffer<dtype_out> y_ref_1(Y_VOLUME);    
    // if(B_row_major){
    //     linear(y_ref_0, w_0, x_0, M, K, N);
    // }else{
    //     linear_colMajorW(y_ref_0, w_0, x_0, M, K, N);
    // }
    if(B_row_major){
        linear_row_major_w_modified(y_ref_0.data(), w_0.data(), x_0.data(), M, K, N);
    }else{
        linear_col_major_w_modified(y_ref_0.data(), w_0.data(), x_0.data(), M, K, N);
    }

    w_0.sync_to_device();
    x_0.sync_to_device();

    int m = args.m;
    int n = args.n;
    int k = args.k;
    unsigned long data_size = M * K * N / n / 4 + K * N * M / m / 8;
	
    header_print("info", "Running runtime test.");
    header_print("info", "Running kernel with bare call (direct based).");
    time_utils::time_with_unit npu_time = {0.0, "us"};
    time_utils::time_point start = time_utils::now();
    app_0(w_0, x_0, y_0);
    time_utils::time_point stop = time_utils::now();
    npu_time.first += time_utils::duration_us(start, stop).first;

    MSG_BONDLINE(60);
    MSG_BOX_LINE(60, "NPU time with bare call For single call: " << npu_time.first << " us");
    MSG_BONDLINE(60);
    y_0.sync_from_device();    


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
    utils::print_matrix(y_0, 64);
    header_print("INFO", "y ref");
    utils::print_matrix(y_ref_0, 64);    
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

    // runlist to check performance 
    npu_time.first = 0;
    xrt::runlist runlist = npu_instance.create_runlist(app_0);
    y_0.memset(0);
    for(int i = 0; i<Iterations; i++){
        xrt::run run_0 = app_0.create_run(w_0, x_0, y_0);
        runlist.add(run_0);
    }

    npu_time.first = 0;
    {
        time_utils::time_point start = time_utils::now();
        runlist.execute();
        runlist.wait();
        time_utils::time_point stop = time_utils::now();
        npu_time.first += time_utils::duration_us(start, stop).first;
    }
    y_0.sync_from_device();
    MSG_BONDLINE(60);
    MSG_BOX_LINE(60, "NPU time with runlist: " << npu_time.first << " us");
    MSG_BONDLINE(60);    
    double row_major_CT_min_cycle = 4600; // for each K_div k
    double col_major_CT_min_cycle = 4800;
    if (k == 128){
        row_major_CT_min_cycle = 7000; // for each K_div k
        col_major_CT_min_cycle = 8500;
    }

    double freq = 1.8e9;

    double row_major_CT_compute_second = row_major_CT_min_cycle / freq;
    double col_major_CT_compute_second = col_major_CT_min_cycle / freq;
    
    std::cout <<"row major compute time second" << row_major_CT_compute_second << std::endl;

    auto A_repeat = (N/(8*n));
    auto B_repeat = (M/(4*m));
    auto read_data_size = (M*K*A_repeat  + K*N*B_repeat)*2.0;
    auto write_data_size = M*N*2;

    utils::print_npu_profile(npu_time, 2.0 * float(M) * float(K) * float(N), Iterations);

    // some stats
    auto average_time_us = npu_time.first/Iterations;
    auto average_time_s = average_time_us/(1e6);
    std::cout <<"average time in second " << average_time_s << std::endl;

    double theory_read_utilization_GBps  = 0.0;
    double theorty_total_CT_call  = ((M*K*1.0) / (4.0*m*8.0*n)) * (double(K) / double(k));
    std::cout <<"m is " << m <<std::endl;
    if(B_row_major){
        theory_read_utilization_GBps = ((2.0*k)/(row_major_CT_min_cycle)) * (4.0*m + 8.0*n) * 1.8;
    }else{
        theory_read_utilization_GBps = ((2.0*k)/double(col_major_CT_min_cycle)) * (4.0*m + 8.0*n) * 1.8;
    }
    double actual_read_utilization_GBps = (read_data_size/(1e9) ) /  average_time_s;
    double actual_write_utilization_GBps = (write_data_size/(1e9) /average_time_s);
    MSG_BOX_LINE(60, "Theory read memory utilization " << theory_read_utilization_GBps);
    MSG_BOX_LINE(60, "Actual read memory utilization " << actual_read_utilization_GBps);
    MSG_BOX_LINE(60, "Actual write memory utilization " << actual_write_utilization_GBps);
        


    return 0;
}




