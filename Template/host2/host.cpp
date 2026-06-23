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
#include <stdfloat>
#include "debug_utils.hpp"

#include "typedef.hpp"
#include "npu_utils.hpp"
#include "vm_args.hpp"
#include "utils.hpp"
#include "mvm_sequence.hpp"
#include "experimental/xrt_kernel.h"
#include "experimental/xrt_queue.h"

namespace po = boost::program_options;

buffer<float> test_func(){
    buffer<float> w(100);
    for (int i = 0; i < 100; i++){
        w[i] = i;
    }
    return w;
}

void linear(buffer<dtype_out>& y, buffer<dtype_in>& w, buffer<dtype_in>& x);

int main(int argc, const char *argv[]) {
    // Fix the seed to ensure reproducibility in CI.
    srand(0);
    // Program arguments parsing
    po::options_description desc("Allowed options");
    po::variables_map vm;
    arg_utils::add_default_options(desc);

    // Add custom options
    desc.add_options()("M,m", po::value<int>()->default_value(128 * 4 * 4), "M");
    desc.add_options()("K,k", po::value<int>()->default_value(128 * 4), "K");
    desc.add_options()("I,i", po::value<int>()->default_value(32), "Iterations");

    arg_utils::parse_options(argc, argv, desc, vm);
    
    // User logic
    int M = vm["M"].as<int>();
    int K = vm["K"].as<int>();
    int Iterations = vm["I"].as<int>();
    int N = 1;
    int Y_VOLUME = M * 1;
    int W_VOLUME = M * K;
    int X_VOLUME = 1 * K;

    bool pass = true;
    // NPU instance
    npu_manager npu_instance(npu_device::device_npu2);
    if (VERBOSE >= 1){
        npu_instance.get_npu_power(true);
        npu_instance.print_npu_info();
    }

    std::string xclbin_name = "build/xclbins/mvm_i8.xclbin";
    npu_app_desc accel_desc_0, accel_desc_1;
    accel_desc_0.xclbin_name = xclbin_name;
    accel_desc_0.app_name = "mvm_i8_compiled";
    accel_desc_1.xclbin_name = xclbin_name;
    accel_desc_1.app_name = "mvm_i8_generated";

    header_print("info", "Matrix size " << M << "x" << K << "x" << N);

    npu_app app_0 = npu_instance.create_app(accel_desc_0);
    npu_app app_1 = npu_instance.create_app(accel_desc_1);


    app_0.instr_seq->from_file("build/insts/mvm_i8.txt");
    generate_mvm_sequence(*app_1.instr_seq, M, K, 128, 128, 2, 2);

    buffer<float> seq_0 = app_0.instr_seq->dump().cast_to<float>();
    buffer<float> seq_1 = app_1.instr_seq->dump().cast_to<float>();

    // compare the two sequences
    if (utils::compare_vectors(seq_0, seq_1) > 0){
        std::cout << "Sequences are not the same!" << std::endl;
        return 0;
    } else {
        std::cout << "Sequences are the same!" << std::endl;
    }
    app_1.instr_seq->interpret();

    buffer<dtype_in> w_0 = app_0.create_bo_buffer<dtype_in>(W_VOLUME, 3);
    buffer<dtype_in> x_0 = app_0.create_bo_buffer<dtype_in>(X_VOLUME, 4);
    buffer<dtype_out> y_0 = app_0.create_bo_buffer<dtype_out>(Y_VOLUME, 5);

    buffer<dtype_in> w_1 = app_1.create_bo_buffer<dtype_in>(W_VOLUME, 3);
    buffer<dtype_in> x_1 = app_1.create_bo_buffer<dtype_in>(X_VOLUME, 4);
    buffer<dtype_out> y_1 = app_1.create_bo_buffer<dtype_out>(Y_VOLUME, 5);


    for (int i = 0; i < W_VOLUME; i++){
        w_0[i] = utils::getRandInt(-3, 3);
        w_1[i] = utils::getRandInt(-3, 3);
    }

    for (int i = 0; i < X_VOLUME; i++){
        x_0[i] = utils::getRandInt(-3, 3);
        x_1[i] = utils::getRandInt(-3, 3);
    }
 
    header_print("info", "Calculate reference for " << M << "x" << K << "x" << N);
    buffer<dtype_out> y_ref_0(Y_VOLUME);    
    buffer<dtype_out> y_ref_1(Y_VOLUME);    
    linear(y_ref_0, w_0, x_0);
    linear(y_ref_1, w_1, x_1);

    w_0.sync_to_device();
    w_1.sync_to_device();
    x_0.sync_to_device();
    x_1.sync_to_device();


	
    header_print("info", "Running runtime test.");
    header_print("info", "Running kernel with bare call (direct based).");
    time_utils::time_with_unit npu_time = {0.0, "us"};
	
    buffer<dtype_out> y0_0 = y_0; // for testing copy of a bo
    for (int i = 0; i < Iterations; i++) {
        time_utils::time_point start = time_utils::now();
        app_0(w_0, x_0, y0_0);
        app_1(w_1, x_1, y_1);
	    time_utils::time_point stop = time_utils::now();
	    npu_time.first += time_utils::duration_us(start, stop).first;
    }
    npu_time.first /= Iterations * 2.0;
    MSG_BONDLINE(60);
    MSG_BOX_LINE(60, "NPU time with bare call: " << npu_time.first << " us");
    MSG_BONDLINE(60);

    y_0.sync_from_device();    
    y_1.sync_from_device();
    if (utils::compare_vectors(y_0, y_ref_0, -1, 1e-1, 1e-1) > 0){
        pass = false;
    }
    if (utils::compare_vectors(y_1, y_ref_1, -1, 1e-1, 1e-1) > 0){
        pass = false;
    }     

    header_print("info", "Finished running kernel");
    header_print("info", "Running kernel with bare call (run based).");

    npu_sequence* instr_ptr = app_1.instr_seq;
    generate_mvm_sequence(*instr_ptr, M, K, 128, 128, 2, 2); // for test the regeneration of sequence
    auto run_0 = app_0.create_run(w_0, x_0, y_0);
    auto run_1 = app_1.create_run(w_1, x_1, y_1);
    
    npu_time.first = 0;
    for (int i = 0; i < Iterations; i++) {
        time_utils::time_point start = time_utils::now();
        run_0.start();
        run_0.wait();
        run_1.start();
        run_1.wait();
	    time_utils::time_point stop = time_utils::now();
	    npu_time.first += time_utils::duration_us(start, stop).first;

    }
    npu_time.first /= Iterations * 2.0;
    MSG_BONDLINE(60);
    MSG_BOX_LINE(60, "NPU time with bare call (run): " << npu_time.first << " us");
    MSG_BONDLINE(60);

    y_0.sync_from_device();    
    y_1.sync_from_device();
    header_print("info", "Finished running kernel");

    if (utils::compare_vectors(y_0, y_ref_0, -1, 1e-1, 1e-1) > 0){
        pass = false;
    }
    if (utils::compare_vectors(y_1, y_ref_1, -1, 1e-1, 1e-1) > 0){
        pass = false;
    }
    // run with runlist
    xrt::runlist runlist = npu_instance.create_runlist(app_0);
    y_0.memset(0);
    y_1.memset(0);
    for (int i = 0; i < Iterations; i++){
        xrt::run run_0 = app_0.create_run(w_0, x_0, y_0);
        xrt::run run_1 = app_1.create_run(w_1, x_1, y_1);
        runlist.add(run_0);
        runlist.add(run_1);
    }
    
    npu_time.first = 0;

    {
        time_utils::time_point start = time_utils::now();
        runlist.execute();
        runlist.wait();
        time_utils::time_point stop = time_utils::now();
        npu_time.first += time_utils::duration_us(start, stop).first;
    }
    npu_time.first /= Iterations * 2.0;
    MSG_BONDLINE(60);
    MSG_BOX_LINE(60, "NPU time with runlist: " << npu_time.first << " us");
    MSG_BONDLINE(60);
    y_0.sync_from_device();    
    y_1.sync_from_device();

    if (pass){
        header_print("info", "PASSED ");
    } else {
        header_print("info", "FAILED!");
    }

    // utils::print_npu_profile(npu_time, 2.0 * float(M) * float(K) * float(N), 1000);
    return 0;
}

void linear(buffer<dtype_out>& y, buffer<dtype_in>& w, buffer<dtype_in>& x){
    int in_features = x.size();
    int out_features = y.size();
    assert((in_features * out_features) == w.size());
    int v = 0;
    for (int row = 0; row < out_features; row++){
        dtype_out sum = 0;
        for (int col = 0; col < in_features; col++){
            sum = sum + dtype_out(w[v++] * x[col]);
        }
        y[row] = sum;
    }
}