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
//NOTE only work for linux after b9aeab41ebd10301cd37031054ae5ae0dd5db13e commit, 
//TODO: test on windows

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
    std::cout << "Test xrt buffer" << std::endl;
    // // User logic
    // int M = vm["M"].as<int>();
    // int K = vm["K"].as<int>();
    // int Iterations =1;// vm["I"].as<int>();
    // int N = 1;
    // int Y_VOLUME = M * 1;
    // int W_VOLUME = M * K;
    // int X_VOLUME = 1 * K;
    int vector_size = 1024;
    bool pass = true;
    int32_t * add_1_res = static_cast<dtype_out*> (aligned_alloc(4096, vector_size*sizeof(int32_t)));    
    // NPU instance
    
    npu_manager npu_instance(npu_device::device_npu2);
    if (VERBOSE >= 1){
        npu_instance.get_npu_power(true);
        npu_instance.print_npu_info();
    }


    npu_app_desc accel_desc_0, accel_desc_1;
    accel_desc_0.xclbin_name = "vector_scalar_add_1_to_1024_int32_vec.xclbin";
    accel_desc_0.app_name = "vector_scalar_add_1";
    accel_desc_1.xclbin_name = "vector_scalar_add_2_to_1024_int32_vec.xclbin";
    accel_desc_1.app_name = "vector_scalar_add_2";


    npu_app app_0 = npu_instance.create_app(accel_desc_0);
    npu_app app_1 = npu_instance.create_app(accel_desc_1);


    app_0.instr_seq->from_file("vector_scalar_add_1_to_1024_int32_vec.bin");
    app_1.instr_seq->from_file("vector_scalar_add_2_to_1024_int32_vec.bin");

    buffer<float> seq_0 = app_0.instr_seq->dump().cast_to<float>();
    buffer<float> seq_1 = app_1.instr_seq->dump().cast_to<float>();

    // compare the two sequences


    buffer<int32_t> app0_in = app_0.create_bo_buffer<int32_t>(vector_size, 3);
    buffer<int32_t> app0_out = app_0.create_bo_buffer<int32_t>(add_1_res, vector_size, 4);

    buffer<int32_t> app1_in = app_1.create_bo_buffer<int32_t>(add_1_res, vector_size, 3);
    buffer<int32_t> app1_out = app_1.create_bo_buffer<int32_t>(vector_size, 4);

    for (int i = 0; i < vector_size; i++){
        app0_in[i] = i;
    }

    app0_in.sync_to_device();
    app_0(app0_in, app0_out);
    app0_out.sync_from_device();    
    for(int i = 0; i < vector_size; i++){
        assert(i+1 == app0_out[i]);
    }

    // now run add 2 test
    app1_in.sync_from_device();
    app_1(app1_in, app1_out);
    app1_out.sync_from_device();
    for(int i = 0; i < vector_size; i++){
        assert(i+3 == app1_out[i]);
    }


    if (pass){
        header_print("info", "PASSED ");
    } else {
        header_print("info", "FAILED!");
    }

    return 0;
}

