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

#include "Q8NBlockAccessor.hpp"


void mvm(std::bfloat16_t* matrix, std::bfloat16_t* vec_in,
         int matrix_row_size, int matrix_col_size,
         std::bfloat16_t* vec_out) 
{
    // Iterate over each row of the matrix
    for (int i = 0; i < matrix_row_size; ++i) {
        
        // Use a 32-bit float for the accumulator to preserve precision
        // and prevent overflow during the summation.
        float sum = 0.0f; 

        for (int j = 0; j < matrix_col_size; ++j) {
            // Calculate index for Row-Major 1D array
            int matrix_index = (i * matrix_col_size) + j;

            // Perform multiplication and accumulation
            // Implicit conversion from bfloat16_t to float happens here
            sum += matrix[matrix_index] * vec_in[j];
        }

        // Store the result back into the output vector
        // Explicit cast back to bfloat16_t
        vec_out[i] = static_cast<std::bfloat16_t>(sum);
    }
}
int main(int argc, const char *argv[]) {
    // Fix the seed to ensure reproducibility in CI.
    srand(0);
    // // Program arguments parsing
    po::options_description desc("Allowed options");
    po::variables_map vm;
    arg_utils::add_default_options(desc);

    desc.add_options()
        ("trace_size", po::value<int>()->default_value(0), "Trace size")
        ("row_block_size", po::value<int>()->default_value(0), "Row block size")
        ("col_block_size", po::value<int>()->default_value(0), "Column block size")
        ("row_parallel_size", po::value<int>()->default_value(0), "Row parallel size")
        ("Vector_In_Size", po::value<int>()->default_value(-1), "Vector_In_Size")
        ("Vector_Out_Size", po::value<int>()->default_value(-1), "Vector_Out_Size")
        ("num_ct_per_column", po::value<int>()->default_value(4), "Num CT per column")
        ("num_of_column", po::value<int>()->default_value(8), "Num of column")
        ("ENABLE_RMS_NORMALIZATION", po::value<int>()->default_value(-1), "Enable normalization flag, 0 or 1")
        ("NX_TYPE", po::value<std::string>()->default_value(""), "Quantization type, e.g., Q80");

    po::positional_options_description p;
    p.add("device", 1);
    p.add("trace_size", 1);
    p.add("row_block_size", 1);
    p.add("col_block_size", 1);
    p.add("row_parallel_size", 1);
    p.add("Vector_In_Size", 1);
    p.add("Vector_Out_Size", 1);
    p.add("num_ct_per_column", 1);
    p.add("num_of_column", 1);
    p.add("ENABLE_RMS_NORMALIZATION", 1);
    p.add("NX_TYPE", 1);

    po::store(po::command_line_parser(argc, argv).options(desc).positional(p).run(), vm);
    po::notify(vm);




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




    const int row_block_size = vm["row_block_size"].as<int>();
    const int col_block_size = vm["col_block_size"].as<int>();
    const int row_parallel_size = vm["row_parallel_size"].as<int>();
    const int Q80_group_size =32;

    const int hidden_size = vm["Vector_In_Size"].as<int>(); 
    const int d_out_size = vm["Vector_Out_Size"].as<int>();


    
    std::vector<std::bfloat16_t> dequant_data;
    std::vector<uint8_t> quant_data;

    // load the two binary file into buffer
    if ("Q80" == vm["NX_TYPE"].as<std::string>()){
    
        std::string lm_head_weight_dequanted = "original_bf16.bin";
        std::string lm_head_weights_quantized = "packed_q80.bin";



        size_t lm_head_weight_dequanted_size = get_file_size(lm_head_weight_dequanted);
        size_t lm_head_weights_quantized_size = get_file_size(lm_head_weights_quantized);

        std::cout << "Dequanted file size: " << lm_head_weight_dequanted_size << " bytes" << std::endl;
        std::cout << "Quantized file size: " << lm_head_weights_quantized_size << " bytes" << std::endl;

        if (lm_head_weight_dequanted_size == 0 || lm_head_weights_quantized_size == 0) {
            std::cerr << "Error: Invalid file size(s)" << std::endl;
            return 1;
        }

        void* lm_head_weight_dequanted_buf = malloc(lm_head_weight_dequanted_size);
        void* lm_head_weights_quantized_buf = malloc(lm_head_weights_quantized_size);

        if (!lm_head_weight_dequanted_buf || !lm_head_weights_quantized_buf) {
            std::cerr << "Error: Memory allocation failed" << std::endl;
            free(lm_head_weight_dequanted_buf);
            free(lm_head_weights_quantized_buf);
            return 1;
        }

        // load
        {
            std::ifstream file1(lm_head_weight_dequanted, std::ios::binary);
            if (!file1.is_open()) {
                std::cerr << "Error: Cannot open " << lm_head_weight_dequanted << std::endl;
                free(lm_head_weight_dequanted_buf);
                free(lm_head_weights_quantized_buf);
                return 1;
            }
            file1.read(static_cast<char*>(lm_head_weight_dequanted_buf), lm_head_weight_dequanted_size);
            file1.close();

            std::ifstream file2(lm_head_weights_quantized, std::ios::binary);
            if (!file2.is_open()) {
                std::cerr << "Error: Cannot open " << lm_head_weights_quantized << std::endl;
                free(lm_head_weight_dequanted_buf);
                free(lm_head_weights_quantized_buf);
                return 1;
            }
            file2.read(static_cast<char*>(lm_head_weights_quantized_buf), lm_head_weights_quantized_size);
            file2.close();
        }
        
        std::cout << "Files loaded successfully" << std::endl;

    


        quant_data.resize(lm_head_weights_quantized_size);
        memcpy(quant_data.data(), lm_head_weights_quantized_buf, lm_head_weights_quantized_size);


        // dequant only one block 
        dequant_qx8n_to_bf16(quant_data.data(),
            d_out_size/row_block_size,
            hidden_size/col_block_size,
            row_block_size, col_block_size,
            row_parallel_size, Q80_group_size,
            dequant_data
        );


    }


    buffer<int8_t> data_buffer_npu = app_0.create_bo_buffer<int8_t>(
         quant_data.size() , 3
    );

    buffer<std::bfloat16_t> vec_in_buffer_npu = app_0.create_bo_buffer<std::bfloat16_t>(
        hidden_size, 4
    );
    buffer<std::bfloat16_t> vec_out_buffer_npu = app_0.create_bo_buffer<std::bfloat16_t>(
        d_out_size, 5
    );

    memcpy(data_buffer_npu.data(), quant_data.data(), sizeof(int8_t) *quant_data.size());
    std::cout << "Quantized weights copied to NPU buffer." << std::endl;
    float min_val = -5.0f;
    float max_val = 5.0f;

    for ( int i = 0; i < hidden_size; i++ ) {
        float val = ((float) rand() / RAND_MAX) * (max_val - min_val) + min_val;
        vec_in_buffer_npu[i] = std::bfloat16_t(val);
    }
    std::cout << "Input vector initialized and copied to NPU buffer." << std::endl;


    data_buffer_npu.sync_to_device();
    vec_in_buffer_npu.sync_to_device();

    time_utils::time_with_unit npu_time = {0.0, "us"};
    time_utils::time_point start = time_utils::now();

    app_0(data_buffer_npu, vec_in_buffer_npu, vec_out_buffer_npu);
    time_utils::time_point stop = time_utils::now();
    npu_time.first += time_utils::duration_us(start, stop).first;

    MSG_BONDLINE(60);
    MSG_BOX_LINE(60, "NPU time with bare call: " << npu_time.first << " us");
    MSG_BONDLINE(60);    
    vec_out_buffer_npu.sync_from_device();


    std::cout << "NPU computation completed. Sample output values:" << std::endl;
    std::vector<std::bfloat16_t>  vec_out_reference(d_out_size, 0);
    mvm(
        dequant_data.data(), vec_in_buffer_npu.data(),
        d_out_size, hidden_size,
        vec_out_reference.data()
    );
    std::cout << "Reference MVM computation completed." << std::endl;
    // compare the error 




    print_error_metrics<std::bfloat16_t, std::bfloat16_t>(
        vec_out_buffer_npu.data(),        
        vec_out_reference.data(),

        1,
        1,
        d_out_size,
        1,
        d_out_size
        
    );








    return 0;
}

