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
#include "LmHeadQ80.hpp"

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


// for now
//TODO: FIXME: D now

#include "Q8NBlockAccessor.hpp"







void reorder_cpy_q80(uint8_t *dst, std::vector<uint8_t>& src, const int col, const int vertical_blocks = 2, 
    const int q4nx_q80_row_size = 32, const int q4nx_q80_col_size = 256
)
{
    // memcpy(dst, src.data(), src.size());
    // return;
    int a_block_size = sizeof(uint16_t) * q4nx_q80_row_size *(q4nx_q80_col_size/32); // scale
    a_block_size += sizeof(int8_t) * q4nx_q80_row_size * q4nx_q80_col_size; // data
    const int blocks_per_row = col / q4nx_q80_col_size;

    const int rows = src.size() / a_block_size / blocks_per_row;

    uint8_t *dst_ptr = dst;
    std::vector<uint8_t *> src_ptr(vertical_blocks);
    for (int i = 0; i < vertical_blocks; i++)
    {
        src_ptr[i] = src.data() + i * a_block_size * blocks_per_row;
    }
    for (int r = 0; r < rows; r += vertical_blocks)
    {
        for (int c = 0; c < blocks_per_row; c++)
        {
            for (int i = 0; i < vertical_blocks; i++)
            {
                memcpy(dst_ptr, src_ptr[i], a_block_size);
                dst_ptr += a_block_size;
                src_ptr[i] += a_block_size;
            }
        }
        for (int i = 0; i < vertical_blocks; i++)
        {
            src_ptr[i] += (vertical_blocks - 1) * a_block_size * blocks_per_row;
            // if (src_ptr[i] + a_block_size * blocks_per_row > src.end())
            // {
            //     src_ptr[i] = src.data(); // useless padding
            // }
        }
    }
}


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
        ("ENABLE_RMS_NORMALIZATION", po::value<int>()->default_value(-1), "Enable normalization flag, 0 or 1");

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

    po::store(po::command_line_parser(argc, argv).options(desc).positional(p).run(), vm);
    po::notify(vm);


    // load the two binary file into buffer


    std::string lm_head_weights_quantized = "lm_head_q8nx.bin";




    size_t lm_head_weights_quantized_size = get_file_size(lm_head_weights_quantized);


    std::cout << "Quantized file size: " << lm_head_weights_quantized_size << " bytes" << std::endl;

    if (lm_head_weights_quantized_size == 0) {
        std::cerr << "Error: Invalid file size(s)" << std::endl;
        return 1;
    }

    void* lm_head_weights_quantized_buf = malloc(lm_head_weights_quantized_size);

    if ( !lm_head_weights_quantized_buf) {
        std::cerr << "Error: Memory allocation failed" << std::endl;

        free(lm_head_weights_quantized_buf);
        return 1;
    }

    // load
    {

        std::ifstream file2(lm_head_weights_quantized, std::ios::binary);
        if (!file2.is_open()) {
            std::cerr << "Error: Cannot open " << lm_head_weights_quantized << std::endl;
            free(lm_head_weights_quantized_buf);
            return 1;
        }
        file2.read(static_cast<char*>(lm_head_weights_quantized_buf), lm_head_weights_quantized_size);
        file2.close();
    }
    
    std::cout << "Files loaded successfully" << std::endl;

    const int row_block_size = vm["row_block_size"].as<int>();
    const int col_block_size = vm["col_block_size"].as<int>();
    const int row_parallel_size = vm["row_parallel_size"].as<int>();
    const int Q80_group_size =32;

    const int hidden_size = vm["Vector_In_Size"].as<int>(); 


    const int d_out_size = vm["Vector_Out_Size"].as<int>();

    assert(hidden_size>0 && hidden_size % col_block_size == 0 );

    std::cout << "Hidden size: " << hidden_size << std::endl;
    std::cout << "D out size: " << d_out_size << std::endl;
    std::cout << "Row block size: " << row_block_size << std::endl;
    std::cout << "Col block size: " << col_block_size << std::endl;
    std::cout << "Row parallel size: " << row_parallel_size << std::endl;
    
    auto num_of_row_blocks =  d_out_size / row_block_size;
    auto num_of_col_blocks = hidden_size / col_block_size;
    void* quant_ptr = lm_head_weights_quantized_buf;

    bool FUSE_RMS_NORM= vm["ENABLE_RMS_NORMALIZATION"].as<int>() == 1;
    std::cout << "Num of row blocks: " << num_of_row_blocks << std::endl;
    std::cout << "Num of col blocks: " << num_of_col_blocks << std::endl;

    std::cout << "ENABLE_RMS_NORMALIZATION: "<< vm["ENABLE_RMS_NORMALIZATION"].as<int>() << std::endl;


    



    std::cout << "Dequantizing one block for reference computation..." << std::endl;
    // dequant only one block 
    std::vector<std::bfloat16_t> dequant_one_block;
    dequant_qx8n_to_bf16(quant_ptr,
        d_out_size/row_block_size,
        num_of_col_blocks,
        row_block_size, col_block_size,
        row_parallel_size, Q80_group_size,
        dequant_one_block
    );
        



    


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

    // app_0.instr_seq->from_file("build/insts/MVM_q80.txt");
    // app_0.instr_seq->interpret();
    // buffer<float> seq_0 = app_0.instr_seq->dump().cast_to<float>();
    bool is_weight_block_reordered_to_4_block_col_stride = true;

    std::cout << "Generating instruction sequence..." << std::endl;
    generateLMheadQ80<std::bfloat16_t, int8_t>(
        *app_0.instr_seq,
        d_out_size,
        hidden_size,
        row_block_size,
        col_block_size,
        is_weight_block_reordered_to_4_block_col_stride,
        0,1,2,
        FUSE_RMS_NORM        

    );
    //app_0.instr_seq->interpret();
    std::cout << "Instruction sequence loaded and interpreted." << std::endl;
    buffer<int8_t> data_buffer_npu = app_0.create_bo_buffer<int8_t>(
         lm_head_weights_quantized_size , 3
    );

    int npu_vec_in_size = hidden_size;
    if(FUSE_RMS_NORM){
        npu_vec_in_size = hidden_size *2; // input vector + rms norm weights
    }

    buffer<std::bfloat16_t> vec_in_buffer_npu = app_0.create_bo_buffer<std::bfloat16_t>(
        npu_vec_in_size, 4
    );
    buffer<std::bfloat16_t> vec_out_buffer_npu = app_0.create_bo_buffer<std::bfloat16_t>(
        d_out_size, 5
    );

    if(is_weight_block_reordered_to_4_block_col_stride){
        
        std::vector<uint8_t> lm_head_weights_quantized_vec(lm_head_weights_quantized_size);
        memcpy(lm_head_weights_quantized_vec.data(), lm_head_weights_quantized_buf, lm_head_weights_quantized_size );
        reorder_cpy_q80(
            (uint8_t*)data_buffer_npu.data(), 
            lm_head_weights_quantized_vec,
            hidden_size,
            4,
            row_block_size,
            col_block_size
        );


    }else{
        memcpy(data_buffer_npu.data(), lm_head_weights_quantized_buf, sizeof(int8_t) *lm_head_weights_quantized_size );
    }

    std::cout << "Randomly initializing input vector..." << std::endl;

    float min_val = -5.0f;
    float max_val = 5.0f;

    for ( int i = 0; i < npu_vec_in_size; i++ ) {
        float val = ((float) rand() / RAND_MAX) * (max_val - min_val) + min_val;
        vec_in_buffer_npu[i] = std::bfloat16_t(val);
    }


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



    std::vector<std::bfloat16_t>  vec_out_reference(d_out_size, 0);

    if(FUSE_RMS_NORM){
        std::bfloat16_t* vec_in_ptr = vec_in_buffer_npu.data();
        std::bfloat16_t* rms_norm_weights_ptr = vec_in_buffer_npu.data() + hidden_size;

        // 1. Calculate the sum of squares (upcast to float for precision)
        float sum_sq = 0.0f;
        for (size_t i = 0; i < hidden_size; ++i) {
            float val = static_cast<float>(vec_in_ptr[i]);
            sum_sq += val * val;
        }

        // 2. Calculate the inverse RMS
        // Epsilon prevents division by zero. 1e-5 or 1e-6 are common defaults.
        const float epsilon = 1e-6f; 
        float mean_sq = sum_sq / static_cast<float>(hidden_size);
        float inv_rms = 1.0f / std::sqrt(mean_sq + epsilon);

        // 3. Apply normalization and scale by weights, then write back
        for (size_t i = 0; i < hidden_size; ++i) {
            float val = static_cast<float>(vec_in_ptr[i]);
            float weight = static_cast<float>(rms_norm_weights_ptr[i]);
            
            // Normalize and scale
            float normalized_val = (val * inv_rms) * weight;
            
            // Cast back to bfloat16_t (in-place modification)
            vec_in_ptr[i] = static_cast<std::bfloat16_t>(normalized_val); 
        }
    }
    mvm(
        dequant_one_block.data(), vec_in_buffer_npu.data(),
        d_out_size, hidden_size,
        vec_out_reference.data()
    );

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

