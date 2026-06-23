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
#include "typedef.hpp"
#include "npu_utils.hpp"
#include "vm_args.hpp"
#include "utils.hpp"
#include "experimental/xrt_kernel.h"
#include "experimental/xrt_queue.h"
#include <iomanip>
#include "error_measure.hpp"
#include <bit>          // std::bit_cast (C++20+)
#include <cstdint>
#include "debug_utils.hpp"

#include "typedef.hpp"
#include "npu_utils.hpp"
#include "vm_args.hpp"
#include "utils.hpp"
#include "q4MXFP4.h"
#include "safe_tensors_util.hpp"
#include "MXFP4MVMRuntimeSequence.hpp"



// MVM: y = A * x
// A: row-major matrix of size [rows x cols]
// x: vector of size [cols]
// y: output vector of size [rows]
void mvm_bf16_rowmajor(
    const std::bfloat16_t* A,
    const std::bfloat16_t* x,
    std::bfloat16_t* y,
    std::size_t rows,
    std::size_t cols)
{
    for (std::size_t i = 0; i < rows; ++i) {
        float acc = 0.0f; // accumulate in float for precision
        for (std::size_t j = 0; j < cols; ++j) {
            acc += static_cast<float>(A[i * cols + j]) *
                   static_cast<float>(x[j]);
        }
        y[i] = static_cast<std::bfloat16_t>(acc);
    }
}


/**
 * @brief Reorders a block of data from a strided column-major to a compact row-major layout, in-place.
 *
 * @param data A pointer to the data buffer. It contains the input in column-major
 * and will be overwritten with the output in row-major. The buffer must be large
 * enough to hold the initial strided data.
 * @param rows The number of rows in the logical data block.
 * @param cols The number of columns in the logical data block.
 * @param stride The stride used in the column-major layout. This is the number of
 * elements to jump in memory to get from the start of one column to the next.
 */
void reorder_col_to_row_major(
    std::bfloat16_t* data,
    int rows,
    int cols,
    int stride)
{
    // A true in-place reorder from strided-column-major to compact-row-major is complex
    // and can be inefficient. A common and clear approach is to use a temporary buffer.
    std::vector<std::bfloat16_t> temp_buffer(rows * cols);

    // Iterate through each element of the logical matrix using row (r) and column (c) indices.
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            // --- Index Calculation ---
            // In the source (column-major) layout, elements of a column are contiguous.
            // To find element (r, c), we first skip `c` full columns (c * stride)
            // and then move `r` elements down into that column.
            // The dequantize routine writes data in blocks of `stride` rows per
            // block (r_block). Within each r_block it iterates all columns in
            // groups, writing `stride` elements per column per pass. The
            // corresponding linear index for element (r,c) in that packing is:
            //   source_index = stride * (r_block * cols + c) + (r % stride)
            // where r_block = r / stride.
            int r_block = r / stride;
            int r_in_block = r % stride;
            size_t source_index = (size_t)stride * ((size_t)r_block * (size_t)cols + (size_t)c) + (size_t)r_in_block;

            // In the destination (row-major) layout, elements of a row are contiguous.
            // To find element (r, c), we first skip `r` full rows (r * cols)
            // and then move `c` elements across that row.
            int dest_index = r * cols + c;

            // --- Data Transfer ---
            // Copy the element from its original position in the source data
            // to its new row-major position in our temporary buffer.
            temp_buffer[dest_index] = data[source_index];
        }
    }

    // --- Final Copy ---
    // Copy the correctly ordered data from the temporary buffer back into the original buffer.
    // The original buffer is now in a compact row-major layout.
    std::copy(temp_buffer.begin(), temp_buffer.end(), data);
}




void dequant_and_reoder_mxfp4(int num_expert,
                                int num_block_rows,  int num_block_cols,
                              q4nx_MXPF4_block_t* mxfp_q4nx_data_ptr,
                              uint8_t ** ref_ptr_row_major,
                              std::vector<std::bfloat16_t>& mxfp_q4nx_data_ptr_block_q4nx_order,
                              std::vector<std::bfloat16_t>& mxfp_q4nx_data_ptr_row_major){

    const size_t block_rows = Q4NX_MXPF4_ROW_PER_BLOCK;
    const size_t block_cols = Q4NX_MXPF4_COL_PER_BLOCK;

    const size_t block_size_dequanted = block_rows * block_cols; // number of blocks in one expert
    const size_t blocks_per_expert = (size_t)num_block_rows * (size_t)num_block_cols;
    const int rows_total = num_block_rows * Q4NX_MXPF4_ROW_PER_BLOCK;
    const int cols_total = num_block_cols * Q4NX_MXPF4_COL_PER_BLOCK;    
 // Process each expert, row block, and column block
    // Input: column-major block order with stride=4
    // Output: row-major block order
    for (int exp = 0; exp < num_expert; ++exp) {
        for (int row_blk = 0; row_blk < num_block_rows; row_blk += 4) {
            for (int col_idx = 0; col_idx < num_block_cols; ++col_idx) {
                for (int k = 0; k < 4; ++k) {  // 4-block stride
                    int row_idx = row_blk + k;

                    // ---- Row-major output index ----
                    size_t block_index_out = exp * blocks_per_expert * block_size_dequanted
                                        + row_idx * num_block_cols * block_size_dequanted
                                        + col_idx * block_size_dequanted;
                    std::bfloat16_t* data_ptr = mxfp_q4nx_data_ptr_block_q4nx_order.data() + block_index_out;

                    // ---- Dequantize one block ----
                    dequantize_row_mxfp4(mxfp_q4nx_data_ptr, data_ptr);

                    // ---- Advance input pointer (column-major, 4 stride) ----
                    mxfp_q4nx_data_ptr++;
                }
            }
        }
    }


    {
        //note: although the data in each block is in row-major column, but the data is still in
        //[expert, row_block, col_block, Q4NX_MXPF4_ROW_PER_BLOCK,Q4NX_MXPF4_COL_PER_BLOCK ]

        // Now, do a reorder to be in row major of shape
        // [expert, row_block*Q4NX_MXPF4_ROW_PER_BLOCK, col_block*Q4NX_MXPF4_COL_PER_BLOCK]
        // Compose the compact per-block row-major tiles into one big matrix per expert.


        std::vector<std::bfloat16_t> data_block_q4nx_order_temp( (size_t)num_expert * (size_t)rows_total * (size_t)cols_total);
        memcpy(data_block_q4nx_order_temp.data(), mxfp_q4nx_data_ptr_block_q4nx_order.data(), sizeof(std::bfloat16_t) * mxfp_q4nx_data_ptr_block_q4nx_order.size());
        for (int exp = 0; exp < num_expert; ++exp) {
            for (int rb = 0; rb < num_block_rows; ++rb) {
                for (int cb = 0; cb < num_block_cols; ++cb) {
                    // pointer to start of block in data_block_q4nx_order_temp
                    size_t block_index = (size_t)exp * blocks_per_expert * block_size_dequanted
                                    + (size_t)rb * (size_t)num_block_cols * block_size_dequanted
                                    + (size_t)cb * block_size_dequanted;
                    std::bfloat16_t *block_ptr = data_block_q4nx_order_temp.data() + block_index;

                    // Reorder the block from strided column-major to compact row-major
                    reorder_col_to_row_major(block_ptr, block_rows, block_cols, Q4NX_MXPF4_COL_STRIDER);

                    // copy block into final matrix
                    for (int r = 0; r < Q4NX_MXPF4_ROW_PER_BLOCK; ++r) {
                        int dest_row = rb * Q4NX_MXPF4_ROW_PER_BLOCK + r;
                        for (int c = 0; c < Q4NX_MXPF4_COL_PER_BLOCK; ++c) {
                            size_t dest_index = (size_t)exp * (size_t)rows_total * (size_t)cols_total
                                            + (size_t)dest_row * (size_t)cols_total
                                            + (size_t)cb * (size_t)Q4NX_MXPF4_COL_PER_BLOCK
                                            + (size_t)c;

                            size_t src_index = (size_t)r * (size_t)Q4NX_MXPF4_COL_PER_BLOCK + (size_t)c;
                            mxfp_q4nx_data_ptr_row_major[dest_index] = block_ptr[src_index];
                        }
                    }
                }
            }
        }
        // // compare the errors
        // print_error_metrics(
        //     mxfp_q4nx_data_ptr_row_major.data(),
        //     reinterpret_cast<std::bfloat16_t *>(ref_ptr_row_major[0]),
        //     num_expert,
        //     2880,
        //     2880,
        //     rows_total,
        //     cols_total
        // );

    }
}





// // #if !defined(SAFETENSORS_CPP_NO_IMPLEMENTATION)
// // #define SAFETENSORS_CPP_IMPLEMENTATION
// // #endif
// // #include "safetensors.hh"

// #include "safe_tensors_util.hpp"
namespace po = boost::program_options;

int round_up_to_multiple(int x, int multiple)
{
    return ((x + multiple - 1) / multiple) * multiple;
}


#include <fstream>
#include <vector>
#include <string>


int main(int argc, const char *argv[])
{

    // Fix the seed to ensure reproducibility in CI.
    srand(0);
    
    std::string q4nx_weight_filename = "gpt-oss-20b.safetensors";
    safetensors::safetensors_t   q4nx_weight_st;
    std::map<std::string, int> q4nx_weight_name_to_tensor_idx;    
    const uint8_t *  q4nx_weight_ptr;
    {
        if(!load_saftensor_file(q4nx_weight_filename, &q4nx_weight_st, true)){
            return -1;
        }
        q4nx_weight_ptr = q4nx_weight_st.mmaped ?  q4nx_weight_st.databuffer_addr  : q4nx_weight_st.storage.data();
        q4nx_weight_name_to_tensor_idx = name_to_tensor_index(q4nx_weight_st);
    }

    // now, load the reference version from file
    std::string q4nx_reference_filename = "model-q4nx-dequant-ref.safetensors";
    safetensors::safetensors_t   q4nx_reference_st;
    std::map<std::string, int> q4nx_reference_name_to_tensor_idx;
    const uint8_t *  q4nx_reference_ptr;
    {
        if(!load_saftensor_file(q4nx_reference_filename, &q4nx_reference_st, true)){
            return -1;
        }
        q4nx_reference_ptr = q4nx_reference_st.mmaped ?  q4nx_reference_st.databuffer_addr  : q4nx_reference_st.storage.data();
        q4nx_reference_name_to_tensor_idx = name_to_tensor_index(q4nx_reference_st);
    }



    //Testing 
    safetensors::tensor_t mlp_down_proj_weights[24];
    uint8_t *mlp_down_proj_weights_ptr[24];

    q4nx_weight_st.tensors.at(q4nx_weight_name_to_tensor_idx["model.layers.0.ffn_down_exps.weightreordered"], &mlp_down_proj_weights[0]);
    mlp_down_proj_weights_ptr[0] = reinterpret_cast<uint8_t *>(get_tensor_data_ptr(q4nx_weight_ptr, mlp_down_proj_weights[0]));
    
    safetensors::tensor_t mlp_up_proj_weights[24];
    uint8_t* mlp_up_proj_weights_ptr[24];
    q4nx_weight_st.tensors.at(q4nx_weight_name_to_tensor_idx["model.layers.0.ffn_up_exps.weightreordered"], &mlp_up_proj_weights[0]);
    mlp_up_proj_weights_ptr[0] = reinterpret_cast<uint8_t *>(get_tensor_data_ptr(q4nx_weight_ptr, mlp_up_proj_weights[0]));

    safetensors::tensor_t mlp_gate_proj_weights[24];
    uint8_t* mlp_gate_proj_weights_ptr[24];
    q4nx_weight_st.tensors.at(q4nx_weight_name_to_tensor_idx["model.layers.0.ffn_gate_exps.weightreordered"], &mlp_gate_proj_weights[0]);
    mlp_gate_proj_weights_ptr[0] = reinterpret_cast<uint8_t *>(get_tensor_data_ptr(q4nx_weight_ptr, mlp_gate_proj_weights[0]));

    /// load the reference
    safetensors::tensor_t mlp_down_proj_ref[24];
    uint8_t *mlp_down_proj_ref_ptr[24];
    q4nx_reference_st.tensors.at( q4nx_reference_name_to_tensor_idx["model.layers.0.mlp.experts.down_proj"], (&mlp_down_proj_ref[0]));
    mlp_down_proj_ref_ptr[0] = reinterpret_cast<uint8_t *>(get_tensor_data_ptr(q4nx_reference_ptr, mlp_down_proj_ref[0]));

    safetensors::tensor_t mlp_up_proj_ref[24];
    uint8_t *mlp_up_proj_ref_ptr[24];
    q4nx_reference_st.tensors.at( q4nx_reference_name_to_tensor_idx["model.layers.0.mlp.experts.up_proj"], (&mlp_up_proj_ref[0]));
    mlp_up_proj_ref_ptr[0] = reinterpret_cast<uint8_t *>(get_tensor_data_ptr(q4nx_reference_ptr, mlp_up_proj_ref[0]));

    safetensors::tensor_t mlp_gate_proj_ref[24];
    uint8_t *mlp_gate_proj_ref_ptr[24];
    q4nx_reference_st.tensors.at( q4nx_reference_name_to_tensor_idx["model.layers.0.mlp.experts.gate_proj"], (&mlp_gate_proj_ref[0]));
    mlp_gate_proj_ref_ptr[0] = reinterpret_cast<uint8_t *>(get_tensor_data_ptr(q4nx_reference_ptr, mlp_gate_proj_ref[0]));

    //NOTE: for now
    int num_expert = 32;// mlp_down_proj_weights->shape[0];
    int num_block_rows = 92;// mlp_down_proj_weights->shape[1];
    int num_block_cols = 12;//mlp_down_proj_weights->shape[2];

    

    q4nx_MXPF4_block_t * mxfp4_mlp_down_proj_0_ptr = reinterpret_cast<q4nx_MXPF4_block_t *>(mlp_down_proj_weights_ptr[0]);
    q4nx_MXPF4_block_t * mxfp4_mlp_up_proj_0_ptr = reinterpret_cast<q4nx_MXPF4_block_t *>(mlp_up_proj_weights_ptr[0]);
    q4nx_MXPF4_block_t * mxfp4_mlp_gate_proj_0_ptr = reinterpret_cast<q4nx_MXPF4_block_t *>(mlp_gate_proj_weights_ptr[0]);

    const size_t block_size_dequanted = Q4NX_MXPF4_ROW_PER_BLOCK * Q4NX_MXPF4_COL_PER_BLOCK; // number of blocks in one expert

    const size_t q4nx_MXPF4_block_byte_size = sizeof(q4nx_MXPF4_block_t);
    std::cout << "q4nx_MXPF4_block_byte_size: " << q4nx_MXPF4_block_byte_size << std::endl;
    const int dequant_rows_total = num_block_rows * Q4NX_MXPF4_ROW_PER_BLOCK;
    const int dequant_cols_total = num_block_cols * Q4NX_MXPF4_COL_PER_BLOCK; 
    
    // store the dequant data, but blocks in row-major block order with q4nx format
    std::vector<std::bfloat16_t> mlp_down_proj_0_data_block_q4nx_order((size_t)num_expert * (size_t)dequant_rows_total * (size_t)dequant_cols_total  );
    std::vector<std::bfloat16_t> mlp_up_proj_0_data_block_q4nx_order((size_t)num_expert * (size_t)dequant_rows_total * (size_t)dequant_cols_total  );
    std::vector<std::bfloat16_t> mlp_gate_proj_0_data_block_q4nx_order((size_t)num_expert * (size_t)dequant_rows_total * (size_t)dequant_cols_total );
    // store the dequant data, data is now in true row-major order, no blocks
    std::vector<std::bfloat16_t> mlp_down_proj_0_reordered_all((size_t)num_expert * dequant_rows_total * (size_t)dequant_cols_total);
    std::vector<std::bfloat16_t> mlp_up_proj_0_reordered_all((size_t)num_expert * dequant_rows_total * (size_t)dequant_cols_total);
    std::vector<std::bfloat16_t> mlp_gate_proj_0_reordered_all((size_t)num_expert * dequant_rows_total * (size_t)dequant_cols_total);


    dequant_and_reoder_mxfp4(
        num_expert,
        num_block_rows,
        num_block_cols,
        mxfp4_mlp_down_proj_0_ptr,
        mlp_down_proj_ref_ptr,
        mlp_down_proj_0_data_block_q4nx_order,
        mlp_down_proj_0_reordered_all
    );

    dequant_and_reoder_mxfp4(
        num_expert,
        num_block_rows,
        num_block_cols,
        mxfp4_mlp_up_proj_0_ptr,
        mlp_up_proj_ref_ptr,
        mlp_up_proj_0_data_block_q4nx_order,
        mlp_up_proj_0_reordered_all
    );
    dequant_and_reoder_mxfp4(
        num_expert,
        num_block_rows,
        num_block_cols,
        mxfp4_mlp_gate_proj_0_ptr,
        mlp_gate_proj_ref_ptr,
        mlp_gate_proj_0_data_block_q4nx_order,
        mlp_gate_proj_0_reordered_all
    );
    npu_manager npu_instance(npu_device::device_npu2);
    // now, do something related to npu to test the dequant engine
    std::string xclbin_name = "build/xclbins/vec_scalar_add.xclbin";
    npu_app_desc accel_desc_0;
    accel_desc_0.xclbin_name = xclbin_name;
    accel_desc_0.app_name = "vec_scalar_add";
    npu_app app_0 = npu_instance.create_app(accel_desc_0);
    

    int MXFP4_matrix_byte_per_expert = num_block_rows * num_block_cols* q4nx_MXPF4_block_byte_size ;
    int dequant_matrix_byte_per_expert = dequant_rows_total*dequant_cols_total;

    std::vector<int> shim_index={2,3,4,5}; // NOTE: need to align with python code
    std::vector<int> shim_mat_control_packet_ids={25,27,29,31};
    std::vector<int> shim_mat_control_bd_ids={1,1,1,1};
    std::vector<int> shim_mat_MM2s_port_ids={0,0,0,0};

    //This specify which expert to fetch for each column, need to align with the python code
    //len of this vector -> num of cols we use, since each column process the MV of one expert
    std::vector<int> experts_to_fetch_per_col={30,2,4,6}; 

    
    size_t vec_size = num_block_cols * Q4NX_MXPF4_COL_PER_BLOCK; //Equivalent of mat_col_size
    size_t mat_row_size_per_expert =num_block_rows*Q4NX_MXPF4_ROW_PER_BLOCK;  // num_block_rows * Q4NX_MXPF4_ROW_PER_BLOCK;

    std::cout << "vec_size" << vec_size << std::endl;
    std::cout << "mat_row_size_per_expert" << mat_row_size_per_expert << std::endl;

    assert(num_block_rows % 4 == 0);
    buffer<uint8_t> scalar_data_in = app_0.create_bo_buffer<uint8_t>( 
        
        3* num_expert * (num_block_rows * num_block_cols)* q4nx_MXPF4_block_byte_size, 3);
        // multiply 3 is for down, up, gate
    buffer<std::bfloat16_t> vec_in = app_0.create_bo_buffer<std::bfloat16_t>( vec_size, 4); 

    buffer<std::bfloat16_t> data_out = app_0.create_bo_buffer<std::bfloat16_t>(experts_to_fetch_per_col.size()* mat_row_size_per_expert , 5);
    buffer<std::bfloat16_t> data_out_ref(experts_to_fetch_per_col.size()* mat_row_size_per_expert);



    generate_mxfp4_mvm_runtime_sequence<uint8_t, std::bfloat16_t, std::bfloat16_t>(
        *app_0.instr_seq,
        vec_in.size(),
        mat_row_size_per_expert,
        shim_index,
        shim_mat_control_packet_ids,
        shim_mat_control_bd_ids,
        shim_mat_MM2s_port_ids
    );
    

    std::cout << "MXFP4_matrix_byte_per_expert: " << MXFP4_matrix_byte_per_expert << std::endl;
    // load Matrix data
    memcpy(scalar_data_in.data(), mlp_gate_proj_weights_ptr[0], num_expert* MXFP4_matrix_byte_per_expert);
    memcpy(scalar_data_in.data() + num_expert* MXFP4_matrix_byte_per_expert, mlp_up_proj_weights_ptr[0], num_expert* MXFP4_matrix_byte_per_expert);
    memcpy(scalar_data_in.data() + 2*num_expert* MXFP4_matrix_byte_per_expert, mlp_down_proj_weights_ptr[0], num_expert* MXFP4_matrix_byte_per_expert);

    for(int i = 0; i < vec_size; i++ ){
        vec_in[i] = static_cast<std::bfloat16_t>(utils::getRand(-5, 5)); //for now, just set to 1.0
    }

    for(int i = 0; i < experts_to_fetch_per_col.size(); i++){
        assert(experts_to_fetch_per_col[i] < num_expert);

        int expert_index_to_fetch = experts_to_fetch_per_col[i];

        mvm_bf16_rowmajor(
            mlp_down_proj_0_reordered_all.data() + expert_index_to_fetch * dequant_matrix_byte_per_expert,
            vec_in.data(),
            data_out_ref.data() + i* mat_row_size_per_expert, // the output
            mat_row_size_per_expert, vec_size
        );


    }



    time_utils::time_with_unit npu_time = {0.0, "us"};
    npu_time.first = 0;


    scalar_data_in.sync_to_device();
    vec_in.sync_to_device();
    auto start = std::chrono::high_resolution_clock::now();
    app_0(scalar_data_in, vec_in, data_out);
    auto end = std::chrono::high_resolution_clock::now();
    npu_time.first +=std::chrono::duration_cast<std::chrono::microseconds>(end - start).count();
    data_out.sync_from_device();


    MSG_BOX_LINE(60, "NPU time with runlist: " << npu_time.first << " us");


    print_error_metrics(
        data_out.data(),
        data_out_ref.data(),
        1,
    experts_to_fetch_per_col.size()*mat_row_size_per_expert,1,
    experts_to_fetch_per_col.size()*mat_row_size_per_expert, 1
    );



    
    return 0;   
}
