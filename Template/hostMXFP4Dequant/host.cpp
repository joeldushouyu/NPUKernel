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

#include "safe_tensors_util.hpp"
#include "gptossParam.hpp"
#include "Mxfp4GptossDequant.hpp"
namespace po = boost::program_options;

int round_up_to_multiple(int x, int multiple)
{
    return ((x + multiple - 1) / multiple) * multiple;
}


#include <fstream>
#include <vector>
#include <string>




// Copy n×k matrix (row-major) into padded buffer of n_padded×k_padded
// input:  in_mat  [n × k]
// output: out_mat [n_padded × k_padded]
void pad_matrix(
    const std::bfloat16_t* in_mat,
    std::bfloat16_t* out_mat,
    size_t n, size_t k,
    size_t n_padded, size_t k_padded)
{
    // Zero-fill the whole output buffer
    std::memset(out_mat, 0, n_padded * k_padded * sizeof(std::bfloat16_t));

    // Copy row by row
    for (size_t i = 0; i < n; i++) {
        std::memcpy(
            out_mat + i * k_padded,   // destination start of row
            in_mat  + i * k,          // source start of row
            k * sizeof(std::bfloat16_t)
        );
    }
}




/**
 * @brief Reorders a row-major matrix into a tiled layout.
 *
 * The matrix is divided into tiles of size TILE_ROWS x TILE_COLS. The tiles
 * themselves are arranged in a row-major order. However, the data *within*
 * each tile is stored in a column-major order.
 * E.g., a 128x512 matrix with 64x256 tiles becomes a 2x2 grid of tiles.
 * The final memory layout will be:
 * [Tile(0,0)_col_major, Tile(0,1)_col_major, Tile(1,0)_col_major, Tile(1,1)_col_major]
 *
 * @param data A pointer to the matrix data to be reordered in-place.
 * @param n The total number of rows in the matrix.
 * @param k The total number of columns in the matrix.
 */
void reorder_to_tiled_64x256_col_major_tile(std::bfloat16_t* data, std::size_t n, std::size_t k) {
    constexpr std::size_t TILE_ROWS = 64;
    constexpr std::size_t TILE_COLS = 256;

    // Ensure matrix dimensions are compatible with the tile size
    assert(n % TILE_ROWS == 0 && "Matrix rows must be a multiple of 64");
    assert(k % TILE_COLS == 0 && "Matrix columns must be a multiple of 256");
    assert(data != nullptr && "Input data pointer cannot be null");

    // Use std::vector for safer, automatic memory management.
    std::vector<std::bfloat16_t> tiled_data(n * k);
    
    // Pointer to the current writing position in the temporary buffer
    std::bfloat16_t* dest_ptr = tiled_data.data();

    const std::size_t num_tile_rows = n / TILE_ROWS;
    const std::size_t num_tile_cols = k / TILE_COLS;

    // Iterate through each tile in row-major order
    for (std::size_t tile_r = 0; tile_r < num_tile_rows; ++tile_r) {
        for (std::size_t tile_c = 0; tile_c < num_tile_cols; ++tile_c) {
            
            // --- MODIFIED SECTION ---
            // Copy the data for the current tile in column-major order.
            // To do this, we iterate through the columns of the source tile first,
            // and then through the rows.
            for (std::size_t inner_c = 0; inner_c < TILE_COLS; ++inner_c) {
                for (std::size_t inner_r = 0; inner_r < TILE_ROWS; ++inner_r) {
                    // Calculate the source row and column in the original matrix
                    const std::size_t src_global_row = tile_r * TILE_ROWS + inner_r;
                    const std::size_t src_global_col = tile_c * TILE_COLS + inner_c;

                    // Get the value from the source (row-major) matrix
                    const std::bfloat16_t& src_val = data[src_global_row * k + src_global_col];

                    // Write the value to the destination. Since we iterate column by
                    // column, the data is laid out in a column-major format in the
                    // destination buffer for this tile.
                    *dest_ptr = src_val;
                    dest_ptr++;
                }
            }
        }
    }

    // Copy the reordered data from the temporary buffer back to the original memory
    std::memcpy(data, tiled_data.data(), n * k * sizeof(std::bfloat16_t));
}



void reorder_to_tiled_64x128_col_major_tile(std::bfloat16_t* data, std::size_t n, std::size_t k) {
    constexpr std::size_t TILE_ROWS = 64;
    constexpr std::size_t TILE_COLS = 128;

    // Ensure matrix dimensions are compatible with the tile size
    assert(n % TILE_ROWS == 0 && "Matrix rows must be a multiple of 64");
    assert(k % TILE_COLS == 0 && "Matrix columns must be a multiple of 256");
    assert(data != nullptr && "Input data pointer cannot be null");

    // Use std::vector for safer, automatic memory management.
    std::vector<std::bfloat16_t> tiled_data(n * k);
    
    // Pointer to the current writing position in the temporary buffer
    std::bfloat16_t* dest_ptr = tiled_data.data();

    const std::size_t num_tile_rows = n / TILE_ROWS;
    const std::size_t num_tile_cols = k / TILE_COLS;

    // Iterate through each tile in row-major order
    for (std::size_t tile_r = 0; tile_r < num_tile_rows; ++tile_r) {
        for (std::size_t tile_c = 0; tile_c < num_tile_cols; ++tile_c) {
            
            // --- MODIFIED SECTION ---
            // Copy the data for the current tile in column-major order.
            // To do this, we iterate through the columns of the source tile first,
            // and then through the rows.
            for (std::size_t inner_c = 0; inner_c < TILE_COLS; ++inner_c) {
                for (std::size_t inner_r = 0; inner_r < TILE_ROWS; ++inner_r) {
                    // Calculate the source row and column in the original matrix
                    const std::size_t src_global_row = tile_r * TILE_ROWS + inner_r;
                    const std::size_t src_global_col = tile_c * TILE_COLS + inner_c;

                    // Get the value from the source (row-major) matrix
                    const std::bfloat16_t& src_val = data[src_global_row * k + src_global_col];

                    // Write the value to the destination. Since we iterate column by
                    // column, the data is laid out in a column-major format in the
                    // destination buffer for this tile.
                    *dest_ptr = src_val;
                    dest_ptr++;
                }
            }
        }
    }

    // Copy the reordered data from the temporary buffer back to the original memory
    std::memcpy(data, tiled_data.data(), n * k * sizeof(std::bfloat16_t));
}


// ==========================================================================
// 1. HELPER: Reorders a SINGLE 64x128 column-major block
// ==========================================================================
void reorder_single_64x128_block(std::bfloat16_t* block_data) {
    constexpr std::size_t N_BLOCK = 64;
    constexpr std::size_t K_BLOCK = 128;
    constexpr std::size_t SUB_BLOCK_SIZE = 8;

    // Create a temporary buffer for the reordered data of this block
    std::vector<std::bfloat16_t> reordered_data(N_BLOCK * K_BLOCK);
    std::bfloat16_t* dest_ptr = reordered_data.data();

    // The reordering logic for one block (same as before)
    for (std::size_t i = 0; i < N_BLOCK / SUB_BLOCK_SIZE; ++i) {
        for (std::size_t l = 0; l < K_BLOCK; ++l) {
            for (std::size_t j = 0; j < SUB_BLOCK_SIZE; ++j) {
                // Read from the input block_data, write to the temp buffer
                *dest_ptr = block_data[i * SUB_BLOCK_SIZE + j + l * N_BLOCK];
                dest_ptr++;
            }
        }
    }

    // Copy the reordered data from the temp buffer back to the original block's memory
    std::memcpy(block_data, reordered_data.data(), N_BLOCK * K_BLOCK * sizeof(std::bfloat16_t));
}


// ==========================================================================
// 2. MAIN FUNCTION: Iterates over all 64x128 blocks in an n x m matrix
// ==========================================================================
void reorder_all_blocks(
    std::bfloat16_t* data,
    const std::size_t n, // Total rows of the large matrix
    const std::size_t m) // Total columns of the large matrix
{
    constexpr std::size_t BLOCK_ROWS = 64;
    constexpr std::size_t BLOCK_COLS = 128;

    // Ensure the total matrix dimensions are multiples of the block dimensions
    assert(n > 0 && m > 0 && "Matrix dimensions must be positive");
    assert(n % BLOCK_ROWS == 0 && "Total rows n must be a multiple of 64");
    assert(m % BLOCK_COLS == 0 && "Total columns m must be a multiple of 128");
    assert(data != nullptr && "Input data pointer cannot be null");

    const std::size_t block_size_in_elements = BLOCK_ROWS * BLOCK_COLS;
    const std::size_t total_blocks = (n * m) / block_size_in_elements;

    // Iterate through each 64x128 block and apply the reordering
    for (std::size_t i = 0; i < total_blocks; ++i) {
        // Calculate the starting address of the current block
        std::bfloat16_t* current_block_ptr = data + i * block_size_in_elements;
        
        // Call the helper to reorder this specific block in-place
        reorder_single_64x128_block(current_block_ptr);
    }
}



// // another reorder
// // the input matrix is 64x128 of pure column major order, 
// // we reorder into small blocks of 8x8, each block is in column major, but blocks are in row major order
// void reorder_64x128_col_major_to_8x8_block_col_major(std::bfloat16_t* data) {
//     constexpr std::size_t N = 64;
//     constexpr std::size_t K = 128;
//     constexpr std::size_t BLOCK_SIZE = 8;

//     // Ensure matrix dimensions are compatible with the block size
//     assert(N > 0 && K > 0 && "Matrix dimensions must be positive");
//     assert(N % BLOCK_SIZE == 0 && "Matrix rows must be a multiple of 8");
//     assert(K % BLOCK_SIZE == 0 && "Matrix columns must be a multiple of 8");
//     assert(data != nullptr && "Input data pointer cannot be null");

//     // Create a temporary buffer to store the reordered data
//     std::vector<std::bfloat16_t> reordered_data(N * K);

//     // Pointer to the current writing position in the temporary buffer
//     std::bfloat16_t* dest_ptr = reordered_data.data();
//     std::bfloat16_t* src_ptr = data;
//     const std::size_t num_block_rows = N / BLOCK_SIZE;
//     const std::size_t num_block_cols = K / BLOCK_SIZE;


//     for(int i = 0; i < N/BLOCK_SIZE; i++){
//         for(int l = 0; l < K; l++){
//             for(int j = 0; j < BLOCK_SIZE; j++){
//                 *dest_ptr =  src_ptr[  i*BLOCK_SIZE + l*N + j ];
//                 dest_ptr++;
//             }

//         }
//     }


//     // Copy the reordered data from the temporary buffer back to the original memory
//     std::memcpy(data, reordered_data.data(), N * K * sizeof(std::bfloat16_t));
// }


// /**
//  * @brief Reorders a row-major matrix into a tiled row-major layout.
//  *
//  * The matrix is divided into tiles of size TILE_ROWS x TILE_COLS. The tiles
//  * are arranged in a row-major order. The data within each tile is also
//  * stored in row-major order.
//  * E.g., a 128x512 matrix with 64x256 tiles becomes a 2x2 grid of tiles.
//  * The final memory layout will be:
//  * [Tile(0,0), Tile(0,1), Tile(1,0), Tile(1,1)]
//  *
//  * @param data A pointer to the matrix data to be reordered in-place.
//  * @param n The total number of rows in the matrix.
//  * @param k The total number of columns in the matrix.
//  */
// void reorder_to_tiled_64x256(std::bfloat16_t* data, std::size_t n, std::size_t k) {
//     constexpr std::size_t TILE_ROWS = 64;
//     constexpr std::size_t TILE_COLS = 256;

//     // Ensure matrix dimensions are compatible with the tile size
//     assert(n % TILE_ROWS == 0 && "Matrix rows must be a multiple of 64");
//     assert(k % TILE_COLS == 0 && "Matrix columns must be a multiple of 256");
//     assert(data != nullptr && "Input data pointer cannot be null");

//     // Create a temporary buffer to store the tiled data
//     std::vector<std::bfloat16_t> tiled_data(n * k);
    
//     // Pointer to the current writing position in the temporary buffer
//     std::bfloat16_t* dest_ptr = tiled_data.data();

//     const std::size_t num_tile_rows = n / TILE_ROWS;
//     const std::size_t num_tile_cols = k / TILE_COLS;

//     // Iterate through each tile in row-major order
//     for (std::size_t tile_r = 0; tile_r < num_tile_rows; ++tile_r) {
//         for (std::size_t tile_c = 0; tile_c < num_tile_cols; ++tile_c) {
//             // Iterate through each row within the current tile
//             for (std::size_t inner_r = 0; inner_r < TILE_ROWS; ++inner_r) {
//                 // Calculate the source row and column in the original matrix
//                 const std::size_t src_global_row = tile_r * TILE_ROWS + inner_r;
//                 const std::size_t src_global_col_start = tile_c * TILE_COLS;

//                 // Find the starting position of the row segment to copy
//                 const std::bfloat16_t* src_ptr = data + (src_global_row * k + src_global_col_start);

//                 // Copy the segment of TILE_COLS elements into the destination buffer
//                 // Using memcpy can be slightly faster for plain-old-data types.
//                 std::memcpy(dest_ptr, src_ptr, TILE_COLS * sizeof(std::bfloat16_t));
                
//                 // Advance the destination pointer
//                 dest_ptr += TILE_COLS;
//             }
//         }
//     }

//     // Copy the reordered data from the temporary buffer back to the original memory
//     std::memcpy(data, tiled_data.data(), tiled_data.size() * sizeof(std::bfloat16_t));
// }


int main(int argc, const char *argv[])
{

    // Fix the seed to ensure reproducibility in CI.
    srand(0);
    

    std::string q4nx_weight_filename = "gpt-oss-20b.safetensors";
    safetensors::safetensors_t   q4nx_weight_st;
    std::map<std::string, int> q4nx_weight_name_to_tensor_idx;    
    const uint8_t *  q4nx_weight_ptr;
    {
        if(!load_saftensor_file(q4nx_weight_filename, &q4nx_weight_st, false)){
            return -1;
        }
        q4nx_weight_ptr = q4nx_weight_st.mmaped ?  q4nx_weight_st.databuffer_addr  : q4nx_weight_st.storage.data();
        q4nx_weight_name_to_tensor_idx = name_to_tensor_index(q4nx_weight_st);
    }

    // now, load the reference version from file
    std::string q4nx_reference_filename = "prefill_data.safetensors";
    safetensors::safetensors_t   q4nx_reference_st;
    std::map<std::string, int> q4nx_reference_name_to_tensor_idx;
    const uint8_t *  q4nx_reference_ptr;
    {
        if(!load_saftensor_file(q4nx_reference_filename, &q4nx_reference_st, false)){
            return -1;
        }
        q4nx_reference_ptr = q4nx_reference_st.mmaped ?  q4nx_reference_st.databuffer_addr  : q4nx_reference_st.storage.data();
        q4nx_reference_name_to_tensor_idx = name_to_tensor_index(q4nx_reference_st);
    }


    std::bfloat16_t* layer_0_gate_ptr;
    std::bfloat16_t* layer_0_up_ptr;
    std::bfloat16_t* layer_0_down_ptr;
    {

        // for now, veriy layer 0 data
        safetensors::tensor_t layer_0_gate_st;
        safetensors::tensor_t layer_0_up_st;
        safetensors::tensor_t layer_0_down_st;
        
        retrieveDataPtr<std::bfloat16_t> (
            "layer_1_gate_weight",
            q4nx_reference_st, q4nx_reference_ptr,
            q4nx_reference_name_to_tensor_idx,
            layer_0_gate_st, &layer_0_gate_ptr
        );

        retrieveDataPtr<std::bfloat16_t>(
            "layer_1_up_weight",
            q4nx_reference_st, q4nx_reference_ptr,
            q4nx_reference_name_to_tensor_idx,
            layer_0_up_st, &layer_0_up_ptr
        );
        retrieveDataPtr<std::bfloat16_t>(
            "lauer_1_down_weight",
            q4nx_reference_st, q4nx_reference_ptr,
            q4nx_reference_name_to_tensor_idx,
            layer_0_down_st, &layer_0_down_ptr
        );
        
    }


    uint8_t* layer_0_mlp_weight_ptr;
    {
        safetensors::tensor_t layer_0_mlp_st;
        retrieveDataPtr<uint8_t>(
            "model.layers.1.ffn_gate_up_down_exps.weight",
            q4nx_weight_st, q4nx_weight_ptr,
            q4nx_weight_name_to_tensor_idx,
            layer_0_mlp_st, &layer_0_mlp_weight_ptr

        );
    }


    constexpr uint32_t mat_size =  GPTOSS_HIDDEN_SIZE * GPTOSS_INTERMEDIATE_SIZE;


    constexpr uint32_t INTERMEDIATE_PADDED_FOUR_Q4NX_ROW_to_64_mul_8 = ((((INTERMEDIATE_PADDED_FOUR_Q4NX_ROW) + ((8*64)-1) ) / (8*64)) *(8* 64));
    constexpr uint32_t D_PADDED_FOUR_Q4NX_ROW_ROW_to_64_mul_8 = ((((D_PADDED_FOUR_Q4NX_ROW) + ((8*64)-1) ) / (8*64)) *(8* 64));
    
    constexpr uint32_t mat_size_gate_up_pad = INTERMEDIATE_PADDED_FOUR_Q4NX_ROW_to_64_mul_8*D_PADDED_Q4NX_COL;
    constexpr uint32_t mat_size_down_pad = D_PADDED_FOUR_Q4NX_ROW_ROW_to_64_mul_8* INTERMEDIATE_PADDED_Q4NX_COL;

    std::vector<std::bfloat16_t> ref_layer_0_mlp_weight_padded( 

        NUM_OF_EXPERT*( 2*mat_size_gate_up_pad 
            +mat_size_down_pad)
    );

    {
        std::bfloat16_t* ref_padded_ptr  = ref_layer_0_mlp_weight_padded.data();

        std::bfloat16_t* cur_ref_gate_ptr = layer_0_gate_ptr;
        std::bfloat16_t* cur_ref_up_ptr = layer_0_up_ptr;
        std::bfloat16_t* cur_ref_down_ptr = layer_0_down_ptr;


        
        for(int i = 0; i <NUM_OF_EXPERT; i++){
            pad_matrix(
                cur_ref_gate_ptr, ref_padded_ptr,
                GPTOSS_INTERMEDIATE_SIZE, GPTOSS_HIDDEN_SIZE,
                INTERMEDIATE_PADDED_FOUR_Q4NX_ROW, D_PADDED_Q4NX_COL
            );
            reorder_to_tiled_64x128_col_major_tile(
                ref_padded_ptr, 
                INTERMEDIATE_PADDED_FOUR_Q4NX_ROW, D_PADDED_Q4NX_COL
            );
            reorder_all_blocks(
                ref_padded_ptr,INTERMEDIATE_PADDED_FOUR_Q4NX_ROW, D_PADDED_Q4NX_COL
            );
            ref_padded_ptr +=mat_size_gate_up_pad;
            cur_ref_gate_ptr += mat_size;

            pad_matrix(
                cur_ref_up_ptr, ref_padded_ptr,
                GPTOSS_INTERMEDIATE_SIZE, GPTOSS_HIDDEN_SIZE,
                INTERMEDIATE_PADDED_FOUR_Q4NX_ROW, D_PADDED_Q4NX_COL
            );
            reorder_to_tiled_64x128_col_major_tile(
                ref_padded_ptr, 
                INTERMEDIATE_PADDED_FOUR_Q4NX_ROW, D_PADDED_Q4NX_COL
            );            
            reorder_all_blocks(
                ref_padded_ptr,INTERMEDIATE_PADDED_FOUR_Q4NX_ROW, D_PADDED_Q4NX_COL
            );          
            ref_padded_ptr+=mat_size_gate_up_pad;
            cur_ref_up_ptr += mat_size;

            pad_matrix(
                cur_ref_down_ptr, ref_padded_ptr,
                GPTOSS_HIDDEN_SIZE, GPTOSS_INTERMEDIATE_SIZE,
                D_PADDED_FOUR_Q4NX_ROW, INTERMEDIATE_PADDED_Q4NX_COL
            );
            reorder_to_tiled_64x128_col_major_tile(
                ref_padded_ptr,
                D_PADDED_FOUR_Q4NX_ROW, INTERMEDIATE_PADDED_Q4NX_COL
            );
            reorder_all_blocks(
                ref_padded_ptr,D_PADDED_FOUR_Q4NX_ROW, INTERMEDIATE_PADDED_Q4NX_COL
            );         
            ref_padded_ptr+= mat_size_down_pad;
            cur_ref_down_ptr += mat_size;

        }

    }
    



    npu_manager npu_instance(npu_device::device_npu2);
    // now, do something related to npu to test the dequant engine
    std::string xclbin_name = "build/xclbins/mxfp4_dequant.xclbin";
    npu_app_desc accel_desc_0;
    accel_desc_0.xclbin_name = xclbin_name;
    accel_desc_0.app_name = "mxfp4_dequant";
    npu_app app_0 = npu_instance.create_app(accel_desc_0);
    
    generate_mxfp4_gpotss_dequant_sequence<
    Q4NX_ROW,  Q4NX_COL,  Q4NX_BLOCK_BYTE_SIZE, 
    INTERMEDIATE_PADDED_FOUR_Q4NX_ROW,  D_PADDED_Q4NX_COL,
    D_PADDED_FOUR_Q4NX_ROW,  INTERMEDIATE_PADDED_Q4NX_COL
    >(
        *app_0.instr_seq,
        mat_size_gate_up_pad, mat_size_down_pad
    );

    // create the bo buffer for it
    buffer<uint8_t> quant_data_in = app_0.create_bo_buffer<uint8_t>(
        GATE_UP_DOWN_WEIGHT_BYTE,3
    );
    buffer<std::bfloat16_t> dequant_data_out = app_0.create_bo_buffer<std::bfloat16_t>(

        NUM_OF_EXPERT*(  2*INTERMEDIATE_PADDED_FOUR_Q4NX_ROW*D_PADDED_Q4NX_COL +
            D_PADDED_FOUR_Q4NX_ROW* INTERMEDIATE_PADDED_Q4NX_COL
        ), 4
    );

    memcpy(quant_data_in.data(),layer_0_mlp_weight_ptr, GATE_UP_DOWN_WEIGHT_BYTE );


    time_utils::time_with_unit npu_time = {0.0, "us"};
    npu_time.first = 0;    
    auto start = std::chrono::high_resolution_clock::now();
    quant_data_in.sync_to_device();
    app_0(quant_data_in, dequant_data_out);
    dequant_data_out.sync_from_device();
    auto end = std::chrono::high_resolution_clock::now();
    npu_time.first +=std::chrono::duration_cast<std::chrono::microseconds>(end - start).count();    
    
    MSG_BOX_LINE(60, "NPU time with runlist: " << npu_time.first << " us");




    uint32_t output_per_expert = 2*mat_size_gate_up_pad + mat_size_down_pad;
    // compare the errors with first 32*4* D_PADDED
    // for expert 0
    
    for(int i = 0; i < NUM_OF_EXPERT; i++){
        std::cout << "Layer id" << i << std::endl;
        uint32_t exp_offset = i*output_per_expert;

        print_error_metrics(
            dequant_data_out.data()+exp_offset, ref_layer_0_mlp_weight_padded.data() +exp_offset,
            1, 
            INTERMEDIATE_PADDED_FOUR_Q4NX_ROW, D_PADDED_Q4NX_COL,
            INTERMEDIATE_PADDED_FOUR_Q4NX_ROW_to_64_mul_8, D_PADDED_Q4NX_COL
        );
        // up
        print_error_metrics(
            dequant_data_out.data() + mat_size_gate_up_pad +exp_offset , ref_layer_0_mlp_weight_padded.data() + mat_size_gate_up_pad +exp_offset,
            1, 
            INTERMEDIATE_PADDED_FOUR_Q4NX_ROW, D_PADDED_Q4NX_COL,
            INTERMEDIATE_PADDED_FOUR_Q4NX_ROW_to_64_mul_8, D_PADDED_Q4NX_COL
        );    
        // down matrix 

        print_error_metrics(
            dequant_data_out.data() +2*mat_size_gate_up_pad + exp_offset, ref_layer_0_mlp_weight_padded.data() + 2*mat_size_gate_up_pad +exp_offset,
            1, 
            D_PADDED_FOUR_Q4NX_ROW, INTERMEDIATE_PADDED_Q4NX_COL,
            D_PADDED_FOUR_Q4NX_ROW_ROW_to_64_mul_8, INTERMEDIATE_PADDED_Q4NX_COL
        );    



    }

    
    // print first 256 value of dequant_data_out and ref_layer_0_mlp_weight_padded out
    // for(int i = 0; i < 128; i++){
    //     std::cout << "dequant_data_out[" << i << "] = " <<(dequant_data_out[i]) << " ref_layer_0_mlp_weight_padded[" << i << "] = " << std::hex << (ref_layer_0_mlp_weight_padded.data()[i]) << std::dec << std::endl;
    // }
    // for debug, it should now dequant 4*x32*D_PADDED_COL
    return 0;   
}
