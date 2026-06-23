#pragma once

#include <cstdint>
#include <vector>
#include <stdfloat>

class Q8NBlockAccessor {
    uint8_t* base_ptr;
    size_t row_block_size;
    size_t col_block_size;
    size_t group_size;
    size_t block_size_bytes;
    size_t scales_size_bytes;

public:
    Q8NBlockAccessor(void* ptr, size_t r_blk, size_t c_blk, size_t grp) 
        : base_ptr(static_cast<uint8_t*>(ptr)), 
          row_block_size(r_blk), 
          col_block_size(c_blk), 
          group_size(grp) 
    {
        // Calculate the size of one block in bytes
        size_t num_scales = (row_block_size * col_block_size) / group_size;
        scales_size_bytes = num_scales * sizeof(std::bfloat16_t);
        size_t data_size_bytes = row_block_size * col_block_size * sizeof(std::int8_t);
        
        block_size_bytes = scales_size_bytes + data_size_bytes;
    }

    // Get scales pointer for a specific block index (linear index)
    std::bfloat16_t* get_scales(size_t block_idx) {
        uint8_t* block_start = base_ptr + (block_idx * block_size_bytes);
        return reinterpret_cast<std::bfloat16_t*>(block_start);
    }

    // Get data pointer for a specific block index (linear index)
    std::int8_t* get_data(size_t block_idx) {
        uint8_t* block_start = base_ptr + (block_idx * block_size_bytes);
        // Data starts right after scales
        return reinterpret_cast<std::int8_t*>(block_start + scales_size_bytes);
    }
};

inline void dequant_qx8n_to_bf16(
    void* quant_ptr,
    int num_row_block, int num_col_block,
    size_t row_block_size, size_t col_block_size,
    size_t row_parallel_size, size_t Q80_group_size,
    std::vector<std::bfloat16_t>& dequant_out
){
    // Ensure output vector has correct size
    size_t total_rows = num_row_block * row_block_size;
    size_t total_cols = num_col_block * col_block_size;
    dequant_out.resize(total_rows * total_cols);

    Q8NBlockAccessor accessor(quant_ptr, row_block_size, col_block_size, Q80_group_size);

    for(int r_blk = 0; r_blk < num_row_block; r_blk++){

        for(int c_blk = 0; c_blk < num_col_block; c_blk++){

            size_t linear_block_idx = r_blk * num_col_block + c_blk;
            std::bfloat16_t* cur_block_scales = accessor.get_scales(linear_block_idx);
            std::int8_t* cur_block_data = accessor.get_data(linear_block_idx);

            // in each block, the 
            // 1. scale is stored as (row_block_size * col_block_size / Q80_group_size) elements
            // 2. data is stored as (row_block_size * col_block_size) elements

            // scale is in col major order of row_block_size stride
            // data is in column major order, but stride of row_parallel_size

            for(size_t r = 0; r < row_block_size; r += row_parallel_size){
                

                for(size_t c = 0; c < col_block_size; c += Q80_group_size){
                    // load the scale

                    // dequant the corresponding row_parallel_size rows elements
                    
                    std::vector<std::bfloat16_t> common_scale(row_parallel_size);
                    for(size_t t = 0; t < row_parallel_size; t++){
                        // Column-major indexing: (col_group * row_block_size) + row_in_block
                        common_scale[t] = cur_block_scales[(c / Q80_group_size) * row_block_size + (r + t)];
                    }


                    for(size_t cc = 0; cc < Q80_group_size; cc++){
                        for(size_t rr = 0; rr < row_parallel_size; rr++){
                            size_t out_index = (r_blk * row_block_size + r + rr) * (num_col_block * col_block_size)
                                + (c_blk * col_block_size + c + cc);
                            // New Data layout: row_div_r col_div_c (r_div_parallel c parallel)
                            std::int8_t quant_val = cur_block_data[  
                                r * col_block_size + (c + cc) * row_parallel_size + rr
                            ];
                            dequant_out[out_index] = std::bfloat16_t(float(quant_val) * float(common_scale[rr]));
                        }


                    }
                    


                }
            }

        }

    }


}