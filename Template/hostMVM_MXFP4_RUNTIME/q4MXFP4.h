#ifndef __Q4MXFP4_H__
#define __Q4MXFP4_H__

#include <cstdint>
#include <cstring>
#include <stdfloat>

#define Q4NX_MXPF4_ROW_PER_BLOCK 32
#define Q4NX_MXPF4_COL_PER_BLOCK 256
#define Q4NX_MXPF4_COL_STRIDER 16


typedef struct {
    //NOTE: div2 because each value is 4bit float, so use uint8_t represent 2 value
    // The data block is in Colum major order, with stride of Q4NX_MXPF4_COL_STRIDER
    
    uint8_t data[Q4NX_MXPF4_ROW_PER_BLOCK*(Q4NX_MXPF4_COL_PER_BLOCK/2)];

} q4nx_MXPF4_data_block_t;

typedef struct{
    // NOTE: each uint8 scale correspotn to 32 data blocks,
    //NOTE: major changes: Although each scale only take 1 byte, but in Q4NX, we padded extra 3 byte of zero for each scale
    //However, the zeros are padded all the way to the end of the scale block

    //NOTE: the scale block is in Column major order, with stride of Q4NX_MXPF4_ROW_PER_BLOCK
    uint8_t scale[  ( (Q4NX_MXPF4_ROW_PER_BLOCK*Q4NX_MXPF4_COL_PER_BLOCK)/32)  ]; // multiply 4 due to padding
    uint8_t scale_padd[sizeof(scale) * 3]; // padding to make the struct size a multiple of 4 bytes
} q4nx_MXPF4_scale_block_t;



typedef struct{
    q4nx_MXPF4_scale_block_t  scale_block_padded;
    q4nx_MXPF4_data_block_t  data_block_padded;

} q4nx_MXPF4_block_t;


// e2m1 values (doubled)
// ref: https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf
static const int8_t kvalues_mxfp4[16] = {
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12
};

// Equal to ggml_e8m0_to_fp32/2
// Useful with MXFP4 quantization since the E0M2 values are doubled
static inline float ggml_e8m0_to_fp32_half(uint8_t x) {
    uint32_t bits;

    // For x < 2: use precomputed denormal patterns
    if (x < 2) {
        // 0x00200000 = 2^(-128), 0x00400000 = 2^(-127)
        bits = 0x00200000 << x;
    }
    // For x >= 2: normalized exponent adjustment
    else {
        // 0.5 * 2^(x-127) = 2^(x-128) = normalized with exponent (x-1)
        bits = (uint32_t)(x - 1) << 23;
    }
    // Note: NaNs are not handled here

    float result;
    memcpy(&result, &bits, sizeof(float));
    return result;
}
#define GGML_E8M0_TO_FP32_HALF(x) ggml_e8m0_to_fp32_half(x)

// static inline std::bfloat16_t ggml_e8m0_to_bf16_half(uint8_t x) {
//     uint32_t bits;

//     if (x < 2) {
//         bits = 0x00200000u << x;
//     } else {
//         bits = static_cast<uint32_t>(x - 1) << 23;
//     }

//     uint16_t bf16_bits = static_cast<uint16_t>(bits >> 16);
//     std::bfloat16_t out;
//     std::memcpy(&out, &bf16_bits, sizeof(out));
//     return out;
// }


// static inline std::bfloat16_t ggml_e8m0_to_bf16_half(uint8_t x) {
//     uint32_t bits_a = 0x00200000u << x;
//     uint32_t bits_b = static_cast<uint32_t>(x - 1) << 23;
//     uint32_t mask   = -(x >= 2);

//     uint32_t bits = (bits_a & ~mask) | (bits_b & mask);
//     uint16_t bf16_bits = static_cast<uint16_t>(bits >> 16);

//     // Unsafe reinterpret: assume std::bfloat16_t is just 16 bits
//     return *reinterpret_cast<std::bfloat16_t*>(&bf16_bits);
// }

// Optimized version using arithmetic
static inline std::bfloat16_t ggml_e8m0_to_bf16_half(uint8_t x) {
    // Original: uint32_t bits_a = 0x00200000u << x;
    // This is only used for x = 0 or x = 1.
    // For x=0: 0x00200000
    // For x=1: 0x00400000
    // This is equivalent to: 0x00200000 * (1 + x) for the relevant inputs.
    
    constexpr uint32_t base = 0x00200000u;
    uint32_t bits_a = base * (1 + static_cast<uint32_t>(x));

    // The rest of the function remains the same
    uint32_t bits_b = static_cast<uint32_t>(x - 1) << 23;
    uint32_t mask   =  -(x >= 2);


    uint32_t bits = (bits_a & ~mask) | (bits_b & mask);
    uint16_t bf16_bits = static_cast<uint16_t>(bits >> 16);
  return *reinterpret_cast<std::bfloat16_t*>(&bf16_bits);
}


// The output is in   Q4NX_MXPF4_ROW_PER_BLOCKxQ4NX_MXPF4_COL_PER_BLOCK
void dequantize_row_mxfp4( q4nx_MXPF4_block_t* x, std::bfloat16_t* outputBuffer_ptr) {
    // Notes:
    // - q4nx_MXPF4_block_t contains a block of size [Q4NX_MXPF4_ROW_PER_BLOCK x Q4NX_MXPF4_COL_PER_BLOCK]
    // - Data is stored column-major with stride = Q4NX_MXPF4_COL_STRIDER
    // - Each scale corresponds to 32 elements (nibble-packed, 2 values per byte)
    // NOTE: each scale is stored in column-major with stride = Q4NX_MXPF4_ROW_PER_BLOCK  


    for (int row_group = 0; row_group < Q4NX_MXPF4_ROW_PER_BLOCK / Q4NX_MXPF4_COL_STRIDER; row_group++) {

        size_t byte_r_offset  = row_group * Q4NX_MXPF4_COL_STRIDER * (Q4NX_MXPF4_COL_PER_BLOCK / 2);

        for (int col_group = 0; col_group < Q4NX_MXPF4_COL_PER_BLOCK / 32; col_group++) {
            // Offsets for this (row_group, col_group)
            size_t byte_c_offset  = col_group * (Q4NX_MXPF4_COL_STRIDER * 32) / 2;

            // ---- Load scale factors for this block ----
            std::bfloat16_t scale[Q4NX_MXPF4_COL_STRIDER];
            for (size_t k = 0; k < Q4NX_MXPF4_COL_STRIDER; k++) {
                
                size_t scale_index = (col_group * Q4NX_MXPF4_ROW_PER_BLOCK + row_group * Q4NX_MXPF4_COL_STRIDER + k);

                    // std::cout << "scale_index: " << scale_index << std::endl;
       
                scale[k] = ggml_e8m0_to_bf16_half(x->scale_block_padded.scale[scale_index]);
            }

            // ---- Process 32 values (16 bytes) per column stride ----
            for (int byte_idx = 0; byte_idx < 32 / 2; byte_idx++) {
                uint8_t byte_data[Q4NX_MXPF4_COL_STRIDER];

                // Gather packed bytes
                for (size_t k = 0; k < Q4NX_MXPF4_COL_STRIDER; k++) {
                    byte_data[k] = x->data_block_padded.data[
                        k + byte_idx * Q4NX_MXPF4_COL_STRIDER +
                        byte_r_offset + byte_c_offset
                    ];
                }

                // Split nibbles → decode with lookup table
                int8_t top_nibbles[Q4NX_MXPF4_COL_STRIDER];
                int8_t bottom_nibbles[Q4NX_MXPF4_COL_STRIDER];
                for (size_t k = 0; k < Q4NX_MXPF4_COL_STRIDER; k++) {
                    top_nibbles[k]    = kvalues_mxfp4[byte_data[k] >> 4];
                    bottom_nibbles[k] = kvalues_mxfp4[byte_data[k] & 0x0F];
                }

                // Store results in buffer: first bottom nibbles, then top nibbles
                for (size_t k = 0; k < Q4NX_MXPF4_COL_STRIDER; k++) {
                    *(outputBuffer_ptr++) = scale[k] * bottom_nibbles[k];
                }
                for (size_t k = 0; k < Q4NX_MXPF4_COL_STRIDER; k++) {
                    *(outputBuffer_ptr++) = scale[k] * top_nibbles[k];
                }
            }
        }
    }
}








#endif