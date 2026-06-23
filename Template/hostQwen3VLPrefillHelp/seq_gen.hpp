#pragma once
#include "npu_utils.hpp"

void gen_mha_engine_seq(npu_sequence* seq, const uint32_t L_padded, const uint32_t L,
    const int QKV_buffer_offset_bf,
    const int O_buffer_offset_bf
){
    constexpr int DQ = 64 * 16;
    constexpr int DK = 64 * 16;
    constexpr int DV = DK;
    constexpr int DH = 64;
    int K_OFFSET = DQ;
    int V_OFFSET = DQ + DK;
    int D_TOTAL = DQ + DK + DV;
    constexpr int total_cols = 8;
    constexpr int total_rows = 4;
    constexpr npu_tiles IT[8] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};
    constexpr int lc = 32;
    assert(L_padded % (32) == 0);
    constexpr int l_qk_mha_address = 21760;
    constexpr int l_kv_mha_address = 28672;
    seq->clear_cmds();

    for (int row = 2; row < total_rows + 2; row++){
        for (int col = 0; col < 4; col++){
            npu_tiles tile_qk = get_tile(row, col * 2);
            npu_tiles tile_kv = get_tile(row, col * 2 + 1);
            seq->rtp_write(tile_qk, l_qk_mha_address, L); // 32 is lk
            seq->rtp_write(tile_kv, l_kv_mha_address, L); // 32 is lk
        }
    }

    for (int round = 0; round < L_padded / 32; round++){
        int bd_offset = (round % 2) * 8; 
        for (int col = 0; col < 4; col++){
            // receive y
            size_t y_offset = round * lc * DQ + col * 4 * DH + O_buffer_offset_bf; // y does not have history
            seq->npu_dma_memcpy_nd(
                2, 0,
                S2MM, IT[col * 2 + 1],
                (npu_bd_id)(bd_offset + 0), it_channel_0,
                {0, 0, 0, (uint32_t)y_offset},
                {1, 1, (uint32_t)lc, (uint32_t)DH * 4},
                {0, 0, (uint32_t)DQ, 1},
                -1, 0, true
            );
            // send q
            size_t q_offset = round * lc * D_TOTAL + col * 4 * DH  +QKV_buffer_offset_bf; // q does not have history
            seq->npu_dma_memcpy_nd(
                2, 1,
                MM2S, IT[col * 2],
                (npu_bd_id)(bd_offset + 1), it_channel_0,
                {0, 0, 0, (uint32_t)q_offset},
                {1, 1, (uint32_t)lc, (uint32_t)DH * 4},
                {0, 0, (uint32_t)D_TOTAL, 1},
                -1, 0, false
            );
            // send k
            size_t k_offset = col * 4 * DH + K_OFFSET + QKV_buffer_offset_bf;
            seq->npu_dma_memcpy_nd(
                2, 1,
                MM2S, IT[col * 2],
                (npu_bd_id)(bd_offset + 2), it_channel_1,
                {0, 0, 0, (uint32_t)k_offset},
                {1, (L_padded / 32), (uint32_t)32, (uint32_t)DH * 4},
                {0, 32 * D_TOTAL, (uint32_t)D_TOTAL, 1},
                -1, 0, false
            );

            // send v
            size_t v_offset = col * 4 * DH + V_OFFSET + QKV_buffer_offset_bf;
            seq->npu_dma_memcpy_nd(
                2, 1,
                MM2S, IT[col * 2 + 1],
                (npu_bd_id)(bd_offset + 3), it_channel_1,
                {0, 0, 0, (uint32_t)v_offset},
                {1, (L_padded / 32), (uint32_t)32, (uint32_t)DH * 4},
                {0, 32 * D_TOTAL, (uint32_t)D_TOTAL, 1},
                -1, 0, false
            );
        } // col loop

        if (round > 0){
            for (int col = 0; col < 4; col++){
                seq->npu_dma_wait(
                    IT[col * 2 + 1],
                    S2MM,
                    it_channel_0
                );
            }
        }
    }
    for (int col = 0; col < 4; col++){
        seq->npu_dma_wait(
            IT[col * 2 + 1],
            S2MM,
            it_channel_0
        );
    }
    seq->cmds2seq();
}