
#include <cassert>
#include <algorithm> // Required for std::max
#include <string>
#include "npu_utils.hpp"
#ifndef __ATTN_SEQUENCE_HPP__
#define  __ATTN_SEQUENCE_HPP__


void gen_mha_engine_seq(npu_sequence* seq, const uint32_t L_end, 
    int DQ, int DK_V, int batch_size, int hidden_size_padded
){
    uint32_t AXI_FLAG = 0b1110<<24; 
    uint32_t DMA_BD_x_5 = 0x000001D014;
    int DK = DK_V;
    int DV = DK;
    int DH = 72;
    int MAX_L = 4096;
    int KV_CACHE_SIZE = MAX_L * (DK + DV);
    int K_OFFSET = 0;
    int V_OFFSET = KV_CACHE_SIZE / 2;
    constexpr int total_cols = 8;
    constexpr int total_rows = 4;
    constexpr npu_tiles IT[8] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};
    constexpr int lc = 32;
    assert(L_end % (32) == 0);
    seq->clear_cmds();

    int result_size_per_batch = L_end * hidden_size_padded; // assume DK == hidden_size_padded
    // This takes int batch size for consideration
    for(int batch_idx= 0; batch_idx < batch_size; batch_idx++ ){
        
        int y_const_offset_batch = batch_idx * result_size_per_batch;
        int q_const_offset_batch = batch_idx * result_size_per_batch;
        int k_v_const_offset_batch = batch_idx * result_size_per_batch * 2;
        for (int round = 0; round < L_end / 32; round++){
            int bd_offset = (round % 2) * 8; 
            for (int col = 0; col < 4; col++){
                // receive y
                size_t y_offset = y_const_offset_batch+ round * lc * DQ + col * 4 * DH; // y does not have history
                npu_bd_id cur_y_bd_id = (npu_bd_id)(bd_offset + 0);
                auto cur_y_shm = IT[col * 2 + 1];
                seq->npu_dma_memcpy_nd(
                    2, 0,
                    S2MM, cur_y_shm,
                    cur_y_bd_id, it_channel_0,
                    {0, 0, 0, (uint32_t)y_offset},
                    {1, 1, (uint32_t)lc, (uint32_t)DH * 4},
                    {0, 0, (uint32_t)DQ, 1},
                    -1, 0, true
                );
                seq->npu_maskwrite(
                    cur_y_shm,DMA_BD_x_5 + 32*(uint32_t)(cur_y_bd_id), AXI_FLAG, 0xF000000
                );

                // send q
                size_t q_offset = q_const_offset_batch+  round * lc * DQ + col * 4 * DH; // q does not have history
                auto cur_q_k_shm = IT[col * 2];
                npu_bd_id cur_q_bd_id = (npu_bd_id)(bd_offset + 1);
                seq->npu_dma_memcpy_nd(
                    2, 1,
                    MM2S, cur_q_k_shm,
                    cur_q_bd_id, it_channel_0,
                    {0, 0, 0, (uint32_t)q_offset},
                    {1, 1, (uint32_t)lc, (uint32_t)DH * 4},
                    {0, 0, (uint32_t)DQ, 1},
                    -1, 0, false
                );
                seq->npu_maskwrite(
                    cur_q_k_shm,DMA_BD_x_5 + 32*(uint32_t)(cur_q_k_shm), AXI_FLAG, 0xF000000
                );     

                // send k
                size_t k_offset = k_v_const_offset_batch +  col * 4 * DH + K_OFFSET;
                npu_bd_id cur_k_bd_id = (npu_bd_id)(bd_offset + 2);
                seq->npu_dma_memcpy_nd(
                    2, 2,
                    MM2S, cur_q_k_shm,
                    cur_k_bd_id, it_channel_1,
                    {0, 0, 0, (uint32_t)k_offset},
                    {1, (L_end / 256), (uint32_t)256, (uint32_t)DH * 4},
                    {0, 256 * DK, (uint32_t)DK, 1},
                    -1, 0, false
                );
                seq->npu_maskwrite(
                    cur_q_k_shm,DMA_BD_x_5 + 32*(uint32_t)(cur_k_bd_id), AXI_FLAG, 0xF000000
                );     

                // send v
                size_t v_offset = k_v_const_offset_batch + col * 4 * DH + V_OFFSET;
                auto cur_v_shm = IT[col * 2 + 1];
                npu_bd_id  cur_v_bd_id = (npu_bd_id)(bd_offset + 3);
                seq->npu_dma_memcpy_nd(
                    2, 2,
                    MM2S, cur_v_shm,
                    cur_v_bd_id, it_channel_1,
                    {0, 0, 0, (uint32_t)v_offset},
                    {1, (L_end / 256), (uint32_t)256, (uint32_t)DH * 4},
                    {0, 256 * DV, (uint32_t)DV, 1},
                    -1, 0, false
                );
                seq->npu_maskwrite(
                    cur_v_shm,DMA_BD_x_5 + 32*(uint32_t)(cur_v_bd_id), AXI_FLAG, 0xF000000
                );   

            }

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

    }

    seq->cmds2seq();
}
#endif