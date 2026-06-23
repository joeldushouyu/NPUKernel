#ifndef __LM_HEAD_Q80__
#define __LM_HEAD_Q80__


#include <cassert>
#include <algorithm> // Required for std::max
#include <string>
#include "npu_utils.hpp"
#include <algorithm> // Required for std::max_element






constexpr int Q80_DATA_GROUP = 32; //32 elements per group scales


template<typename T_vec, typename T_datablock>
void generateLMheadQ80(

    npu_sequence & seq,

    int A_ROW_SIZE,
    int A_COL_SIZE,
    
    int Q4NX_ROW, int Q4NX_COL, 
    bool is_weight_block_reordered_to_4_block_col_stride,
    int ARG_data_in, int ARG_vec_in, int ARG_vec_out,   
    bool FUSE_RMS_NORM

){
    int  CT_data_block_size = sizeof(std::bfloat16_t)* Q4NX_ROW*(Q4NX_COL / Q80_DATA_GROUP); // the scale
    CT_data_block_size += Q4NX_ROW*Q4NX_COL; // the int8 data

    constexpr int CT_lock_address_base = 0x000001F000;

    constexpr npu_it_channel it_for_send_vec_in = it_channel_1;
    constexpr npu_it_channel it_for_send_datablock = it_channel_0; 
    constexpr npu_it_channel it_for_recv_vec_out = it_channel_0;

    constexpr int CT_rtp_lock_id = 10;
    constexpr int CT_rtp_address = 8192;
    

    constexpr int NUM_CT_PER_COLUMN = 4;
    constexpr int TOTAL_COLUMN = 8;

    if(A_ROW_SIZE %(NUM_CT_PER_COLUMN*Q4NX_ROW) != 0){
        std::cerr << "A_ROW_SIZE not divisible by NUM_CT_PER_COLUMN*Q4NX_ROW"<< std::endl;
        exit(1);
    }
    if(A_COL_SIZE % (Q4NX_COL) !=0){
        std::cerr << "A_COL_SIZE not divisible by Q4NX_COL"<< std::endl;
        exit(1);
    }



    seq.clear_cmds();


    std::vector<npu_tiles> shim_tiles;
    // initialize the shimtiles
    for(int i = 0; i < TOTAL_COLUMN; i++){
        shim_tiles.push_back(get_tile(0, i));
    }


    int A_ROW_SIZE_DIV_Whole_Array =   A_ROW_SIZE/(NUM_CT_PER_COLUMN*Q4NX_ROW * TOTAL_COLUMN);
    int A_ROW_SIZE_MOD_Whole_Array =   A_ROW_SIZE%(NUM_CT_PER_COLUMN*Q4NX_ROW * TOTAL_COLUMN);


    std::vector<int> q4nx_row_count_per_columns (TOTAL_COLUMN, A_ROW_SIZE_DIV_Whole_Array);

    int total_iterations = A_ROW_SIZE_DIV_Whole_Array;
    if(A_ROW_SIZE_MOD_Whole_Array > 0){
        total_iterations +=1;
    }



    for(int col = 0; col < TOTAL_COLUMN; col++){
        if(A_ROW_SIZE_MOD_Whole_Array >= (col+1) * (NUM_CT_PER_COLUMN * Q4NX_ROW)){
            q4nx_row_count_per_columns[col] +=1;
        }

    }

    // set the rtp value
    for(int col_idx = 0; col_idx < TOTAL_COLUMN; col_idx++){

        for(int row_idx = 0; row_idx < NUM_CT_PER_COLUMN; row_idx++){

            auto CT_tile = get_tile(row_idx+2, col_idx);
            seq.rtp_write(CT_tile, CT_rtp_address,  q4nx_row_count_per_columns[col_idx]*Q4NX_ROW); // SHIM_S_SEQ
            seq.rtp_write(CT_tile, CT_rtp_address+4, A_COL_SIZE); // how many LQ chunks per CT in this column
            seq.rtp_write(CT_tile, CT_lock_address_base+16*(CT_rtp_lock_id), 1); // set lock to 1
        }
    }

    if(!FUSE_RMS_NORM){
        // first, send vec_in using shimtile 0
        seq.npu_dma_memcpy_nd(
            sizeof(T_vec),
            ARG_vec_in,
            MM2S, 
            shim_tiles.at(0),
            bd_0,
            it_for_send_vec_in,
            {0,0,0,0},
            {1,1, 1, (uint32_t)A_COL_SIZE},
            {0,0,0,1},
            -1, 0, false
        );
    
    }else{
        // first, send vec_in and its rms_norm_weights
        //NOTE: assume rms_norm_weights is appended after vec_in in the buffer
        seq.npu_dma_memcpy_nd(
            sizeof(T_vec),
            ARG_vec_in,
            MM2S, 
            shim_tiles.at(0),
            bd_0,
            it_for_send_vec_in,
            {0,0,0,0},
            {1,1, 1, (uint32_t)A_COL_SIZE*2},
            {0,0,0,1},
            -1, 0, false
        );
        


    }


    std::vector<int> bd_ping_pong_flag(TOTAL_COLUMN, 0);
    std::vector<int> out_bd_queue(TOTAL_COLUMN, 0);

    for(int iteration_idx = 0; iteration_idx < total_iterations; iteration_idx++){

        for(int col_idx = 0; col_idx < TOTAL_COLUMN; col_idx++){

            if(q4nx_row_count_per_columns[col_idx] > 0){
                q4nx_row_count_per_columns[col_idx] --;

                int vec_out_offset =   iteration_idx * TOTAL_COLUMN * (Q4NX_ROW*NUM_CT_PER_COLUMN) ;
                vec_out_offset += col_idx * (Q4NX_ROW*NUM_CT_PER_COLUMN);
                
                int data_block_offset = iteration_idx * TOTAL_COLUMN *  ( NUM_CT_PER_COLUMN *     CT_data_block_size * (A_COL_SIZE/Q4NX_COL) );

                data_block_offset += col_idx * ( NUM_CT_PER_COLUMN*     CT_data_block_size * (A_COL_SIZE/Q4NX_COL) );
    
                
                auto cur_shimtile = shim_tiles.at(col_idx);

                if(out_bd_queue[col_idx] == 2){
                    seq.npu_dma_wait(
                        cur_shimtile, S2MM, it_for_recv_vec_out
                    );
                    out_bd_queue[col_idx] --;

                }

                auto cur_data_bd = bd_0;
                auto cur_vec_out_bd =  bd_0;

                if(bd_ping_pong_flag[col_idx] == 0){
                    cur_data_bd =  bd_1;
                    cur_vec_out_bd = bd_2;
                    bd_ping_pong_flag[col_idx] =1;
                }else{
                    cur_data_bd =  bd_9;
                    cur_vec_out_bd = bd_10;
                    bd_ping_pong_flag[col_idx] =0;
                }

                if(!is_weight_block_reordered_to_4_block_col_stride){

                    // send data block and receive o block
                    seq.npu_dma_memcpy_nd(
                        sizeof(T_datablock),
                        ARG_data_in,
                        MM2S, 
                        cur_shimtile,
                        cur_data_bd,
                        it_for_send_datablock,
                        {0,0,0,   (uint32_t)data_block_offset},
                        {(A_COL_SIZE/Q4NX_COL) ,NUM_CT_PER_COLUMN                            ,CT_data_block_size/128,        128},
                { CT_data_block_size    ,CT_data_block_size * (A_COL_SIZE/Q4NX_COL)  ,128,                      1},
                        -1, 0, false

                    );
                }else{

                    // send data block and receive o block
                    seq.npu_dma_memcpy_nd(
                        sizeof(T_datablock),
                        ARG_data_in,
                        MM2S, 
                        cur_shimtile,
                        cur_data_bd,
                        it_for_send_datablock,
                        {0,0,0,   (uint32_t)data_block_offset},
                        {1,1,1,   NUM_CT_PER_COLUMN * (A_COL_SIZE/Q4NX_COL)*CT_data_block_size},
                        {0,0,0,1},
                        -1, 0, false

                    );
                }


                seq.npu_dma_memcpy_nd(
                    sizeof(T_vec),
                    ARG_vec_out,
                    S2MM, 
                    cur_shimtile,
                    cur_vec_out_bd,
                    it_for_recv_vec_out,
                    {0,0,0,   (uint32_t)vec_out_offset},
                    {1,1, 1, (uint32_t)(Q4NX_ROW*NUM_CT_PER_COLUMN)},
                    {0,0,0,1},
                    -1, 0, true

                );
                out_bd_queue[col_idx] ++;
            }

        }
    }

    int max_wait_iteration = *std::max_element(out_bd_queue.begin(), out_bd_queue.end());

    for(int wait_iter = 0; wait_iter < max_wait_iteration; wait_iter++){
        for(int col_idx = 0; col_idx < TOTAL_COLUMN; col_idx++){
            if(out_bd_queue[col_idx] > 0){
                seq.npu_dma_wait(
                    shim_tiles.at(col_idx), S2MM, it_for_recv_vec_out
                );
                out_bd_queue[col_idx] --;
            }
        }
    }


    seq.cmds2seq();
}



#endif


