#ifndef __DECODE_RUNTIME_SEQUENCE__
#define __DECODE_RUNTIME_SEQUENCE__

#include "npu_utils.hpp"

#include <vector>
#include <stdfloat>
#include "gptossParam.hpp"
#include <cassert>
// input 0 is x(hidden_states)
// input 1 is proj_weight
// input 2 is rms_weight
// input3 is rope_rms_weights
// input4 is k_v_cache

void setup_proj_weight(
    npu_sequence&seq,
    std::vector<npu_tiles> &shim_tiles,
    const int ARG_PROJ_WEIGHT
){

    // shimtile 2,3, 4, 5
    
    // NOTE: for now
    assert(GPTOSS_DQ %(Q4NX_ROW*MVM_cores) == 0);
    assert(GPTOSS_DK %(Q4NX_ROW*MVM_cores) == 0);
    assert(GPTOSS_DV %(Q4NX_ROW*MVM_cores) == 0);
    assert(MVM_cores == 16); // for now
    constexpr int num_col_blocks =  GPTOSS_HIDDEN_SIZE_PADDED / Q4NX_COL;
    
    
    constexpr uint32_t a_block_size = Q4NX_BLOCK_BYTE_SIZE/2;
    constexpr int bf16_size_per_it_port = (2 * num_col_blocks)*(a_block_size)  ; 
    uint32_t offset = 0;
    // for now
    constexpr int  repeat_times = GPTOSS_DK/(16*Q4NX_ROW);
    for(int i = 0; i < repeat_times; i++){



        for(int shim_ind = 2; shim_ind < 6; shim_ind++){
            seq.npu_dma_memcpy_nd(
                sizeof(std::bfloat16_t),
                ARG_PROJ_WEIGHT,
                MM2S,
                shim_tiles[shim_ind],
                npu_bd_id(0),
                it_channel_0,
                {0, 0, 0, offset},
                {num_col_blocks,                2,                    8, a_block_size / 8},
                {a_block_size, a_block_size * num_col_blocks, a_block_size / 8, 1},
                -1, 0, true
            );
            offset+= bf16_size_per_it_port;

            seq.npu_dma_memcpy_nd(
                sizeof(std::bfloat16_t),
                ARG_PROJ_WEIGHT,
                MM2S,
                shim_tiles[shim_ind],
                npu_bd_id(1),
                it_channel_1,
                {0, 0, 0, offset},
                {num_col_blocks, 2, 8, a_block_size / 8},
                {a_block_size, a_block_size * num_col_blocks, a_block_size / 8, 1},
                -1, 0, true
            );
            offset+= bf16_size_per_it_port;
        }

        // todo: ping-pong later for it
        for(int shim_ind = 2; shim_ind < 6; shim_ind++){
            seq.npu_dma_wait( shim_tiles[shim_ind], MM2S, it_channel_0);
            seq.npu_dma_wait( shim_tiles[shim_ind], MM2S, it_channel_1);            
        }
    }

}
template<int w_proj_arg_idx>
void _move_weights(npu_sequence* seq, 
    std::vector<npu_tiles> &mvm_tiles,
    const size_t Dout, const size_t Din, const size_t w_offset){
    


    const uint32_t total_round = Dout / (Q4NX_ROW * MVM_cores); 
    constexpr int columns = MVM_cores/4;

    constexpr uint32_t Q4NX_BLOCK_SIZE_BF16 = Q4NX_BLOCK_BYTE_SIZE / 2;
    uint32_t blocks_per_row = Din / Q4NX_COL;
    for (size_t round = 0; round < total_round; round++){
        uint32_t bd_offset = (round % 2) * 4;
        for (uint32_t col = 0; col < columns; col++){
            seq->npu_dma_memcpy_nd(
                sizeof(std::bfloat16_t),
                w_proj_arg_idx,
                MM2S,
                mvm_tiles[col],
                npu_bd_id(bd_1 + bd_offset),
                it_channel_0,
                {0, 0, 0, (uint32_t)((round * MVM_cores + col * 4) * ( Q4NX_BLOCK_SIZE_BF16*blocks_per_row)  + (uint32_t)w_offset)},
                {1,1,1 , blocks_per_row *4*Q4NX_BLOCK_SIZE_BF16},
                {0,0,0, 1},
                -1, 0, true
            );

        }
        if (round > 0){
            for (uint32_t col = 0; col < columns; col++){
                seq->npu_dma_wait(
                    mvm_tiles[col],
                    MM2S,
                    it_channel_0
                );
            }
        }
    }
    for (uint32_t col = 0; col < columns; col++){
        seq->npu_dma_wait(
            mvm_tiles[col],
            MM2S,
            it_channel_0
        );
    }
}
    
    

void generate_decode_sequence(
    npu_sequence& seq,
    int max_seq_len,
    int token_id,
    uint32_t proj_w_low_32bit
){

    seq.clear_cmds();

    const int ARG_X = 0;
    const int ARG_PROJ_WEIGHT = 1;
    const int ARG_RMS_WEIGHT=2;
    const int ARG_ROPE_WEIGHT = 3;
    const int K_V_CACHE = 4;

    std::vector<npu_tiles> shim_tiles;
    for(int i = 0; i < 8; i++){
        shim_tiles.push_back( get_tile(0, i));
    }
    auto CT_6_3 = get_tile(3,6);

    // send the x
    seq.npu_dma_memcpy_nd(
        sizeof(std::bfloat16_t),
        ARG_X, MM2S,
        shim_tiles[1],
        (npu_bd_id)0, it_channel_0,
        {0,0,0,0},
        {1,1,1, GPTOSS_HIDDEN_SIZE},
        {0,0,0,1},
        0,0,true
    );

    // send rms weight and o-bias
    seq.npu_dma_memcpy_nd(
        sizeof(std::bfloat16_t),
        ARG_RMS_WEIGHT, MM2S,
        shim_tiles[1],
        (npu_bd_id)1, it_channel_1,//send the input weight
        {0,0,0,0},
        {1,1,1, 3*GPTOSS_HIDDEN_SIZE},
        {0,0,0,1},
        0, 0, true
    );



    seq.npu_dma_wait( shim_tiles[1], MM2S, it_channel_0);       
    // send the q,k,v,bias with rope weight
    seq.npu_dma_memcpy_nd(
        sizeof(std::bfloat16_t),
        ARG_ROPE_WEIGHT,MM2S,
        shim_tiles[1],
        (npu_bd_id)0, it_channel_0,
        {0,0,0,0},
        {1,1,1, GPTOSS_DQ + GPTOSS_DK+GPTOSS_DV + GPTOSS_HEAD_DIM},
        {0,0,0,1},
        1, 0, false
    );


    std::vector<npu_tiles> mvm_tiles = { shim_tiles[2], shim_tiles[3],shim_tiles[4], shim_tiles[5]};
    _move_weights<ARG_PROJ_WEIGHT>(
        &seq,mvm_tiles,
         GPTOSS_DQ + GPTOSS_DK + GPTOSS_DV, GPTOSS_HIDDEN_SIZE_PADDED,
        0 //note: 0 for now
    );



    
    //receive k, V
    seq.npu_dma_memcpy_nd(
        sizeof(std::bfloat16_t),
        K_V_CACHE, S2MM, // put it to the this buffer for now
        shim_tiles[0], 
        (npu_bd_id)0, it_channel_0,
        {0,0,0,  0 },  // this is a ring buffer like
        {1,1,1, GPTOSS_DK }, 
        {0,0,0,1},
        -1, 0, true
    );

    seq.npu_dma_memcpy_nd(
        sizeof(std::bfloat16_t),
        K_V_CACHE, S2MM, // put it to the this buffer for now
        shim_tiles[7], 
        (npu_bd_id)10, it_channel_0,
        {0,0,0, GPTOSS_DK },// this is a ring buffer like
        {1,1,1, GPTOSS_DV  }, 
        {0,0,0,1},
        -1, 0, true
    );    

    seq.npu_dma_wait( shim_tiles[0], S2MM, it_channel_0);       
    seq.npu_dma_wait( shim_tiles[7], S2MM, it_channel_0);      



    // TODO: at this point, it should be sending data to attention
    // for now, we simulate we are done with attention, so
    seq.npu_dma_memcpy_nd(
        sizeof(std::bfloat16_t),
        ARG_X, MM2S, // put it to the this buffer for now
        shim_tiles[6], 
        (npu_bd_id)11, it_channel_1,
        {0,0,0,GPTOSS_HIDDEN_SIZE },// this is a ring buffer like
        { (D_ATTEN_O_PADDED_MVM_SIZE/MVM_cores/Q4NX_ROW)   ,1,1, GPTOSS_DQ  }, // repeat for 6 time
        {0,0,0,1},
        2, 0, true
    ); 


    {
        uint32_t shim_control_id [4] = {SHIM_2_CONTROL_PKT, SHIM_3_CONTROL_PKT, SHIM_4_CONTROL_PKT,  SHIM_5_CONTROL_PKT};

        //TODO: also the bias later
        for(int k = 2; k < 6; k++){

            //  send expert 5
            seq.npu_dma_memcpy_nd(
                sizeof(uint8_t),
                ARG_PROJ_WEIGHT, MM2S, 
                shim_tiles[k], 
                (npu_bd_id)SHIM_X_BD_ID, (npu_it_channel)(SHIM_MM2S_PORT),
                {  0,0,0, 0 }, // something random
                { 1,1, 1, Q_WEIGHT_BYTE+K_WEIGHT_BYTE + V_WEIGHT_BYTE + O_WEIGHT_BYTE+ GATE_UP_DOWN_WEIGHT_BYTE }, // something random
                {0,0, 0,1},
                -1, 0, false,
                shim_control_id[k-2], false
            );


            // // Do a address dispatch
            // seq.npu_address_patch(shim_tiles[k],(npu_bd_id)SHIM_X_BD_ID, ARG_PROJ_WEIGHT,0);
        }

           
    }

    // Send O weight
    _move_weights<ARG_PROJ_WEIGHT>(
        &seq,mvm_tiles,
         D_ATTEN_O_PADDED_MVM_SIZE, GPTOSS_DQ, // Although the actual D_out is smaller than this, it is fine to send grabage result, since it will be discarded in the remove_zerp_padd core
        (Q_WEIGHT_BYTE + K_WEIGHT_BYTE+V_WEIGHT_BYTE)/2 
    );


    // send the router weight and bias 
    constexpr uint32_t router_weight_bias_size = (NUM_OF_EXPERT*GPTOSS_HIDDEN_SIZE) + (EXPERT_BIAS_BLOCK*EXPERT_BLOCK_SIZE);
    static_assert(router_weight_bias_size %EXPERT_BIAS_BLOCK== 0);
    seq.npu_dma_memcpy_nd(
        sizeof(std::bfloat16_t),
        ARG_ROPE_WEIGHT, MM2S,
        shim_tiles[6],
        (npu_bd_id)11, it_channel_0,
        {0,0,0,  GPTOSS_HEAD_DIM + GPTOSS_DQ + GPTOSS_DK + GPTOSS_DV},
        {1,1,1, router_weight_bias_size},
        {0,0,0,1},
        -1,0,true
    );






    //NOTE: for now

    seq.npu_maskwrite(CT_6_3, 0x32038, 0x1, 0x1);
    // at this point, set the lock tha allow CT_6_3 to send control packet
    seq.npu_maskwrite(CT_6_3, 0x000001F0F0, 0x1, 0x1F);// set lock 15 of CT_6_#

    seq.npu_dma_wait(shim_tiles[6],MM2S,  it_channel_0 );  // router weight check
    // now, wait for issue token from control packet
    for(int k = 2; k < 6; k++){
        seq.npu_dma_wait(shim_tiles[k],MM2S,  (npu_it_channel)(SHIM_MM2S_PORT) );  // DEBUG checkpoint
    }

    // //DEBUG: check if finish all attention result
    // seq.npu_dma_wait(shim_tiles[6],MM2S,  it_channel_1 );  // check if consue all attention result


    // receive final X( after doing residual_2)
    seq.npu_dma_memcpy_nd(
        sizeof(std::bfloat16_t),
        ARG_X, S2MM, 
        shim_tiles[1],
        (npu_bd_id)12, it_channel_1, //bd_id=2, channle_1,
        {0,0,0,0},
        {1,1,1, D},
        {0,0,0,1},
        -1, 0, true
    );
    seq.npu_dma_wait( shim_tiles[1], S2MM, it_channel_1);

    seq.npu_dma_wait(shim_tiles[1],MM2S, it_channel_1); // ensure rms weight and o-bias is finished 
    seq.npu_maskwrite(CT_6_3, 0x32038, 0x0, 0x1);

    seq.cmds2seq();



}




















#endif