#ifndef __Vec_SCALAR_RUNTIME_SEQUENCE_HPP__
#define __Vec_SCALAR_RUNTIME_SEQUENCE_HPP__

#include "npu_utils.hpp"







void generate_vector_scalar_runtime_sequence(
    npu_sequence& seq, uint32_t total_vector_size,
    uint32_t SHM_0_control_packet_id

) {
    
    // For now, do a single SHM_0

    const int Arg_IN = 0;
    const int Arg_OUT = 1;



    seq.clear_cmds();


    std::vector<npu_tiles> shim_tiles;
    shim_tiles.push_back(get_tile(0, 0)); // SHM_0

    auto CT_0_2 = get_tile(2, 0);

    // send command
    auto A_it_channel = it_channel_0;
    seq.npu_dma_memcpy_nd(
        sizeof(std::bfloat16_t),
        Arg_IN,
        MM2S,
        shim_tiles[0],
        bd_0,
        A_it_channel,
        {0,0,0,0},
        {1,1,1, total_vector_size},
        {0,0,0,1},
        -1,0,false,
        SHM_0_control_packet_id, false

    );

    // // for now, we submit to queue manually
    // // we dont issue token, so
    // uint32_t val = 0<<31 | 1<<16 | 0;  //issue_token=false, 
    // uint32_t task_Queue_address =   A_it_channel==it_channel_0 ? 0x000001D214 :  0x000001D21C;
    // uint32_t val_mask = 0xFFFFFFFF;
    // seq.npu_maskwrite(shim_tiles[0], task_Queue_address, val, val_mask ); // start the SHM DMA



    //NOTE: position is important here.
    // enable core accessing its register bus
    seq.npu_maskwrite(CT_0_2, 0x32038, 0x1, 0x1);


    // then receive it 
    seq.npu_dma_memcpy_nd(
        sizeof(std::bfloat16_t),
        Arg_OUT,
        S2MM,
        shim_tiles[0],
        bd_1,
        it_channel_0,
        {0,0,0,0},
        {1,1,1, total_vector_size},
        {0,0,0,1},
        -1,0,true
    );



    seq.npu_dma_wait(
        shim_tiles[0],
        S2MM,
        it_channel_0
    );
    seq.cmds2seq();
}



#endif