#ifndef __MXFP4MVMRUNTIMSEQUENCE_HPP__
#define __MXFP4MVMRUNTIMSEQUENCE_HPP__


#include "npu_utils.hpp"

template<typename MATRIX_IN_TY, typename VEC_IN_TY, typename VEC_OUT_TY>
void generate_mxfp4_mvm_runtime_sequence(
    npu_sequence& seq, 
    uint32_t vec_in_size, uint32_t vec_out_size_per_shimtile,
    std::vector<int> shimtile_index,
    std::vector<int> shim_mat_control_packet_ids,
    std::vector<int> shim_mat_control_bd_ids,
    std::vector<int> shim_mat_MM2s_port_ids
) {
    
    const int ARG_MAT_IN = 0;
    const int ARG_VEC_IN = 1;
    const int ARG_VEC_OUT = 2;

    seq.clear_cmds();
    //debug
    assert (shim_mat_control_packet_ids[0] == 20);

    assert(shimtile_index.size() == shim_mat_control_ids.size() && shimtile_index.size() == shim_mat_control_bd_ids.size() && shimtile_index.size() == shim_mat_MM2s_port_ids.size());




    std::vector<npu_tiles> shim_tiles;
    for(size_t i = 0; i < shimtile_index.size(); i++){
        auto cur_shimtile = get_tile(0, shimtile_index[i]);


        // first send out the vector
        seq.npu_dma_memcpy_nd(
            sizeof(VEC_IN_TY),
            ARG_VEC_IN,
            MM2S,
            cur_shimtile, 
            bd_0,
            it_channel_1,   //NOTE: for now to align with the python impelemntation
            {0,0,0,0},
            {1,1,1, vec_in_size},  // vector is shared and the same across all shimtiles
            {0,0,0,1},
            -1, 0, false
        );

        // Then sendout the matrix
        seq.npu_dma_memcpy_nd(
            sizeof(MATRIX_IN_TY),
            ARG_MAT_IN, MM2S,
            cur_shimtile,
            (npu_bd_id)shim_mat_control_bd_ids[i], //NOTE: make it something configurable later
            (npu_it_channel)shim_mat_MM2s_port_ids[i], //NOTE: make it something configurable later
            {0,0,0,0},
            {1,1,1, 5}, //NOTE: 5 is just a random number, since actual size is set by control packet at runtime
            {0,0,0,1},
            -1, 0, false,
            shim_mat_control_packet_ids[0], false            
        );


        // then, receive back the result
        seq.npu_dma_memcpy_nd(
            sizeof(VEC_OUT_TY),
            ARG_VEC_OUT,
            S2MM,
            cur_shimtile,
            bd_2,
            it_channel_0,
            {0,0,0, vec_out_size_per_shimtile*i}, // different shimtile write result to different part
            {1,1,1, vec_out_size_per_shimtile},
            {0,0,0,1},
            -1, 0, true
        );

        shim_tiles.push_back(cur_shimtile); 
    }

        //NOTE: for now
    auto CT_6_3 = get_tile(3,6);
    seq.npu_maskwrite(CT_6_3, 0x32038, 0x1, 0x1);


    //NOTE: this should be the point of allowing vector access to it ???? 
    //SHould be fine for this example, since they eventually all need in-vector broadcast?
    // wati at the every end of each tile

    for(auto shim_t: shim_tiles){
        seq.npu_dma_wait(shim_t, S2MM, it_channel_0);
    }


    seq.cmds2seq();

}









#endif