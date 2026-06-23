#ifndef __ADDRESS_FETCH_RUNTIME_SEQUENCE__
#define __ADDRESS_FETCH_RUNTIME_SEQUENCE__

#include "npu_utils.hpp"

#include <vector>
#include <stdfloat>

#include <cassert>





void generate_sequence(

    npu_sequence&seq
){

    seq.clear_cmds();

    const int ARG_IN = 0;
    const int ARG_OUT = 1;

    npu_tiles shim_0 = get_tile(0, 0);





    // send the x
    seq.npu_dma_memcpy_nd(
        sizeof(uint32_t),
        ARG_IN, MM2S,
        shim_0,
        (npu_bd_id)0, it_channel_0,
        {0,0,0,0},
        {1,1,1, 1024*1024},
        {0,0,0,1},
        -1,0,false,
        10, false
    );

    // send rms weight and o-bias
    seq.npu_dma_memcpy_nd(
        sizeof(uint32_t),
        ARG_OUT, S2MM,
        shim_0,
        (npu_bd_id)1, it_channel_0,//send the input weight
        {0,0,0,0},
        {1,1,1,4},
        {0,0,0,1},
        -1, 0, true
    );


    auto CT_3_0 = get_tile(3,0);  //NOTE: importanat to set it here, not before
    seq.npu_maskwrite(CT_3_0, 0x32038, 0x1, 0x1);

    seq.npu_dma_wait(shim_0, S2MM, it_channel_0);

    seq.cmds2seq();


}


#endif