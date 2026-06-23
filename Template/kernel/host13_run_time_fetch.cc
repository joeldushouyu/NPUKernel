
#define NOCPP


#include <stdint.h>
#include <stdlib.h>

#include <aie_api/aie.hpp>

#include "packet_control_gen.hpp"











extern "C"{





    void host13_runtimeFetch_MXFP4_MM_Q4NX_for_MVM(


         uint32_t * control_packet_out_buf, uint32_t* control_packet_in_buf,
        const uint32_t control_packet_out_prod_lock_id, const uint32_t control_packet_out_con_lock_id,
        const uint32_t control_packet_in_prod_lock_id, const uint32_t control_packet_in_con_lock_id,
        
        // configure of this CT, aka bd_id and port of this CT
        const uint32_t CT_to_shimtile_control_bd_id, const uint32_t CT_from_shimtile_control_bd_id,
        const uint32_t CT_to_shimtile_control_bd_port, const uint32_t CT_from_shimtile_control_bd_port,

        // related to packet_flow routing
        const uint32_t SHIM_control_packet_id, const uint32_t SHIM_0_control_response_id,
    
        const uint32_t SHM_MM2S_channel_idx, // 0 or 1
        const uint32_t SHM_bd_id,

        // specific to the stuff we send
        const uint32_t matrix_byte_size_per_expert, const uint32_t expert_to_fetch, const uint32_t constant_offset_in_byte
        //constant_offset_in_byte could due to different matrix type, like gate, up, down

    ){
        // first, get the virtual base address in BD_id0
        
        //configure dmab_bd_id to send only the 
        // control_packet_header read 


        configure_BD_x_MM2S_y_dma_bd_len( 
            CT_to_shimtile_control_bd_id,
            CT_to_shimtile_control_bd_port, 2, 0); // 1 for packet_flow_header, 1 for control packet

        acquire_greater_equal(control_packet_out_prod_lock_id, 1);
        *control_packet_out_buf = packet_flow_gen(
            0, // 0 since is from CT?
            SHIM_control_packet_id
        );
        *(control_packet_out_buf+1) = control_packet_gen(
            SHIM_0_control_response_id, 1, 0, get_SHM_bd_x_0_address(SHM_bd_id)+0x4 //TODO: for now

        );
        release(control_packet_out_con_lock_id, 1);
        
        // now, receive back the virtual address base
        acquire_greater_equal(control_packet_in_con_lock_id, 1);
        uint32_t SHM_bd_id_1_val = *control_packet_in_buf; // contains the virtual address base
        release(control_packet_in_prod_lock_id, 1);

        // now, send out the real request to shimtile to fetch data

        const uint32_t address_offset =expert_to_fetch * matrix_byte_size_per_expert+ constant_offset_in_byte; 
        control_Shimtile_transfer_with_packetflow_gen(
            SHM_bd_id_1_val, matrix_byte_size_per_expert, address_offset,

            control_packet_out_prod_lock_id, control_packet_out_con_lock_id,
            control_packet_out_buf, 

            CT_to_shimtile_control_bd_id, CT_to_shimtile_control_bd_port,
            SHIM_control_packet_id,
            
            SHM_MM2S_channel_idx, SHM_bd_id
        );


    }







}