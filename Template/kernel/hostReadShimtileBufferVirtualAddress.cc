

#define NOCPP


#include <stdint.h>
#include <stdlib.h>

#include <aie_api/aie.hpp>

#include "packet_control_gen.hpp"






extern "C"{




    void hostReadShimtileBufferVirtualAddressFunc(
        uint32_t * control_packet_out_buf, uint32_t*control_packet_in_buf,
        uint32_t * res_buf


    ){

        constexpr uint32_t control_packet_out_prod_lock_id = 0 + 48; 
        constexpr uint32_t control_packet_out_con_lock_id=1 + 48;
        constexpr uint32_t control_packet_in_prod_lock_id = 2+48;
        constexpr uint32_t control_packet_in_con_lock_id = 3+48;
        constexpr uint32_t res_buf_prod_lock_id = 4+48;
        constexpr uint32_t res_buf_con_lock_id = 5+48;

        //NOTEL align with the python 
        constexpr uint32_t PKT_CONTROL = 10;
        constexpr uint32_t PKT_CONTROL_RES = 11;

        //NOTE: need to be same with runtime sequence
        constexpr uint32_t SHM_IN_BUFFER_BD_ID = 0;
        constexpr uint32_t SHIM_OUT_BUFFER_BD_ID = 1;



        configure_BD_x_MM2S_y_dma_bd_len( 
            0,
            0, 2, 0); // 1 for packet_flow_header, 1 for control packet
        //NOTE: this turn out to be required, because the enable_core access is set 
        //only after the runtime sequence finished!!! setting up this shimtile bd that we are interested in
        acquire_greater_equal(control_packet_out_prod_lock_id, 1);
        *control_packet_out_buf = packet_flow_gen(
            0, // 0 since is from CT?
            PKT_CONTROL
        );
        *(control_packet_out_buf+1) = control_packet_gen(
            PKT_CONTROL_RES, 1, 0, get_SHM_bd_x_0_address(SHM_IN_BUFFER_BD_ID)+0x4 //TODO: for now

        );
        release(control_packet_out_con_lock_id, 1);
        // now, receive back the virtual address base
        acquire_greater_equal(control_packet_in_con_lock_id, 1);
        uint32_t SHM_IN_bd_id_1_val = *control_packet_in_buf; // contains the virtual address base
        release(control_packet_in_prod_lock_id, 1);       
        
        
        acquire_greater_equal(control_packet_out_prod_lock_id, 1);
        *control_packet_out_buf = packet_flow_gen(
            0, // 0 since is from CT?
            PKT_CONTROL
        );
        *(control_packet_out_buf+1) = control_packet_gen(
            PKT_CONTROL_RES, 1, 0, get_SHM_bd_x_0_address(SHM_IN_BUFFER_BD_ID)+0x8

        );
        release(control_packet_out_con_lock_id, 1);

        // now, receive back the virtual address base
        acquire_greater_equal(control_packet_in_con_lock_id, 1);
        uint32_t SHM_IN_bd_id_2_val = *control_packet_in_buf; // contains the virtual address base
        release(control_packet_in_prod_lock_id, 1);       
        


        acquire_greater_equal(control_packet_out_prod_lock_id, 1);
        *control_packet_out_buf = packet_flow_gen(
            0, // 0 since is from CT?
            PKT_CONTROL
        );
        *(control_packet_out_buf+1) = control_packet_gen(
            PKT_CONTROL_RES, 1, 0, get_SHM_bd_x_0_address(SHIM_OUT_BUFFER_BD_ID)+0x4 //TODO: for now

        );
        release(control_packet_out_con_lock_id, 1);

        // now, receive back the virtual address base
        acquire_greater_equal(control_packet_in_con_lock_id, 1);
        uint32_t SHM_OUT_bd_id_1_val = *control_packet_in_buf; // contains the virtual address base
        release(control_packet_in_prod_lock_id, 1);       
                
        

        acquire_greater_equal(control_packet_out_prod_lock_id, 1);
        *control_packet_out_buf = packet_flow_gen(
            0, // 0 since is from CT?
            PKT_CONTROL
        );
        *(control_packet_out_buf+1) = control_packet_gen(
            PKT_CONTROL_RES, 1, 0, get_SHM_bd_x_0_address(SHIM_OUT_BUFFER_BD_ID)+0x8 //TODO: for now

        );
        release(control_packet_out_con_lock_id, 1);

        // now, receive back the virtual address base
        acquire_greater_equal(control_packet_in_con_lock_id, 1);
        uint32_t SHM_OUT_bd_id_2_val = *control_packet_in_buf; // contains the virtual address base
        release(control_packet_in_prod_lock_id, 1);               




        acquire_greater_equal(res_buf_prod_lock_id,1);
        *res_buf = SHM_IN_bd_id_1_val;
        *(res_buf+1) = SHM_IN_bd_id_2_val;
        *(res_buf+2) = SHM_OUT_bd_id_1_val;
        *(res_buf+3) = SHM_OUT_bd_id_2_val;
        release(res_buf_con_lock_id, 1);


    }







}