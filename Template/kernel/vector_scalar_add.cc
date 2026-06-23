




#define NOCPP


#include <stdint.h>
#include <stdlib.h>

#include <aie_api/aie.hpp>

#include "packet_control_gen.hpp"


void vectorScalarAddOneBf16(bfloat16* vec_in, bfloat16* vec_out,  int size) {
    for (int i = 0; i < size; i++) {
        vec_out[i] = vec_in[i] + bfloat16(1.0);
    }
}







extern "C"{
 
    

    void vectorScalarAddOneBf16RuntimeFetch(
        bfloat16* vec_in_ping, bfloat16* vec_in_pong,
        bfloat16* vec_out_ping, bfloat16* vec_out_pong,
        
        const int32_t vec_in_prod_lock_id, const int32_t vec_in_con_lock_id,
        const int32_t vec_out_prod_lock_id, const int32_t vec_out_con_lock_id,

        int total_vec_size,
        int size_per_ping_pong,


        uint32_t * control_packet_out_buf, uint32_t* control_packet_in_buf,
        const uint32_t control_packet_out_prod_lock_id, const uint32_t control_packet_out_con_lock_id,
        const uint32_t control_packet_in_prod_lock_id, const uint32_t control_packet_in_con_lock_id,
        
        // configure of this CT, aka bd_id and port of this CT
        const uint32_t CT_to_shimtile_control_bd_id, const uint32_t CT_from_shimtile_control_bd_id,
        const uint32_t CT_to_shimtile_control_bd_port, const uint32_t CT_from_shimtile_control_bd_port,

        // related to packet_flow routing
        const uint32_t SHIM_control_packet_id, const uint32_t SHIM_0_control_response_id,
    
        const uint32_t SHM_MM2S_channel_idx, // 0 or 1
        const uint32_t SHM_bd_id
    
    ){
        static_assert(sizeof(bfloat16) == 2, "bfloat16 size not 2 bytes");
        // first, get the virtual base address in BD_id0
        
        //configure dmab_bd_id to send only the 
        // control_packet_header read 

        constexpr const int test_val =get_CT_bd_x_0_address(10); 
        static_assert(test_val ==0x000001D140 );

        constexpr const int test_val2 =get_CT_bd_x_0_address(4); 
        static_assert(test_val2 ==0x000001D080 );        
        configure_BD_x_MM2S_y_dma_bd_len( 
            CT_to_shimtile_control_bd_id,
            CT_to_shimtile_control_bd_port, 1, 0);

        acquire_greater_equal(control_packet_out_prod_lock_id, 1);
        *control_packet_out_buf = control_packet_gen(
            SHIM_0_control_response_id, 1, 0, get_SHM_bd_x_0_address(SHM_bd_id)+0x4 //TODO: for now

        );
        release(control_packet_out_con_lock_id, 1);
        
        // now, receive back the virtual address base
        acquire_greater_equal(control_packet_in_con_lock_id, 1);
        uint32_t BD_0_1_val = *control_packet_in_buf;
        release(control_packet_in_prod_lock_id, 1);



        // now, send out the real request to shimtile to fetch data

        //NOTE: this assume total_vec_size is multuiple of size_per_ping_pong
        // Also assume total_vec_size/size_per_ping_pong is multiple of 2(ping-pong)

        int total_iter = total_vec_size/size_per_ping_pong;

        for(int i  = 0; i < total_iter; i+=2){


            // fetch the required data each time

            {


                uint32_t total_buffer_length_byte = sizeof(bfloat16)* total_vec_size;
                uint32_t address_offset = i*sizeof(bfloat16) * size_per_ping_pong; // for now, since we fetch all of it in one instruction

                control_Shimtile_transfer(
                    BD_0_1_val, total_buffer_length_byte, address_offset,

                    control_packet_out_prod_lock_id, control_packet_out_con_lock_id,
                    control_packet_out_buf, 

                    CT_to_shimtile_control_bd_id, CT_to_shimtile_control_bd_port,
                    SHIM_control_packet_id,
                    
                    SHM_MM2S_channel_idx, SHM_bd_id
                );

            }


            acquire_greater_equal(vec_in_con_lock_id, 1);
            acquire_greater_equal(vec_out_prod_lock_id, 1);

            vectorScalarAddOneBf16(
                vec_in_ping, vec_out_ping, size_per_ping_pong
            );
        

            release(vec_in_prod_lock_id, 1);
            release(vec_out_con_lock_id, 1);
            




            {


                uint32_t total_buffer_length_byte = sizeof(bfloat16)* total_vec_size;
                uint32_t address_offset = (i+1)*sizeof(bfloat16) * size_per_ping_pong; // for now, since we fetch all of it in one instruction

                control_Shimtile_transfer(
                    BD_0_1_val, total_buffer_length_byte, address_offset,

                    control_packet_out_prod_lock_id, control_packet_out_con_lock_id,
                    control_packet_out_buf, 

                    CT_to_shimtile_control_bd_id, CT_to_shimtile_control_bd_port,
                    SHIM_control_packet_id,
                    
                    SHM_MM2S_channel_idx, SHM_bd_id
                );

            }


        

            acquire_greater_equal(vec_in_con_lock_id, 1);
            acquire_greater_equal(vec_out_prod_lock_id, 1);


            vectorScalarAddOneBf16(
                vec_in_pong, vec_out_pong, size_per_ping_pong
            );

            release(vec_in_prod_lock_id, 1);
            release(vec_out_con_lock_id, 1);
            
        }

    }



}
