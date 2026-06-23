
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "common.h"

#include <aie_api/aie.hpp>

#include "../sort.hpp"
#include "../mvm/mvm_bf16.hpp"
#include "../common_external.hpp"

#include "../NonLinear/lut_based_ops.h"
#include "gptossParam.hpp"



#include "../packet_control_gen.hpp"

uint32_t get_SHM_bd_virtual_address(
    // TODO: improve this, right now assume the lock is being added +48 already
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

    return SHM_bd_id_1_val;
}
template<bool issue_token>
void retrieveData(

    // TODO: improve this, right now assume the lock is being added +48 already
    uint32_t * control_packet_out_buf, uint32_t* control_packet_in_buf,
    const uint32_t control_packet_out_prod_lock_id, const uint32_t control_packet_out_con_lock_id,
    const uint32_t control_packet_in_prod_lock_id, const uint32_t control_packet_in_con_lock_id,
    
    // configure of this CT, aka bd_id and port of this CT
    const uint32_t CT_to_shimtile_control_bd_id, const uint32_t CT_from_shimtile_control_bd_id,
    const uint32_t CT_to_shimtile_control_bd_port, const uint32_t CT_from_shimtile_control_bd_port,

    // related to packet_flow routing
    const uint32_t SHIM_control_packet_id,

    const uint32_t SHM_MM2S_channel_idx, // 0 or 1
    const uint32_t SHM_bd_id,

    const uint32_t shim_bd_id_1_val, // base virtual address
    // specific to the stuff we send
    const uint32_t matrix_size_per_expert_in_bytes, const uint32_t expert_to_fetch, const uint32_t constant_offset_in_byte
    //constant_offset_in_byte could due to different matrix type, like gate, up, down

){


    const uint32_t address_offset =expert_to_fetch * matrix_size_per_expert_in_bytes+ constant_offset_in_byte; 
    control_Shimtile_transfer_with_packetflow_gen<issue_token>(
        shim_bd_id_1_val, matrix_size_per_expert_in_bytes/4, address_offset,  // div 4 due to 4 byte granduality

        control_packet_out_prod_lock_id, control_packet_out_con_lock_id,
        control_packet_out_buf, 

        CT_to_shimtile_control_bd_id, CT_to_shimtile_control_bd_port,
        SHIM_control_packet_id,
        
        SHM_MM2S_channel_idx, SHM_bd_id
    );


}


extern "C" {




    void select_top_k_with_index(
        bfloat16* top_k_data, //top_k_data buffer allocate multiple of 16(even if K_select< 16)
        
        bfloat16* vector_in,  //vector_in  allocate multliple of 16 (even if size <16)
        int32_t* index,   //Index buffer allocate multliple of 16 (even if K_select <16)
        int size, int K_select,
        uint32_t *SHIM_BD_1_VIRTUAL_ptr,
        // control packet related
        uint32_t * control_packet_out_buf, uint32_t* control_packet_in_buf,
        const uint32_t control_packet_out_prod_lock_id, const uint32_t control_packet_out_con_lock_id,
        const uint32_t control_packet_in_prod_lock_id, const uint32_t control_packet_in_con_lock_id,
        
        // configure of this CT, aka bd_id and port of this CT
        const uint32_t CT_to_shimtile_control_bd_id, const uint32_t CT_from_shimtile_control_bd_id,
        const uint32_t CT_to_shimtile_control_bd_port, const uint32_t CT_from_shimtile_control_bd_port,
        uint32_t request_down_project_lock,

        // buffer out to MOE

        bfloat16* down_projection_res_ptr, bfloat16* _mlp_out_buffer

    ) {
        // NOTE: parameterize this?
        constexpr uint32_t down_proj_res_prod_lock = 0;
        constexpr uint32_t down_proj_res_con_lock = 1;
        constexpr uint32_t mlp_out_prod_lock = 2;
        constexpr uint32_t mlp_out_con_lock = 3;

        _up_lock_acquire(M_SCORE_CON_LOCK, 1);

        // do not change data_ping_pong_flag value, only read
        bfloat16* cur_vector_ptr =vector_in;

        bubble_sort_largest_to_smallest_bf16_with_index(cur_vector_ptr, index, size);
        float exp_sum = 0.0;
        int k_select_ceil_16_multiple = (K_select + 16 -1)/16 *16;
        for(int i = 0; i <k_select_ceil_16_multiple; i+= 16 ){
            aie::vector<bfloat16, 16> top_16_vec = aie::load_v<16>(cur_vector_ptr+ i);

            aie::accum<accfloat, 16> exp_res_acc = getExpBf16(top_16_vec);
            aie::store_v((top_k_data + i), exp_res_acc.template to_vector<bfloat16>());

            for(int l = 0; l < 16 && (i + l) < K_select; l++){
                exp_sum += top_k_data[i + l];
            }

        }
        // normalize
        float inv_exp_sum = 1.0f/ exp_sum;
        
        for(int i = 0; i <K_select; i++ ){
            top_k_data[i]  = top_k_data[i] * inv_exp_sum;

        }

        //NOTE: need to be same with runtime sequence
        // RUNTIME sequence will set this lock to enable core to access its registers
        _lock_acquire(15, 1 );

        // at this point, start sending out the control packet to shimtiles
        // send out for MVM weight
        static uint32_t  SHIM_x_control_packet_id_list[4] = {SHIM_2_CONTROL_PKT, SHIM_3_CONTROL_PKT, SHIM_4_CONTROL_PKT, SHIM_5_CONTROL_PKT};
        static uint32_t  SHIM_x_control_respose_id_list[1] = { SHIM_5_CONTROL_RES_PKT};


        //assume set by

        *SHIM_BD_1_VIRTUAL_ptr = get_SHM_bd_virtual_address(

            control_packet_out_buf, control_packet_in_buf,
            control_packet_out_prod_lock_id, control_packet_out_con_lock_id,
            control_packet_in_prod_lock_id, control_packet_in_con_lock_id,
            CT_to_shimtile_control_bd_id, CT_from_shimtile_control_bd_id,
            CT_to_shimtile_control_bd_port, CT_from_shimtile_control_bd_port,
            SHIM_5_CONTROL_PKT, SHIM_5_CONTROL_RES_PKT,  // BIG assume, all MVM shm share same bo buffer
            SHIM_MM2S_PORT, SHIM_X_BD_ID
        );
        
        constexpr uint32_t COMMON_WEIGHT_OFFSET =(Q_WEIGHT_BYTE+K_WEIGHT_BYTE + V_WEIGHT_BYTE + O_WEIGHT_BYTE );
 
        for(int i = 0; i < K_select; i++){
            int expert_to_fetch = index[i];
            // // debug
            // if(i == 0){
            //     expert_to_fetch  = 5;
            // }else if(i == 1){
                
            //     expert_to_fetch = 9;
            // }else if(i == 2){
            //     expert_to_fetch = 6;
            // }else{
            //     expert_to_fetch = 18;
            // }

            // now request both gate, up, down
            retrieveData<true>(
                control_packet_out_buf, control_packet_in_buf,
                control_packet_out_prod_lock_id, control_packet_out_con_lock_id,
                control_packet_in_prod_lock_id, control_packet_in_con_lock_id,
                CT_to_shimtile_control_bd_id, CT_from_shimtile_control_bd_id,
                CT_to_shimtile_control_bd_port, CT_from_shimtile_control_bd_port,
                SHIM_x_control_packet_id_list[i], 
                SHIM_MM2S_PORT, SHIM_X_BD_ID,
                *SHIM_BD_1_VIRTUAL_ptr,
                GATE_UP_WEIGHT_BYTE_PER_EXPERT+DOWN_WEIGHT_BYTE_PER_EXPERT, expert_to_fetch, COMMON_WEIGHT_OFFSET  //div4 for 4 byte granduality
            );
        }

        _down_lock_acquire(request_down_project_lock, 1);



        _lock_acquire(down_proj_res_con_lock, 1); // lock belong to this CT
        _lock_acquire(mlp_out_prod_lock, 1);

        constexpr uint32_t vec_len  = 16;
        static_assert(MVM_INTERLEAVE_SIZE%vec_len == 0);

        bfloat16* mlp_out_ptr = (_mlp_out_buffer);
        for(int i = 0; i<  TOP_K*D_PADDED_FOUR_Q4NX_ROW; i+= TOP_K*MVM_INTERLEAVE_SIZE){

            for(int l = 0; l <MVM_INTERLEAVE_SIZE; l+=vec_len){
                aie::accum<accfloat, vec_len> acc_res = aie::zeros<accfloat, vec_len>();

                for(int k = 0; k < TOP_K; k++){
                    // The TOP_K expert down projection value are stacked interleved at MVM_INTERLEAVE_SIZE granduality
                    bfloat16* exp_ptr = down_projection_res_ptr + (k*MVM_INTERLEAVE_SIZE) +l + i;
                    aie::vector<bfloat16, vec_len> expert_down_val = aie::load_v<vec_len>(exp_ptr);
                    acc_res = aie::mac(acc_res,  top_k_data[k], expert_down_val );
                }


                aie::store_v(mlp_out_ptr, acc_res.template to_vector<bfloat16>());
                mlp_out_ptr += vec_len;
            }

        }

        _lock_release(mlp_out_con_lock, 1);
       _lock_release(down_proj_res_prod_lock, 1);
        
        _up_lock_release(M_SCORE_PROD_LOCK, 1);


    }

    void MVM_bf16_block_32_64_16_with_bias_slave(
        bfloat16* mat_in_ping, bfloat16* mat_in_pong,  
        bfloat16* vec_in,  // assume each buffer is store as 1xtotal_mat_col size already
        float* result_acc_ptr, 
        int32_t *input_ping_pong_flag // slave need to know which buffer of matrix_block to use
    ){
        constexpr int BLOCK_ROWS = EXPERT_BLOCK_ROWS;
        constexpr int BLOCK_COLS = EXPERT_BLOCK_COLS;
        constexpr int TILE_ROWS = EXPERT_BLOCK_TILE_ROWS;
        static_assert(BLOCK_ROWS%TILE_ROWS == 0);
        for(int row_idx = 0; row_idx< NUM_OF_EXPERT; row_idx += BLOCK_ROWS){

   
            for(int col_idx = 0; col_idx < D; col_idx += BLOCK_COLS){
                bfloat16* cur_mat_ptr;
                
         
                _up_lock_acquire(M_Prod_S_Con_LOCK);
                volatile int32_t current_input_ping_pong = *input_ping_pong_flag;             
                if(current_input_ping_pong == 0){
                    cur_mat_ptr  = mat_in_ping;
                }else{
                    cur_mat_ptr  = mat_in_pong;
                }                

                // here, release a lock to slave to signal the slave can process
                matvec_vectorized_Bf16_col_major<BLOCK_ROWS/2, BLOCK_COLS, TILE_ROWS>(
                    cur_mat_ptr + (BLOCK_ROWS/2)*BLOCK_COLS, // different for slave
                    vec_in+col_idx,
                    result_acc_ptr +BLOCK_ROWS/2     // different for slave
                );
                // here wait for slave to finish
                _up_lock_release(M_Con_S_Prod_LOCK);
            } // end of for col_idx
        }
    }




}