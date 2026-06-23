from html import parser
from math import e
from re import L
from threading import stack_size
import numpy as np
import sys
from ml_dtypes import bfloat16

from aie.extras.context import mlir_mod_ctx
from pyparsing import C, col

from aie.dialects.aie import *
from aie.dialects.aiex import *
from aie.helpers.dialects.ext.scf import _for as range_
from aie.extras.dialects.ext.arith import constant, index_cast
from sympy import use


from aie.ir import *
from aie.ir import MemRefType, IndexType
from aie.dialects import arith, memref
from aie.dialects.memref import AllocaScopeOp

from aie.helpers.util import np_ndarray_type_to_memref_type
from aie.dialects.memref import alloc, store, alloca
from aie.extras import types as T

from aie.dialects.aiex import control_packet
from ctypes import addressof, c_size_t
from aie.extras.dialects.ext.memref import (
    MemRef,
    store as memref_store,
    load as memref_load,
    global_ as memref_global
)
import aie.utils.trace as trace_utils
from aie.utils.trace import PortEvent
from aie.utils.trace_events_enum import CoreEvent, MemEvent, ShimTileEvent, MemTileEvent

from MVM_q80_CT import setup_CT
from MVM_q80_MT import setup_MT
from MVM_q80_shim import get_shim_str
def round_up(x, multiple):
    return ((x + multiple - 1) // multiple) * multiple

import argparse
def matmul(
    Q4NX_Q80_ROW:int, Q4NX_Q80_COL:int, Q4NX_Q80_COL_STRIDE:int,
    vec_in_size:int, vector_out_size:int,
    CT_Per_Column:int, NUM_of_column:int,
    ENABLE_RMS_NORMALIZATION:int=0,
    arch="npu2", trace_size:int=0):
 
    trace_size = 2048*1024 # in byte
    Q80_DATA_GROUP = 32
    BYTE_PER_BFLOAT16 = 2
    
    assert Q4NX_Q80_ROW % Q4NX_Q80_COL_STRIDE == 0, "Q4NX_ROW must be multiple of Q4NX_COL_STRIDE"
    
    
    
    

    dtype_data_block_in  = np.dtype[np.int8]
    dtype_vec_in = np.dtype[bfloat16]
    dtype_vec_out = np.dtype[bfloat16]
    dtype_vec_acc = np.dtype[np.float32]
    

        
    
    @device(AIEDevice.npu2)
    def device_body():
        stack_size = 8192




        
        assert vec_in_size % Q4NX_Q80_COL ==0
        CT_vec_in_len = vec_in_size
        CT_data_block_size = BYTE_PER_BFLOAT16* Q4NX_Q80_ROW*(Q4NX_Q80_COL // Q80_DATA_GROUP) # the scale
        CT_data_block_size += Q4NX_Q80_ROW*Q4NX_Q80_COL  # the int8 data 
        CT_vec_out_len = Q4NX_Q80_ROW
        CT_acc_len = Q4NX_Q80_ROW
        
      
        CT_data_block_ty = np.ndarray[ (CT_data_block_size,), dtype_data_block_in]
        CT_vec_out_ty = np.ndarray[ (CT_vec_out_len,), dtype_vec_out]
        CT_acc_ty = np.ndarray[ (CT_acc_len,), dtype_vec_acc]
        ping_pong_ty = np.ndarray[(32,), np.dtype[np.int32]]
        rtp_config_ty = np.ndarray[(32,), np.dtype[np.int32]]
        
        if ENABLE_RMS_NORMALIZATION == 0:
            link_o_name = f"mvm_q80_{Q4NX_Q80_ROW}_{Q4NX_Q80_COL}_{Q4NX_Q80_COL_STRIDE}.o"
            mvm_function_name = f"MVM_q80_block_{Q4NX_Q80_ROW}_{Q4NX_Q80_COL}_{Q4NX_Q80_COL_STRIDE}"  
            CT_vec_in_ty = np.ndarray[ (CT_vec_in_len,), dtype_vec_in]
        else:
            link_o_name = f"mvm_q80_{vec_in_size}_rmsnorm_{Q4NX_Q80_ROW}_{Q4NX_Q80_COL}_{Q4NX_Q80_COL_STRIDE}.o"
            mvm_function_name = f"MVM_q80_{vec_in_size}_rmsnorm_block_{Q4NX_Q80_ROW}_{Q4NX_Q80_COL}_{Q4NX_Q80_COL_STRIDE}"
            CT_vec_in_ty = np.ndarray[ (CT_vec_in_len*2,), dtype_vec_in] # both vector_in and rms_norm_weights
        mvm_function = external_func(
            mvm_function_name,
            inputs = [
                CT_data_block_ty, CT_data_block_ty,
                CT_vec_in_ty,
                CT_vec_out_ty, CT_vec_out_ty,
                CT_acc_ty,
                rtp_config_ty,
                ping_pong_ty, ping_pong_ty
            ]
            
        )
        zero_int_1 = external_func("zero_int32_1", inputs=[
            ping_pong_ty
        ])


        CT_array = [   [] for _ in range(NUM_of_column)]# array of CT tiles of[num_col_tiles][num_row_tiles]
        CT_rtp_locks_array = [   [] for _ in range(NUM_of_column)]# array of CT tiles of[num_col_tiles][num_row_tiles]
        CT_rtp_config_buffer_strs_array = [   [] for _ in range(NUM_of_column)]# array of CT tiles of[num_col_tiles][num_row_tiles]
        for col_idx in range(NUM_of_column):
            for row_idx in range(CT_Per_Column):

                CT_core, CT_rtp_locks, CT_rtp_buf_str = setup_CT(
                    row_idx=row_idx+2, col_idx = col_idx,
                    stack_size=stack_size,
                    link_o_name=link_o_name,
                    mvm_function=mvm_function, zero_int_1=zero_int_1,
                    CT_data_block_ty=CT_data_block_ty,
                    CT_vec_in_ty=CT_vec_in_ty,
                    CT_vec_out_ty=CT_vec_out_ty,
                    CT_acc_ty=CT_acc_ty,
                    ping_pong_ty=ping_pong_ty,
                    rtp_config_ty=rtp_config_ty
                    
                )

                CT_array[col_idx].append(CT_core)
                CT_rtp_locks_array[col_idx].append(CT_rtp_locks)
                CT_rtp_config_buffer_strs_array[col_idx].append(CT_rtp_buf_str)

                
                

        # MT only use to distribute the datablock      
        MT_data_block_size = CT_Per_Column *   CT_data_block_size
        MT_vec_out_size = CT_Per_Column * CT_vec_out_len
                
        MT_data_block_ty = np.ndarray[ (MT_data_block_size,), dtype_data_block_in]
        MT_vec_out_ty = np.ndarray[(MT_vec_out_size,), dtype_vec_out] 
        
        
        MT_columns = []
        for col_idx in range(NUM_of_column):
        
            MT_core = setup_MT(
                col_idx = col_idx,
                MT_data_block_ty=MT_data_block_ty,
                MT_vec_out_ty=MT_vec_out_ty,
                CT_data_block_size=CT_data_block_size,
                CT_vec_out_len=CT_vec_out_len,
                NUM_CT_PER_COLUMN=CT_Per_Column
            )
            MT_columns.append(MT_core)
            
            
            
            
        
        A_ROW_SIZE = vector_out_size #2048+128 
        A_COL_SIZE = vec_in_size
        
        NUM_DATA_BLOCK = (A_ROW_SIZE//Q4NX_Q80_ROW) * (A_COL_SIZE//Q4NX_Q80_COL)
        
        assert A_ROW_SIZE% Q4NX_Q80_ROW == 0
        assert A_COL_SIZE== vec_in_size
        
                    
        shim_colmns = []
        data_shim_strs = []
        vec_in_shim_strs = []
        vec_out_shim_strs = []
        
        for shim_col_idx in range(NUM_of_column):   
            shim_core =tile(shim_col_idx,0) 
            shim_colmns.append(shim_core)
        
            DATA_SHIM_STR, VEC_IN_SHM_STR, VEC_OUT_SHIM_STR = get_shim_str(shim_col_idx)
        
            memref.global_(DATA_SHIM_STR, T.memref(NUM_DATA_BLOCK * CT_data_block_size, T.i8()), sym_visibility="public")
            memref.global_(VEC_IN_SHM_STR, T.memref(A_COL_SIZE, T.bf16()  ), sym_visibility="public")
            memref.global_(VEC_OUT_SHIM_STR, T.memref(A_ROW_SIZE, T.bf16()  ), sym_visibility="public")

            shim_dma_allocation(DATA_SHIM_STR, DMAChannelDir.MM2S, 0, shim_col_idx)
            shim_dma_allocation(VEC_IN_SHM_STR, DMAChannelDir.MM2S, 1, shim_col_idx)
            shim_dma_allocation(VEC_OUT_SHIM_STR, DMAChannelDir.S2MM, 0, shim_col_idx)
            
            
            data_shim_strs.append(DATA_SHIM_STR)
            vec_in_shim_strs.append(VEC_IN_SHM_STR)
            vec_out_shim_strs.append(VEC_OUT_SHIM_STR)
            
                    
            

        
        
        #NOTE: We want shimtile 0 to broadcast the input vector to all CTs

        for ct_col in range(NUM_of_column):
            for ct_row in range(CT_Per_Column):
                flow(shim_colmns[0], WireBundle.DMA, 1, CT_array[ct_col][ct_row], WireBundle.DMA, 1) # vec_in
        
        
        
        for col_idx in range(NUM_of_column):
        
        
            # send the flow
            flow(shim_colmns[col_idx], WireBundle.DMA, 0, MT_columns[col_idx], WireBundle.DMA, 0)

            flow(MT_columns[col_idx], WireBundle.DMA, 4, shim_colmns[col_idx], WireBundle.DMA, 0) # vec out
            
     
                
            flow(MT_columns[col_idx], WireBundle.DMA, 0, CT_array[col_idx][0], WireBundle.DMA, 0) # send datablock to CT_x2
            flow(MT_columns[col_idx], WireBundle.DMA, 1, CT_array[col_idx][1], WireBundle.DMA, 0) # send datablock to CT_x3
            flow(MT_columns[col_idx], WireBundle.DMA, 2, CT_array[col_idx][2], WireBundle.DMA, 0) # send datablock to CT_x4
            flow(MT_columns[col_idx], WireBundle.DMA, 3, CT_array[col_idx][3], WireBundle.DMA, 0) # send datablock to CT_x5
            
            
                        
            flow(CT_array[col_idx][0], WireBundle.DMA, 0, MT_columns[col_idx],WireBundle.DMA, 1 ) # receive vec_out from CT_x2
            flow(CT_array[col_idx][1], WireBundle.DMA, 0, MT_columns[col_idx],WireBundle.DMA, 2 ) # receive vec_out from CT_x3
            flow(CT_array[col_idx][2], WireBundle.DMA, 0, MT_columns[col_idx],WireBundle.DMA, 3 ) # receive vec_out from CT_x4
            flow(CT_array[col_idx][3], WireBundle.DMA, 0, MT_columns[col_idx],WireBundle.DMA, 4 ) # receive vec_out from CT_x5                                    
            
            
            
            

        # @runtime_sequence(
        #     np.ndarray[(NUM_DATA_BLOCK * CT_data_block_size,), dtype_data_block_in],
        #     np.ndarray[(A_COL_SIZE,), dtype_vec_in],
        #     np.ndarray[(A_ROW_SIZE,), dtype_vec_in]
        # )
        # def sequence(Data, VecIn, VecOut):
        #     # for now, do a simple passthrough kernel?
            
            
        #     assert A_ROW_SIZE %(NUM_CT_PER_COLUMN*Q4NX_ROW) ==0
            
        #     A_ROW_SIZE_DIV_Whole_Array =   A_ROW_SIZE//(NUM_CT_PER_COLUMN*Q4NX_ROW * TOTAL_COLUMN)
        #     A_ROW_SIZE_MOD_Whole_Array =   A_ROW_SIZE%(NUM_CT_PER_COLUMN*Q4NX_ROW * TOTAL_COLUMN)
        #     q4nx_row_count_per_columns = [    A_ROW_SIZE_DIV_Whole_Array for _ in range(TOTAL_COLUMN)]
            
        #     total_iterations = A_ROW_SIZE_DIV_Whole_Array
        #     if A_ROW_SIZE_MOD_Whole_Array >0:
        #         total_iterations +=1
                
        #     for col in range(TOTAL_COLUMN):
        #         if A_ROW_SIZE_MOD_Whole_Array >= (col+1)* (NUM_CT_PER_COLUMN*Q4NX_ROW):
        #             q4nx_row_count_per_columns[col] += 1
        #         else:
        #             pass
            
            
            
        #     for col_idx in range(TOTAL_COLUMN):
        #         for row_idx in range(NUM_CT_PER_COLUMN):
                    
        #             npu_rtp_write(CT_rtp_config_buffer_strs_array[col_idx][row_idx], 0, q4nx_row_count_per_columns[col_idx]*Q4NX_ROW  )
        #             npu_rtp_write(CT_rtp_config_buffer_strs_array[col_idx][row_idx], 1,   vec_in_size  )
        #             set_lock_value(CT_rtp_locks_array[col_idx][row_idx], 1)
                    
    
        #     _, vec_in_str, _ = get_shim_str(0)
        #     # send vecIn,
        #     npu_dma_memcpy_nd(
        #         metadata=vec_in_str,
        #         bd_id=0,
        #         mem=VecIn,
        #         offsets=[0,0,0, 0],
        #         sizes= [1,1,1, A_COL_SIZE],
        #         strides=[0,0,0,1],
        #         issue_token=False
        #     )
            
        #     bd_ping_pong_flag = [0 for _ in range(TOTAL_COLUMN)]
        #     out_bd_queue = [0 for _ in range(TOTAL_COLUMN)]
            
        #     for iteration_idx in range(total_iterations):
                
        #         for col_idx in range(TOTAL_COLUMN):
                    
                    
        #             if q4nx_row_count_per_columns[col_idx] > 0:
        #                 q4nx_row_count_per_columns[col_idx] -=1
        #                 vec_out_offset =   iteration_idx * TOTAL_COLUMN * (Q4NX_ROW*NUM_CT_PER_COLUMN) 
        #                 vec_out_offset += col_idx * (Q4NX_ROW*NUM_CT_PER_COLUMN)
                        
        #                 data_block_offset = iteration_idx * TOTAL_COLUMN *  ( NUM_CT_PER_COLUMN *     CT_data_block_size * (A_COL_SIZE//Q4NX_COL) )
        #                 data_block_offset += col_idx * ( NUM_CT_PER_COLUMN*     CT_data_block_size * (A_COL_SIZE//Q4NX_COL) )
                        
                        
        #                 data_str, _,  vec_out_str = get_shim_str(col_idx)
                        
                        
        #                 if out_bd_queue[col_idx] == 2:
        #                     npu_dma_wait(vec_out_str)         
        #                     out_bd_queue[col_idx] -=1
                        
        #                 if bd_ping_pong_flag[col_idx] == 0:
        #                     cur_data_bd = 1
        #                     cur_vec_out_bd = 2
        #                     bd_ping_pong_flag[col_idx] = 1
        #                 else:
        #                     cur_data_bd = 9
        #                     cur_vec_out_bd = 10
        #                     bd_ping_pong_flag[col_idx] = 0                        
                        
                        
        #                 # senc DATA,
        #                 npu_dma_memcpy_nd(
        #                     metadata=data_str,
        #                     bd_id=cur_data_bd,
        #                     mem=Data,
        #                     offsets=[0,0,0,  data_block_offset],
        #                     # sizes= [1,1,1, NUM_CT_PER_COLUMN*CT_data_block_size*(A_COL_SIZE//Q4NX_COL) ], #FIXME: correct data order 
        #                     # strides=[0,0,0,1],
                            
        #                     sizes = [   (A_COL_SIZE//Q4NX_COL) ,NUM_CT_PER_COLUMN                            ,CT_data_block_size//128, 128],
        #                     strides = [ CT_data_block_size    ,CT_data_block_size * (A_COL_SIZE//Q4NX_COL)  ,128,                      1]
                    
        #                 )
                        
        #                 #receive O
        #                 npu_dma_memcpy_nd(
        #                     metadata=vec_out_str,
        #                     bd_id=cur_vec_out_bd,
        #                     mem=VecOut,
        #                     offsets=[0,0,0, vec_out_offset],
        #                     sizes= [1,1,1, Q4NX_ROW*NUM_CT_PER_COLUMN ],
        #                     strides=[0,0,0,1],
        #                     issue_token=True
        #                 )
        #                 out_bd_queue[col_idx] +=1
                        
            
            
        #     max_wait_iteration = max(out_bd_queue)

        #     for _ in range(max_wait_iteration):
        #         for col_idx in range(TOTAL_COLUMN):
        #             if out_bd_queue[col_idx] > 0:
        #                 _, _,  vec_out_str = get_shim_str(col_idx)
        #                 npu_dma_wait(vec_out_str)         
        #                 out_bd_queue[col_idx] -=1

            
            
             
            # assert A_ROW_SIZE == Q4NX_ROW  # for now,
            
            # for k in range(A_ROW_SIZE//Q4NX_ROW):
            #     # senc DATA,
            #     npu_dma_memcpy_nd(
            #         metadata="DATA_SHM",
            #         bd_id=1,
            #         mem=Data,
            #         offsets=[0,0,0,  CT_data_block_size * (A_COL_SIZE//Q4NX_COL) * k ],
            #         sizes= [1,1,1, CT_data_block_size * (A_COL_SIZE//Q4NX_COL)],
            #         strides=[0,0,0,1],
            #         issue_token=True
            #     )
                
            #     #receive O
            #     npu_dma_memcpy_nd(
            #         metadata="VEC_OUT_SHM",
            #         bd_id=2,
            #         mem=VecOut,
            #         offsets=[0,0,0, Q4NX_ROW*k],
            #         sizes= [1,1,1, Q4NX_ROW],
            #         strides=[0,0,0,1],
            #         issue_token=True
            #     )
                
            #     npu_dma_wait("DATA_SHM")  
            #     npu_dma_wait("VEC_OUT_SHM")   
            # if(trace_size> 0):
            #     trace_utils.configure_packet_tracing_aie2(
            #         tiles_to_trace=tiles_to_trace,
            #         ddr_id=3,   # last in/out parameter(not just need to pass in host, did not define in sequence)
            #         shim =Shimtile_1_0,
            #         trace_size=trace_size//4, # beacuse need to be in 4byte si
            #             coretile_events=[
            #             CoreEvent.INSTR_EVENT_0,
            #             CoreEvent.INSTR_EVENT_1,
            #             CoreEvent.INSTR_VECTOR,
            #             PortEvent(CoreEvent.PORT_RUNNING_0, 1, True),  # master(1)
            #             # PortEvent(CoreEvent.PORT_RUNNING_1, 1, False),  # slave(1)
            #             PortEvent(CoreEvent.PORT_RUNNING_2, 7, False),  # slave(1)                        
            #             CoreEvent.INSTR_LOAD,
            #             CoreEvent.INSTR_STORE,
            #             CoreEvent.LOCK_STALL
            #         ],
            #         coremem_events=[
            #             MemEvent.DMA_S2MM_0_STALLED_LOCK,
            #             MemEvent.DMA_S2MM_1_STALLED_LOCK,
            #             MemEvent.DMA_MM2S_0_STALLED_LOCK,
            #             MemEvent.DMA_S2MM_0_START_TASK,
            #             MemEvent.DMA_S2MM_0_FINISHED_BD,
            #             MemEvent.DMA_MM2S_0_STREAM_BACKPRESSURE,
            #             MemEvent.DMA_MM2S_0_MEMORY_STARVATION,
            #             MemEvent.EDGE_DETECTION_EVENT_1,
            #         ],                        
                    
            #     ) 
            

                        

with mlir_mod_ctx() as ctx:  
    
    
    parser = argparse.ArgumentParser()
    parser.add_argument("arch",type=str)
    parser.add_argument("TRACE_SIZE",type=int)
    parser.add_argument("Q4NX_Q80_ROW",type=int)
    parser.add_argument("Q4NX_Q80_COL",type=int)
    parser.add_argument("Q4NX_Q80_COL_STRIDE",type=int)
    parser.add_argument("Vector_IN_SIZE",type=int)
    parser.add_argument("Vector_OUT_SIZE",type=int)
    parser.add_argument("NUM_CT_PER_COLUMN",type=int)
    parser.add_argument("NUM_OF_COLUMN",type=int)
    parser.add_argument("ENABLE_RMS_NORMALIZATION",type=int)
    args = parser.parse_args()
    
    
    
    
              
    matmul(
        Q4NX_Q80_ROW=args.Q4NX_Q80_ROW,
        Q4NX_Q80_COL=args.Q4NX_Q80_COL,
        Q4NX_Q80_COL_STRIDE=args.Q4NX_Q80_COL_STRIDE,
        vec_in_size=args.Vector_IN_SIZE,
        vector_out_size=args.Vector_OUT_SIZE,
        CT_Per_Column=args.NUM_CT_PER_COLUMN,
        NUM_of_column=args.NUM_OF_COLUMN,
        ENABLE_RMS_NORMALIZATION=args.ENABLE_RMS_NORMALIZATION,
        arch=args.arch,
        trace_size=args.TRACE_SIZE
    )
    res = ctx.module.operation.verify()
    if res == True:
        print(ctx.module)
    else:
        print(res)