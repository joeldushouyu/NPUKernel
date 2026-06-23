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

import argparse
def round_up(x, multiple):
    return ((x + multiple - 1) // multiple) * multiple


def matmul(
    Q4NX_ROW:int, Q4NX_COL:int, Q4NX_COL_STRIDE:int,
    vec_in_size:int, vector_out_size:int,
    CT_Per_Column:int, NUM_of_column:int,
    ENABLE_RMS_NORMALIZATION:int=0,
    NX_TYPE:str="",
    arch="npu2", trace_size:int=0 ):
 
    trace_size = 2048*1024 # in byte
    
    
    
    # MODEL SPECIFIC

    A_ROW_SIZE = vector_out_size
    
    assert CT_Per_Column == 1 
    assert NUM_of_column == 1 # for now  
  
    Q80_DATA_GROUP = 32
    BYTE_PER_BFLOAT16 = 2
    
    assert Q4NX_ROW % Q4NX_COL_STRIDE == 0, "Q4NX_ROW must be multiple of Q4NX_COL_STRIDE"
    
    
    
    

    dtype_data_block_in  = np.dtype[np.int8]
    dtype_vec_in = np.dtype[bfloat16]
    dtype_vec_out = np.dtype[bfloat16]
    dtype_vec_acc = np.dtype[np.float32]
    
    
    
    
    @device(AIEDevice.npu2)
    def device_body():
        stack_size = 4096
        Shimtile_0_0 =tile(0,0)



        
        assert vec_in_size % Q4NX_COL ==0
        CT_vec_in_len = vec_in_size
        
        if NX_TYPE == "Q80":
            CT_data_block_size = BYTE_PER_BFLOAT16* Q4NX_ROW*(Q4NX_COL // Q80_DATA_GROUP) # the scale
            CT_data_block_size += Q4NX_ROW*Q4NX_COL  # the int8 data 
        else:
            CT_data_block_size = 0
            raise NotImplementedError(f"Unsupported NX_TYPE {NX_TYPE}")
        CT_vec_out_len = Q4NX_ROW
        CT_acc_len = Q4NX_ROW
        
        CT_vec_in_ty = np.ndarray[ (CT_vec_in_len,), dtype_vec_in]
        CT_data_block_ty = np.ndarray[ (CT_data_block_size,), dtype_data_block_in]
        CT_vec_out_ty = np.ndarray[ (CT_vec_out_len,), dtype_vec_out]
        CT_acc_ty = np.ndarray[ (CT_acc_len,), dtype_vec_acc]
        ping_pong_ty = np.ndarray[(32,), np.dtype[np.int32]]
        rtp_config_ty = np.ndarray[(32,), np.dtype[np.int32]]
        
        if NX_TYPE == "Q80":
            link_o_name = f"mvm_q80_{Q4NX_ROW}_{Q4NX_COL}_{Q4NX_COL_STRIDE}.o"
            mvm_function_name = f"MVM_q80_block_{Q4NX_ROW}_{Q4NX_COL}_{Q4NX_COL_STRIDE}"  
        else:
            raise NotImplementedError(f"Unsupported NX_TYPE {NX_TYPE}")
        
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


        CT_0_2, CT_0_2_rtp_lock, CT_0_2_rtp_config_buffer_str = setup_CT(
            row_idx=2, col_idx = 0,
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
        
                
                
                
        NUM_CT_PER_COLUMN= 1 #TODO: this is for single CT implementation, so 
        
        # MT only use to distribute the datablock      
        MT_data_block_size = NUM_CT_PER_COLUMN *   CT_data_block_size
        MT_vec_out_size = NUM_CT_PER_COLUMN * CT_vec_out_len
                
        MT_data_block_ty = np.ndarray[ (MT_data_block_size,), dtype_data_block_in]
        MT_vec_out_ty = np.ndarray[(MT_vec_out_size,), dtype_vec_out] 
        
        MT_0_1 = setup_MT(
            col_idx = 1,
            MT_data_block_ty=MT_data_block_ty,
            MT_vec_out_ty=MT_vec_out_ty,
            CT_data_block_size=CT_data_block_size,
            CT_vec_out_len=CT_vec_out_len,
            NUM_CT_PER_COLUMN=NUM_CT_PER_COLUMN
        )
    

        
        

        A_COL_SIZE = vec_in_size
        
        NUM_DATA_BLOCK = (A_ROW_SIZE//Q4NX_ROW) * (A_COL_SIZE//Q4NX_COL)
        
        assert A_ROW_SIZE% Q4NX_ROW == 0
        assert A_COL_SIZE== vec_in_size
        
        
        memref.global_("DATA_SHM", T.memref(NUM_DATA_BLOCK * CT_data_block_size, T.i8()), sym_visibility="public")
        memref.global_("VEC_IN_SHM", T.memref(A_COL_SIZE, T.bf16()  ), sym_visibility="public")
        memref.global_("VEC_OUT_SHM", T.memref(A_ROW_SIZE, T.bf16()  ), sym_visibility="public")
        SHIM_COL_IDX = 0
        shim_dma_allocation("DATA_SHM", DMAChannelDir.MM2S, 0, SHIM_COL_IDX)
        shim_dma_allocation("VEC_IN_SHM", DMAChannelDir.MM2S, 1, SHIM_COL_IDX)
        shim_dma_allocation("VEC_OUT_SHM", DMAChannelDir.S2MM, 0, SHIM_COL_IDX)
        
        
        
        
        # send the flow
        flow(Shimtile_0_0, WireBundle.DMA, 0, MT_0_1, WireBundle.DMA, 0)
        flow(Shimtile_0_0, WireBundle.DMA, 1, CT_0_2, WireBundle.DMA, 1) # vec_in
        flow(MT_0_1, WireBundle.DMA, 4, Shimtile_0_0, WireBundle.DMA, 0) # vec out
        
        flow(MT_0_1, WireBundle.DMA, 0, CT_0_2, WireBundle.DMA, 0) # send datablock to CT_x2
        flow(CT_0_2, WireBundle.DMA, 0, MT_0_1,WireBundle.DMA, 1 ) # receive vec_out from CT_x2
        
        
        
        
        

        @runtime_sequence(
            np.ndarray[(NUM_DATA_BLOCK * CT_data_block_size,), dtype_data_block_in],
            np.ndarray[(A_COL_SIZE,), dtype_vec_in],
            np.ndarray[(A_ROW_SIZE,), dtype_vec_in]
        )
        def sequence(Data, VecIn, VecOut):
            # for now, do a simple passthrough kernel?
            
            rtp_0_val = (A_ROW_SIZE//(NUM_CT_PER_COLUMN*Q4NX_ROW))  *Q4NX_ROW
            npu_rtp_write(CT_0_2_rtp_config_buffer_str, 0,rtp_0_val   )
            npu_rtp_write(CT_0_2_rtp_config_buffer_str, 1, vec_in_size)
            set_lock_value(CT_0_2_rtp_lock, 1)
            
            # send vecIn,
            npu_dma_memcpy_nd(
                metadata="VEC_IN_SHM",
                bd_id=0,
                mem=VecIn,
                offsets=[0,0,0, 0],
                sizes= [1,1,1, A_COL_SIZE],
                strides=[0,0,0,1],
                issue_token=False
            )
            

            # senc DATA,
            npu_dma_memcpy_nd(
                metadata="DATA_SHM",
                bd_id=1,
                mem=Data,
                offsets=[0,0,0, 0],
                sizes= [1,1,1, CT_data_block_size *(A_ROW_SIZE//Q4NX_ROW) *(A_COL_SIZE//Q4NX_COL)],
                strides=[0,0,0,1],
                issue_token=True
            )
            
            #receive O
            npu_dma_memcpy_nd(
                metadata="VEC_OUT_SHM",
                bd_id=2,
                mem=VecOut,
                offsets=[0,0,0, 0],
                sizes= [1,1,1, A_ROW_SIZE],
                strides=[0,0,0,1],
                issue_token=True
            )
            
            npu_dma_wait("DATA_SHM")  
            npu_dma_wait("VEC_OUT_SHM")   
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
    parser.add_argument("Q4NX_ROW",type=int)
    parser.add_argument("Q4NX_COL",type=int)
    parser.add_argument("Q4NX_COL_STRIDE",type=int)
    parser.add_argument("Vector_IN_SIZE",type=int)
    parser.add_argument("Vector_OUT_SIZE",type=int)
    parser.add_argument("NUM_CT_PER_COLUMN",type=int)
    parser.add_argument("NUM_OF_COLUMN",type=int)
    parser.add_argument("ENABLE_RMS_NORMALIZATION",type=int)
    parser.add_argument("NX_TYPE", type=str, default="Q80")
    args = parser.parse_args()
        
    
    
    matmul(
        Q4NX_ROW= args.Q4NX_ROW,
        Q4NX_COL= args.Q4NX_COL,
        Q4NX_COL_STRIDE= args.Q4NX_COL_STRIDE,
        vec_in_size= args.Vector_IN_SIZE,
        vector_out_size= args.Vector_OUT_SIZE,
        CT_Per_Column= args.NUM_CT_PER_COLUMN,
        NUM_of_column= args.NUM_OF_COLUMN,
        ENABLE_RMS_NORMALIZATION= args.ENABLE_RMS_NORMALIZATION,
        NX_TYPE= args.NX_TYPE,
    )
    res = ctx.module.operation.verify()
    if res == True:
        print(ctx.module)
    else:
        print(res)