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
def round_up(x, multiple):
    return ((x + multiple - 1) // multiple) * multiple


def matmul(arch="npu2", trace_size:int=0 ):
 
    trace_size = 2048*1024 # in byte
    
    
    
    
    # For single head
    DK = 128
    DV = 128
    DQ = 128
    assert DK == DQ
    
    
    NUM_CT_PER_COLUMN = 4
    
    
    DV_chunk_per_CT = DV//NUM_CT_PER_COLUMN
    assert DV_chunk_per_CT%NUM_CT_PER_COLUMN == 0    
    
    assert DV==DK
    Q_K_V_size_bf16 = DQ + 2  # Plus two because each Q,K, V(padd) follow a float scalar(alpha, beta)     
    
    O_chunk_size = DV_chunk_per_CT

    dtype_S_chunk  = np.dtype[np.float32] # partial S in each CT
    dtype_Q_K_V = np.dtype[bfloat16]
    dtype_O = dtype_Q_K_V

    
    
    
    @device(AIEDevice.npu2)
    def device_body():
        stack_size = 8192
        Shimtile_0_0 =tile(0,0)



    
        CT_S_chunk_len = DV_chunk_per_CT * DK
        
        
        Q_K_V_size_bf16_align_32 = round_up(Q_K_V_size_bf16,32 )
        CT_Q_K_V_in_ty = np.ndarray[ (Q_K_V_size_bf16_align_32,), dtype_Q_K_V]
   
        
        CT_S_ty = np.ndarray[  (CT_S_chunk_len,), dtype_S_chunk]
        CT_O_ty = np.ndarray[ (DV_chunk_per_CT,), dtype_O]
        ping_pong_buffer_len = 32
        ping_pong_ty = np.ndarray[(ping_pong_buffer_len,), np.dtype[np.int32]]
        rtp_config_ty = np.ndarray[(32,), np.dtype[np.int32]]
        
        link_o_name = f"gate_delta_net_decode_{DQ}_{DK}_{DV}_{DV_chunk_per_CT}.o"
        gate_delta_net_decode_function_name = f"gate_delta_net_decode_{DQ}_{DK}_{DV}_{DV_chunk_per_CT}"  
        
        
        delta_net_decode_function = external_func(
            gate_delta_net_decode_function_name,
            inputs = [
                CT_S_ty, CT_S_ty,
                CT_Q_K_V_in_ty, CT_Q_K_V_in_ty,
                CT_Q_K_V_in_ty, CT_Q_K_V_in_ty,
                CT_Q_K_V_in_ty,CT_Q_K_V_in_ty,
                CT_O_ty,
                np.int32, ping_pong_ty
            ]
            
        )
        zero_int_func = external_func("zero_int32_array", inputs=[
            ping_pong_ty, np.int32
        ])


        CT_per_column = []
        CT_rtp_buffer_str_per_column = []
        CT_rtp_lock_per_column = []
        
        
        
        for row in range(NUM_CT_PER_COLUMN):
            CT_core, CT_lock, CT_rtp_str = setup_CT(
                row_idx= 2+row, col_idx = 0,stack_size=stack_size,
                delta_net_decode_function=delta_net_decode_function, zero_int_func=zero_int_func,
                link_o_name=link_o_name, 
                CT_Q_K_V_in_ty=CT_Q_K_V_in_ty, CT_S_ty=CT_S_ty, CT_O_ty=CT_O_ty,
                ping_pong_ty=ping_pong_ty, 
                rtp_config_ty=rtp_config_ty,
                ping_pong_buffer_size=ping_pong_buffer_len,
                actual_valid_qkv_data_size=Q_K_V_size_bf16
                
            )
            CT_per_column.append(CT_core)
            CT_rtp_lock_per_column.append(CT_lock)
            CT_rtp_buffer_str_per_column.append(CT_rtp_str)
        
                
                
                
        
        

        MT_S_size = DK* DV
        MT_S_block_ty = np.ndarray[ ( MT_S_size,), dtype_S_chunk]
        
        MT_O_size = DV
        MT_O_ty = np.ndarray[(MT_O_size,), dtype_O ]
        
        MT_0_1 = setup_MT(
            col_idx = 1,
            MT_S_size=MT_S_size,
            MT_O_size=MT_O_size,
            CT_S_chunk_size=CT_S_chunk_len,
            CT_O_chunk_size=DV_chunk_per_CT,
            MT_S_block_ty=MT_S_block_ty,
            MT_O_ty=MT_O_ty,
            NUM_CT_PER_COLUMN=NUM_CT_PER_COLUMN,
            DQ=DQ, DK=DK, DV=DV,
            DV_chunk=DV_chunk_per_CT
        )
    

        
    
        
        memref.global_("S_SHM", T.memref(DK*DV, T.i32()), sym_visibility="public")
        memref.global_("QKV_IN_SHM", T.memref(Q_K_V_size_bf16*3, T.bf16()  ), sym_visibility="public")
        memref.global_("O_SHM", T.memref(Q_K_V_size_bf16, T.bf16()  ), sym_visibility="public")
        SHIM_COL_IDX = 0
        shim_dma_allocation("S_SHM", DMAChannelDir.MM2S, 0, SHIM_COL_IDX)
        shim_dma_allocation("QKV_IN_SHM", DMAChannelDir.MM2S, 1, SHIM_COL_IDX)
        shim_dma_allocation("O_SHM", DMAChannelDir.S2MM, 0, SHIM_COL_IDX)
        
        
        
        
        # send the flow
        flow(Shimtile_0_0, WireBundle.DMA, 0, MT_0_1, WireBundle.DMA, 0)
        flow(MT_0_1, WireBundle.DMA, 0, Shimtile_0_0, WireBundle.DMA, 0) # S, Vecout
                
        # broadcast to all CT for q, k, v
        for ct_core in CT_per_column:
            flow(Shimtile_0_0, WireBundle.DMA, 1, ct_core, WireBundle.DMA, 1) # vec_in
        
        for row_idx in range(NUM_CT_PER_COLUMN):
            # offset of 1
            flow(MT_0_1, WireBundle.DMA, row_idx+1, CT_per_column[row_idx], WireBundle.DMA, 0) # send S to CT
            
            flow(CT_per_column[row_idx], WireBundle.DMA, 0, MT_0_1, WireBundle.DMA, row_idx+1)
            
        
        tiles_to_trace = []
        Shimtile_1_0 =tile(1, 0)        
        if(trace_size):
            tiles_to_trace = [CT_per_column[0],CT_per_column[0]] #TODO: also shimtile?
            trace_utils.configure_packet_tracing_flow(tiles_to_trace, Shimtile_0_0)


        NUM_HEAD = 4 #TODO: for now use a single head 
        

        @runtime_sequence(
            np.ndarray[(NUM_HEAD*MT_S_size,), dtype_S_chunk],
            np.ndarray[(NUM_HEAD * (3*Q_K_V_size_bf16),), dtype_Q_K_V],
            np.ndarray[(NUM_HEAD * (MT_O_size),), dtype_O]
        )
        def sequence(S, QKV_in, O_out):



            if(trace_size> 0):
                trace_utils.configure_packet_tracing_aie2(
                    tiles_to_trace=tiles_to_trace,
                    ddr_id=3,   # last in/out parameter(not just need to pass in host, did not define in sequence)
                    shim =Shimtile_0_0,
                    trace_size=trace_size//4, # beacuse need to be in 4byte si
                        coretile_events=[
                        CoreEvent.INSTR_EVENT_0,
                        CoreEvent.INSTR_EVENT_1,
                        CoreEvent.INSTR_VECTOR,
                        PortEvent(CoreEvent.PORT_RUNNING_0, 1, True),  # master(1)
                        # PortEvent(CoreEvent.PORT_RUNNING_1, 1, False),  # slave(1)
                        PortEvent(CoreEvent.PORT_RUNNING_2, 7, False),  # slave(1)                        
                        CoreEvent.INSTR_LOAD,
                        CoreEvent.INSTR_STORE,
                        CoreEvent.LOCK_STALL
                    ],
                    coremem_events=[
                        MemEvent.DMA_S2MM_0_STALLED_LOCK,
                        MemEvent.DMA_S2MM_1_STALLED_LOCK,
                        MemEvent.DMA_MM2S_0_STALLED_LOCK,
                        MemEvent.DMA_S2MM_0_START_TASK,
                        MemEvent.DMA_S2MM_0_FINISHED_BD,
                        MemEvent.DMA_MM2S_0_STREAM_BACKPRESSURE,
                        MemEvent.DMA_MM2S_0_MEMORY_STARVATION,
                        MemEvent.EDGE_DETECTION_EVENT_1,
                    ],                        
                    
                ) 

            for head_idx in range(NUM_HEAD):
                # send S
                npu_dma_memcpy_nd(
                    metadata="S_SHM",
                    bd_id=0,
                    mem=S,
                    offsets = [0,0,0,head_idx*MT_S_size],
                    sizes = [1,1,1, MT_S_size],    # assume S is already column major order
                    strides=[0,0,0,1],
                    issue_token=True
                )
                
                # send vecIn,
                npu_dma_memcpy_nd(
                    metadata="QKV_IN_SHM",
                    bd_id=1,
                    mem=QKV_in,
                    offsets=[0,0,0, head_idx*(3*Q_K_V_size_bf16)],
                    sizes= [1,1,1, 3*Q_K_V_size_bf16], # K, V, Q
                    strides=[0,0,0,1],
                    issue_token=True
                )
                
                npu_dma_wait("S_SHM")  
                npu_dma_wait("QKV_IN_SHM")
                # receive S to same buffer now
                npu_dma_memcpy_nd(
                    metadata="O_SHM",
                    bd_id=2,
                    mem=S,
                    offsets=[0,0,0,head_idx*MT_S_size],
                    sizes= [1,1,1, MT_S_size],
                    strides=[0,0,0,1],
                    issue_token=True
                )
                npu_dma_wait("O_SHM")  
                #receive O
                npu_dma_memcpy_nd(
                    metadata="O_SHM",
                    bd_id=3,
                    mem=O_out,
                    offsets=[0,0,0, head_idx*MT_O_size],
                    sizes= [1,1,1, MT_O_size],
                    strides=[0,0,0,1],
                    issue_token=True
                )
                

                npu_dma_wait("O_SHM")   

                        

with mlir_mod_ctx() as ctx:            
    matmul()
    res = ctx.module.operation.verify()
    if res == True:
        print(ctx.module)
    else:
        print(res)