from re import L
from threading import stack_size
import numpy as np
import sys
from ml_dtypes import bfloat16

from aie.extras.context import mlir_mod_ctx
from pyparsing import col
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


from attention_CT import setup_CT_configure
from attention_MT import setup_MT_configure



def round_up(x, multiple):
    return ((x + multiple - 1) // multiple) * multiple


def matmul(arch="npu2", trace_size:int=0 ):
 
    trace_size = 2048*1024 # in byte
 
    
    
    
    #TODO: pass through parameter
    DH = 80    
    LQ = 64
    LK = 64
    
    


    SHIM_L_SEQ_logic = LQ*3
    SHIM_S_SEQ_logic =LK*3
    

    
    # mm config
    r = 8
    s = 8 
    t = 8

    # sanity checks

    assert DH%s == 0, "DH must be multiple of s"

    
    assert LQ%(2*r) == 0, "LQ must be multiple of 2 r"
    assert LK%(2*t) == 0, "LK must be multiple of 2 t"
    # multiple of 2 for better pipeline
    

    
    dtype_in = np.dtype[bfloat16]
    dtype_s = np.dtype[bfloat16]
    dtype_out = np.dtype[bfloat16]
    
    
    
    @device(AIEDevice.npu2)
    def device_body():
        stack_size = 3072
        Shimtile_0_0 =tile(0,0)
        Shimtile_1_0 =tile(1, 0)
        
        
        #TODO: need ping-pong on both k, v or not?
        CT_q_len = LQ*DH
        CT_k_len = LK*DH
        CT_v_len = LK*DH
        

        CT_O_len = CT_q_len
        
        CT_S_pij_len =  LQ*LK
        
        CT_lq_ty = np.ndarray[ (CT_q_len,), dtype_in ]
        CT_lk_ty = np.ndarray[ (CT_k_len,), dtype_in]
        CT_lv_ty = np.ndarray[(CT_v_len,), dtype_in]
        
        CT_S_pij_ty = np.ndarray[ (CT_S_pij_len  ,), dtype_s ]
        CT_O_ty = np.ndarray[ (CT_O_len,), dtype_out]
   
        ping_pong_ty = np.ndarray[(32,), np.dtype[np.int32]]

     
        link_o_name = f"window_attention_{LQ}_{LK}_mm_{r}_{s}_{t}_DH_{DH}.o"
        
        zero_int_array_func = external_func("zero_int32_array", inputs=[
            ping_pong_ty, np.int32
        ])
        attention_bf16_func = external_func("attention_bf16",inputs=[
            CT_lq_ty, CT_lq_ty,
            CT_lk_ty,
            CT_lv_ty,
            CT_S_pij_ty,
            CT_O_ty,
            ping_pong_ty
        ])
        
        
        CT_0_2= setup_CT_configure(
            row=2, col = 0,
            stack_size=stack_size,
            CT_lq_len=CT_q_len, CT_lk_len=CT_k_len, CT_lv_len=CT_v_len,
            CT_O_len=CT_O_len,
            CT_S_pij_ty=CT_S_pij_ty,
            CT_O_ty=CT_O_ty,
            CT_lq_ty=CT_lq_ty, CT_lk_ty=CT_lk_ty, CT_lv_ty=CT_lv_ty,
            ping_pong_ty=ping_pong_ty,
            link_o_name=link_o_name,
            zero_int_array_func=zero_int_array_func,
            attention_bf16_func=attention_bf16_func
        )

        NUM_OF_CT = 1
        MT_q_len_per_CT = LQ*DH
        MT_k_len_per_CT = LK*DH
        MT_v_len_per_CT = MT_k_len_per_CT
        MT_o_len_per_CT = LQ*DH 
        
        
        MT_q_len = MT_q_len_per_CT * NUM_OF_CT
        MT_k_len = MT_k_len_per_CT * NUM_OF_CT
        MT_v_len = MT_v_len_per_CT * NUM_OF_CT
        MT_o_len = MT_o_len_per_CT * NUM_OF_CT
        
        MT_q_ty = np.ndarray[(MT_q_len,), dtype_in]
        MT_k_v_ty = np.ndarray[(MT_k_len + MT_v_len,), dtype_in]

        MT_o_ty = np.ndarray[(MT_o_len,), dtype_out]



        MT_0_1 = setup_MT_configure(
            col=0,
            NUM_OF_CT=NUM_OF_CT,
            LQ=LQ,
            LK=LK,
            DH=DH,
            r=r,
            s=s,
            t=t,
            MT_q_ty=MT_q_ty,
            MT_k_v_ty=MT_k_v_ty,
            MT_o_ty=MT_o_ty,
            MT_q_len=MT_q_len,
            MT_k_len=MT_k_len,
            MT_v_len=MT_v_len,
            MT_o_len=MT_o_len,
            
            MT_o_len_per_CT= MT_o_len_per_CT,
            MT_q_len_per_CT=MT_q_len_per_CT,
            MT_k_v_len_per_CT= MT_k_len_per_CT + MT_v_len_per_CT
        )

        
        
        
        
        

        #round up to multiple
        SHIM_L_SEQ = round_up(SHIM_L_SEQ_logic, LQ*NUM_OF_CT)
        SHIM_S_SEQ = round_up(SHIM_S_SEQ_logic, LK)
        
        
        # shimtile, configure it for now
        memref.global_("Q_SHM", T.memref(SHIM_L_SEQ*DH, T.bf16()), sym_visibility="public")
        memref.global_("K_V_SHM", T.memref(SHIM_S_SEQ*DH*2, T.bf16()), sym_visibility="public")
        memref.global_("O_SHM", T.memref(SHIM_S_SEQ*SHIM_L_SEQ, T.bf16()), sym_visibility="public")
        memref.global_("S_SHM", T.memref(SHIM_S_SEQ*SHIM_L_SEQ, T.bf16()), sym_visibility="public")
        
        shim_dma_allocation("Q_SHM", DMAChannelDir.MM2S, 0,0)
        shim_dma_allocation("K_V_SHM", DMAChannelDir.MM2S, 1, 0)
        shim_dma_allocation("O_SHM", DMAChannelDir.S2MM, 0, 0)
        shim_dma_allocation("S_SHM", DMAChannelDir.S2MM, 1, 0)
        flow(Shimtile_0_0, WireBundle.DMA, 0, MT_0_1, WireBundle.DMA, 0)
        flow(Shimtile_0_0, WireBundle.DMA, 1,MT_0_1, WireBundle.DMA, 1)
        flow(MT_0_1, WireBundle.DMA, 0, Shimtile_0_0, WireBundle.DMA, 0)
        
        # send q,k,v
        flow(MT_0_1, WireBundle.DMA, 2, CT_0_2, WireBundle.DMA, 0)


        flow(CT_0_2, WireBundle.DMA, 0, MT_0_1, WireBundle.DMA, 2)
        
        #DEBUg
        flow(CT_0_2, WireBundle.DMA,1, Shimtile_0_0, WireBundle.DMA, 1)
        
        
        tiles_to_trace = []
        if(trace_size):
            tiles_to_trace = [CT_0_2,CT_0_2] #TODO: also shimtile?
            trace_utils.configure_packet_tracing_flow(tiles_to_trace, Shimtile_1_0)


        @runtime_sequence(
            np.ndarray[(SHIM_L_SEQ*DH,), dtype_in],
            np.ndarray[(2*SHIM_S_SEQ*DH,), dtype_in],
            np.ndarray[(SHIM_S_SEQ*SHIM_L_SEQ,), dtype_out]
        )
        def sequence(Q, KV, O):
            # for now, do a simple passthrough kernel?
            
            

            
            
            if(trace_size> 0):
                trace_utils.configure_packet_tracing_aie2(
                    tiles_to_trace=tiles_to_trace,
                    ddr_id=3,   # last in/out parameter(not just need to pass in host, did not define in sequence)
                    shim =Shimtile_1_0,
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
            
            
            
            # DEBUG_OFFSEt = LQ*LK
            DEBUG_OFFSEt = LQ*LK
            
            assert SHIM_L_SEQ == SHIM_S_SEQ

            for blocks_idx in range( (SHIM_L_SEQ//(NUM_OF_CT*LQ))  ):
                
                npu_dma_memcpy_nd(
                    metadata="Q_SHM",
                    bd_id=0,
                    mem=Q,
                    offsets=[0,0,0,  blocks_idx* (NUM_OF_CT*LQ)*DH ],
                    sizes= [1,1,1, (NUM_OF_CT*LQ)*DH],
                    strides=[0,0,0,1],

                )
                
                npu_dma_memcpy_nd(
                    metadata="K_V_SHM",
                    bd_id=1,
                    mem=KV,
                    offsets=[0,0,0, blocks_idx*(LK*DH)],
                    sizes= [1,1,1, LK*DH ],
                    strides=[0,0,0,1],
            
                )
                npu_dma_memcpy_nd(
                    metadata="K_V_SHM",
                    bd_id=2,
                    mem=KV,
                    offsets=[0,0,0,SHIM_S_SEQ*DH + blocks_idx*(LK*DH)],
                    sizes= [1,1,1, LK*DH],
                    strides=[0,0,0,1],

                )    
                
                
                # # receive in terminal
                # npu_dma_memcpy_nd(
                #     metadata="S_SHM",
                #     bd_id=4,
                #     mem=O,
                #     offsets=[0,0,0, 0],
                #     sizes=[1,1,1, DEBUG_OFFSEt],
                #     strides=[0,0,0,1],
                #     issue_token=True
                # )
                # npu_dma_wait("S_SHM")       
                            
                
                # receive in terminal
                npu_dma_memcpy_nd(
                    metadata="O_SHM",
                    bd_id=3,
                    mem=O,
                    offsets=[0,0,0, DEBUG_OFFSEt+ blocks_idx*((NUM_OF_CT*LQ)*DH)],
                    sizes=[1,1,1, (NUM_OF_CT*LQ)*DH],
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