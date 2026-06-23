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
    DH = 72    
    LQ = 32
    LK = 512
    
    

    USE_LOW_PRECISION = True
    SHIM_L_SEQ_logic =  LQ
    SHIM_S_SEQ_logic =LK*2
    

    
    # mm config
    r = 8
    s = 8 
    t = 8
    
    lq_internal = 32
    lk_lv_internal = 32
    
    
    # sanity checks

    assert LQ%lq_internal == 0 and LQ>=lq_internal, "LQ must be multiple of lq_internal and >= lq_internal"
    assert LK%lk_lv_internal == 0 and LK>=lk_lv_internal, "LK must be multiple of lk_v_internal and >= lk_v_internal"
    
    assert DH%s == 0, "DH must be multiple of s"

    
    assert lq_internal%(2*r) == 0, "lq_internal must be multiple of 2 r"
    assert lk_lv_internal%(2*t) == 0, "lk_v_internal must be multiple of 2 t"
    # multiple of 2 for better pipeline
    
    MT_KV_repeat:int = LQ//lq_internal
    

    
    dtype_in = np.dtype[bfloat16]
    dtype_s = np.dtype[bfloat16]
    dtype_out = np.dtype[bfloat16]
    
    dtype_acc = np.dtype[np.float32]
    
    
    @device(AIEDevice.npu2)
    def device_body():
        stack_size = 4096
        Shimtile_0_0 =tile(0,0)
        Shimtile_1_0 =tile(1, 0)
        
        
 

        
        CT_lq_internal_len = lq_internal*DH
        CT_lk_lv_internal_len = lk_lv_internal*DH
        
        CT_O_len = LQ*DH
        CT_S_pij_len = lq_internal*LK
        
        CT_lq_ty = np.ndarray[ (CT_lq_internal_len,), dtype_in ]
        CT_lk_lv_ty = np.ndarray[ (CT_lk_lv_internal_len,), dtype_in ]
        CT_S_pij_ty = np.ndarray[ (CT_S_pij_len,), dtype_s ]
        CT_O_ty = np.ndarray[ (CT_O_len,), dtype_acc ]
        
        rtp_config_ty = np.ndarray[(32,), np.dtype[np.int32]]
        ping_pong_ty = np.ndarray[(32,), np.dtype[np.int32]]

        if USE_LOW_PRECISION == False:
            link_o_name = f"attention_{LQ}_{LK}_{lq_internal}_{lk_lv_internal}_mm_{r}_{s}_{t}_DH_{DH}.o"
        else:
            link_o_name = f"attention_{LQ}_{LK}_{lq_internal}_{lk_lv_internal}_mm_{r}_{s}_{t}_DH_{DH}_LOW_PRECISION.o"
        
        zero_int_array_func = external_func("zero_int32_array", inputs=[
            ping_pong_ty, np.int32
        ])
        attention_bf16_func = external_func("attention_bf16",inputs=[
            CT_lq_ty, 
            CT_lk_lv_ty,CT_lk_lv_ty,
            CT_S_pij_ty,
            CT_O_ty,
            rtp_config_ty,
            ping_pong_ty
        ])
        
        
        CT_0_2, rtp_sync_lock, rtp_config_buffer = setup_CT_configure(
            row=2, col = 0,
            stack_size=stack_size,
            CT_lq_internal_len=CT_lq_internal_len,
            CT_lk_lv_internal_len=CT_lk_lv_internal_len,
            CT_O_len=CT_O_len,
            CT_S_pij_len=CT_S_pij_len,
            CT_lq_ty=CT_lq_ty,
            CT_lk_lv_ty=CT_lk_lv_ty,
            CT_S_pij_ty=CT_S_pij_ty,
            CT_O_ty=CT_O_ty,
            rtp_config_ty=rtp_config_ty,
            ping_pong_ty=ping_pong_ty,
            link_o_name=link_o_name,
            zero_int_array_func=zero_int_array_func,
            attention_bf16_func=attention_bf16_func
        )

        NUM_OF_CT = 1
        MT_q_len_per_CT = LQ*DH
        MT_q_len = MT_q_len_per_CT * NUM_OF_CT
        
        
        MT_k_len = LK*DH
        MT_v_len = MT_k_len
        MT_o_len_per_CT = LQ*DH 
        MT_o_len = MT_o_len_per_CT * NUM_OF_CT
        
        MT_q_ty = np.ndarray[(MT_q_len,), dtype_in]
        MT_k_v_ty = np.ndarray[ (MT_k_len + MT_v_len,), dtype_in]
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
            MT_KV_repeat=MT_KV_repeat,
            MT_q_len=MT_q_len,
            MT_k_len=MT_k_len,
            MT_v_len=MT_v_len,
            MT_o_len=MT_o_len,
            MT_o_len_per_CT=MT_o_len_per_CT,
            MT_q_len_per_CT=MT_q_len_per_CT,
            MT_q_ty=MT_q_ty,
            MT_k_v_ty=MT_k_v_ty,
            MT_o_ty=MT_o_ty,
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
        flow(Shimtile_0_0, WireBundle.DMA, 1,MT_0_1, WireBundle.DMA, 5)
        flow(MT_0_1, WireBundle.DMA, 4, Shimtile_0_0, WireBundle.DMA, 0)
        
        # send q
        flow(MT_0_1, WireBundle.DMA, 0, CT_0_2, WireBundle.DMA, 0)
        # send kv
        flow(MT_0_1, WireBundle.DMA, 5, CT_0_2, WireBundle.DMA, 1)
        flow(CT_0_2, WireBundle.DMA, 0, MT_0_1, WireBundle.DMA, 1)
        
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
            

            # write to the rtp buffe
            npu_rtp_write(f"rtp_config_buffer_{2}_{0}", 0, SHIM_S_SEQ_logic)
            npu_rtp_write(f"rtp_config_buffer_{2}_{0}", 1, SHIM_L_SEQ//NUM_OF_CT) #TODO: is this correct?     
            set_lock_value(rtp_sync_lock, value=1)
            
            # npu_dma_memcpy_nd(
            #     metadata="Q_SHM",
            #     bd_id=0,
            #     mem=Q,
            #     offsets=[0,0,0,0],
            #     sizes= [1,1,1, SHIM_L_SEQ*DH],
            #     strides=[0,0,0,1]
            # )
            
            # # send first kv
            # # TODO: change logic for mulitple k, v
            # for i in range(SHIM_S_SEQ//LK):
            #     npu_dma_memcpy_nd(
            #         metadata="K_V_SHM",
            #         bd_id=1,
            #         mem=KV,
            #         offsets=[0,0,0, i*(LK*DH)],
            #         sizes= [1,1,1, LK*DH ],
            #         strides=[0,0,0,1],
            #         issue_token=True
            #     )
            #     npu_dma_wait("K_V_SHM")
            #     npu_dma_memcpy_nd(
            #         metadata="K_V_SHM",
            #         bd_id=2,
            #         mem=KV,
            #         offsets=[0,0,0,SHIM_S_SEQ*DH + i*(LK*DH)],
            #         sizes= [1,1,1, LK*DH],
            #         strides=[0,0,0,1],
            #         issue_token=True
            #     )
            #     npu_dma_wait("K_V_SHM")         
            
            # # S_SEQ_DIV_LKV = SHIM_S_SEQ//LK
            # # KV_buffer_size = SHIM_S_SEQ*DH
                
            # # npu_dma_memcpy_nd(
            # #     metadata="K_V_SHM",
            # #     bd_id=1,
            # #     mem=KV,
            # #     offsets=[0,0,0,0],
            # #     sizes= [1,S_SEQ_DIV_LKV,    LK*DH,          LK*DH],
            # #     strides=[0,LK*DH,           KV_buffer_size,         1]
            # # )
            
                
            
        
            # # # receiv s
            # # npu_dma_memcpy_nd(
            # #     metadata="S_SHM",
            # #     bd_id=3,
            # #     mem=O,
            # #     offsets=[0,0,0,0],
            # #     # sizes=[1,1,1, SHIM_L_SEQ*SHIM_S_SEQ  ],
            # #     # strides=[0,0,0,1],
            # #     sizes=[   SHIM_L_SEQ//r     ,   SHIM_S_SEQ//t ,         r,      t],
            # #     strides=[      r*SHIM_S_SEQ,     t            ,         SHIM_S_SEQ,1],
            # #     issue_token=True
            # # )
            # # npu_dma_wait("S_SHM")

        
            # # # receiv m_i
            # # npu_dma_memcpy_nd(
            # #     metadata="S_SHM",
            # #     bd_id=3,
            # #     mem=O,
            # #     offsets=[0,0,0,0],
            # #     sizes=[1,1,1, LQ  ],
            # #     strides=[0,0,0,1],
            # #     issue_token=True
            # # )
            # # npu_dma_wait("S_SHM")

                    
            # # # receiv pij@v with force cast to bfloat16
            # # npu_dma_memcpy_nd(
            # #     metadata="S_SHM",
            # #     bd_id=3,
            # #     mem=O,
            # #     offsets=[0,0,0,0],
            # #     sizes=  [   SHIM_L_SEQ//r ,DH//t,  r ,t],
            # #     strides=[   r*DH          ,t,      DH,1],
            # #     issue_token=True
            # # )
            # # npu_dma_wait("S_SHM")



            # # receive in terminal
            # npu_dma_memcpy_nd(
            #     metadata="O_SHM",
            #     bd_id=2,
            #     mem=O,
            #     offsets=[0,0,0,LQ*LK],
            #     sizes=[1,1,1, SHIM_L_SEQ*DH],
            #     strides=[0,0,0,1],
            #     issue_token=True
            # )
            # npu_dma_wait("O_SHM")
            
            
            
            
            
            
            
            # DEBUG_OFFSEt = LQ*LK
            DEBUG_OFFSEt = LQ*LK

            if MT_KV_repeat == 1:
                for q_iter in range( (SHIM_L_SEQ//(NUM_OF_CT*LQ))  ):
                    
                    npu_dma_memcpy_nd(
                        metadata="Q_SHM",
                        bd_id=0,
                        mem=Q,
                        offsets=[0,0,0,  q_iter* (NUM_OF_CT*LQ)*DH ],
                        sizes= [1,1,1, (NUM_OF_CT*LQ)*DH],
                        strides=[0,0,0,1],
                        issue_token=True
                    )
                    
                    # send first kv
                    # TODO: change logic for mulitple k, v
                    for i in range(SHIM_S_SEQ//LK):
                        npu_dma_memcpy_nd(
                            metadata="K_V_SHM",
                            bd_id=1,
                            mem=KV,
                            offsets=[0,0,0, i*(LK*DH)],
                            sizes= [1,1,1, LK*DH ],
                            strides=[0,0,0,1],
                            issue_token=True
                        )
                        npu_dma_wait("K_V_SHM")
                        npu_dma_memcpy_nd(
                            metadata="K_V_SHM",
                            bd_id=2,
                            mem=KV,
                            offsets=[0,0,0,SHIM_S_SEQ*DH + i*(LK*DH)],
                            sizes= [1,1,1, LK*DH],
                            strides=[0,0,0,1],
                            issue_token=True
                        )
                        npu_dma_wait("K_V_SHM")         
                    npu_dma_wait("Q_SHM")
                    # receive in terminal
                    npu_dma_memcpy_nd(
                        metadata="O_SHM",
                        bd_id=3,
                        mem=O,
                        offsets=[0,0,0, DEBUG_OFFSEt+ q_iter*((NUM_OF_CT*LQ)*DH)],
                        sizes=[1,1,1, (NUM_OF_CT*LQ)*DH],
                        strides=[0,0,0,1],
                        issue_token=True
                    )
                    npu_dma_wait("O_SHM")       
                
            
            elif MT_KV_repeat >1:

                for q_iter in range( (SHIM_L_SEQ//(NUM_OF_CT*LQ))  ):
                            

                    # send first kv
                    # TODO: change logic for mulitple k, v
                    for i in range(SHIM_S_SEQ//LK):
                        
                        npu_dma_memcpy_nd(
                            metadata="Q_SHM",
                            bd_id=0,
                            mem=Q,
                            offsets=[0,0,0,  q_iter* (NUM_OF_CT*LQ)*DH ],
                            sizes= [1,1,1, (NUM_OF_CT*LQ)*DH],
                            strides=[0,0,0,1],
                            issue_token=True
                        )
                        npu_dma_wait("Q_SHM")                    
                        
                        npu_dma_memcpy_nd(
                            metadata="K_V_SHM",
                            bd_id=1,
                            mem=KV,
                            offsets=[0,0,0, i*(LK*DH)],
                            sizes= [1,1,1, LK*DH ],
                            strides=[0,0,0,1],
                            issue_token=True
                        )
                        npu_dma_wait("K_V_SHM")
                        npu_dma_memcpy_nd(
                            metadata="K_V_SHM",
                            bd_id=2,
                            mem=KV,
                            offsets=[0,0,0,SHIM_S_SEQ*DH + i*(LK*DH)],
                            sizes= [1,1,1, LK*DH],
                            strides=[0,0,0,1],
                            issue_token=True
                        )
                        npu_dma_wait("K_V_SHM")         

                    # receive in terminal
                    npu_dma_memcpy_nd(
                        metadata="O_SHM",
                        bd_id=3,
                        mem=O,
                        offsets=[0,0,0, DEBUG_OFFSEt+ q_iter*((NUM_OF_CT*LQ)*DH)],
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