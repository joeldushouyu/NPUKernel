from re import L
from threading import stack_size
from anyio import Lock
import numpy as np
import sys
from ml_dtypes import bfloat16

from aie.extras.context import mlir_mod_ctx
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

def matmul(arch="npu2", trace_size:int=0, M:int=0, K:int=0, N:int=0, m=0,k=0,n=0 ):
    #HARDCODe for now
    # assert(arch=="npu2")
    # assert(M>0 and K>0 and N>0 and m >0 and k >0 and n >0)
    # dev = AIEDevice.npu2
    # total_row = 1 #TODO
    # total_col = 1
    
    #TODO:
    trace_size = 32*1024 # in byte
    IS_B_ROW_MAJOR = False
    OPTIMIZED_MODE = True
    
    M = 256
    K = 128
    N = 256
    
    if not OPTIMIZED_MODE:
        m = 64
        k=64
    else:
        m = 128
        k = 128
    n =64        
    r=8
    s=8
    t=8
    
    assert M%m == 0
    assert K%k == 0
    assert N%n == 0
    assert m %r == 0
    assert k %s == 0
    assert n %t == 0
    
    M_div_m = M//m
    K_div_k = K//k
    N_div_n = N//n
    
    #tiles is number of mxn this CT needs to produce for
    tiles = M_div_m * N_div_n
    
    dtype_in = np.dtype[bfloat16]    
    dtype_out = np.dtype[bfloat16]
    dtype_acc = np.dtype[np.float32]
    
    m_times_k = m*k
    m_times_n = m*n
    k_times_n = k*n
    
    A_sz = M * K
    B_sz = K * N
    C_sz = M * N
        
    #single CT for now
    
    @device(AIEDevice.npu2)
    def device_body():
        
        Shimtile_0_0 = tile(0,0)
        
        
        MT_0_1 = tile(0, 1)
        if not OPTIMIZED_MODE:
            CT_0_2 = tile(0,2)
        else:
            CT_0_2 = tile(0,2, allocation_scheme="basic-sequential")
        if not OPTIMIZED_MODE:
            CT_a_ty_len = m_times_k
            CT_out_ty_len = m_times_n             
        else:
            CT_a_ty_len = 16*k
            CT_out_ty_len = 32 
        CT_b_ty_len = k_times_n

        
        CT_a_ty = np.ndarray[ (CT_a_ty_len,), dtype_in]
        CT_b_ty = np.ndarray[ (CT_b_ty_len, ), dtype_in]
        CT_out_ty = np.ndarray[ (CT_out_ty_len, ), dtype_out]
        CT_acc_ty = np.ndarray[ (m_times_n, ), dtype_acc]
        
        ping_pong_ty = np.ndarray[(1,), np.dtype[np.int32]]
        #TODO: assume b is row major for now

        zero_int_1 = external_func("zero_int32_1", inputs=[
            ping_pong_ty
        ])
        
        mm_func = external_func("matmul_64_64_64_8_8_8_ping_pong_float_acc", inputs=[
            CT_a_ty, CT_a_ty, 
            CT_b_ty, CT_b_ty,
            CT_acc_ty,
            CT_out_ty,
            ping_pong_ty,
            np.int32, np.int32, np.int32,
            np.int32, np.int32, np.int32,
            np.int32
        ])
        mm_func_optimized = external_func("matmul_128_128_64_8_8_8_ping_pong_float_acc", inputs=[
            CT_a_ty, CT_a_ty,
            CT_b_ty,
            CT_acc_ty,
            CT_out_ty, CT_out_ty,
            ping_pong_ty,
            np.int32,
            np.int32, np.int32, 
            np.int32, np.int32,
            np.int32, np.int32
        ])
        mm_func_b_col = external_func("matmul_64_64_64_8_8_8_ping_pong_float_acc_col_major", inputs=[
            CT_a_ty, CT_a_ty, 
            CT_b_ty, CT_b_ty,
            CT_acc_ty,
            CT_out_ty,
            ping_pong_ty,
            np.int32, np.int32, np.int32,
            np.int32, np.int32, np.int32,
            np.int32
        ])
        mm_func_b_col_optimized = external_func("matmul_128_128_64_8_8_8_ping_pong_float_acc_col_major", inputs=[
            CT_a_ty, CT_a_ty,
            CT_b_ty,
            CT_acc_ty,
            CT_out_ty, CT_out_ty,
            ping_pong_ty,
            np.int32,
            np.int32, np.int32, 
            np.int32, np.int32,
            np.int32, np.int32
        ])        

        # data allocations for CT_0_2
        CT_a_buffer = [
            buffer(CT_0_2, datatype=CT_a_ty, name="in_a_0"),
            buffer(CT_0_2, datatype=CT_a_ty, name="in_a_1")
        ]
        CT_a_prod_lock = lock(CT_0_2, lock_id=0, init=2, sym_name="CT_0_2_a_prod_lock")
        CT_a_con_lock = lock(CT_0_2, lock_id=1, init=0, sym_name="CT_0_2_a_con_lock")
        ping_pong_buf = buffer(CT_0_2, datatype=ping_pong_ty)
        if not OPTIMIZED_MODE:
            CT_b_buffer = [
                buffer(CT_0_2, datatype=CT_b_ty, name="in_b_0"),
                buffer(CT_0_2, datatype=CT_b_ty, name="in_b_1")
            ]
            CT_b_prod_lock  = lock(CT_0_2, lock_id=2, init=2, sym_name="CT_0_2_b_prod_lock")
        else:
            CT_b_buffer = [
                buffer(CT_0_2, datatype=CT_b_ty, name="in_b_0")
            ]
            CT_b_prod_lock  = lock(CT_0_2, lock_id=2, init=1, sym_name="CT_0_2_b_prod_lock")
        CT_b_con_lock = lock(CT_0_2, lock_id=3, init=0, sym_name="CT_0_2_b_con_lock")
        
        CT_out_acc_buffer = [
            buffer(CT_0_2, datatype=CT_acc_ty, name="c_acc")
        ]
        
        if not OPTIMIZED_MODE:
            CT_out_prod_lock  = lock(CT_0_2, lock_id=4, init=1, sym_name="CT_0_2_out_prod_lock")
            CT_out_con_lock = lock(CT_0_2, lock_id=5, init=0, sym_name="CT_0_2_out_con_lock")
            CT_out_buffer = [
                buffer(tile=CT_0_2, datatype=CT_out_ty, name="out_0")
            ]
        else:
            CT_out_prod_lock  = lock(CT_0_2, lock_id=4, init=2, sym_name="CT_0_2_out_prod_lock")
            CT_out_con_lock = lock(CT_0_2, lock_id=5, init=0, sym_name="CT_0_2_out_con_lock")
            CT_out_buffer = [
                buffer(tile=CT_0_2, datatype=CT_out_ty, name="out_0"),
                buffer(tile=CT_0_2, datatype=CT_out_ty, name="out_1"),
                
            ]            
        if not OPTIMIZED_MODE:
            @core(CT_0_2, "mm.o", stack_size=2048 )     
            def core_body():
                zero_int_1(ping_pong_buf)    
                
                for _ in range_(0xFFFFFFFF):
                    # for _ in range_(tiles) if tiles > 1 else range(1):  # issue #1547
                    if IS_B_ROW_MAJOR:
                        mm_func(
                            CT_a_buffer[0], CT_a_buffer[1],
                            CT_b_buffer[0], CT_b_buffer[1],
                            CT_out_acc_buffer[0],
                            CT_out_buffer[0],
                            ping_pong_buf,
                            constant(K_div_k), constant(48+0), constant(48+1),
                            constant(48+2), constant(48+3), constant(48+4),
                            constant(48+5)
                        )
                    else:
                        mm_func_b_col(
                            CT_a_buffer[0], CT_a_buffer[1],
                            CT_b_buffer[0], CT_b_buffer[1],
                            CT_out_acc_buffer[0],
                            CT_out_buffer[0],
                            ping_pong_buf,
                            constant(K_div_k), constant(48+0), constant(48+1),
                            constant(48+2), constant(48+3), constant(48+4),
                            constant(48+5)
                        )
        else:
            @core(CT_0_2, "mm_optimize.o", stack_size=2048 )     
            def core_body():
                zero_int_1(ping_pong_buf)    
                
                for _ in range_(0xFFFFFFFF):
                    # for _ in range_(tiles) if tiles > 1 else range(1):  # issue #1547
                    if IS_B_ROW_MAJOR:
                        mm_func_optimized(
                            CT_a_buffer[0], CT_a_buffer[1],
                            CT_b_buffer[0], 
                            CT_out_acc_buffer[0],
                            CT_out_buffer[0], CT_out_buffer[1],
                            ping_pong_buf,
                            constant(K_div_k), 
                            constant(48+0), constant(48+1),
                            constant(48+2), constant(48+3), 
                            constant(48+4), constant(48+5)
                        )
                    else:
                        mm_func_b_col_optimized(
                            CT_a_buffer[0], CT_a_buffer[1],
                            CT_b_buffer[0], 
                            CT_out_acc_buffer[0],
                            CT_out_buffer[0], CT_out_buffer[1],
                            ping_pong_buf,
                            constant(K_div_k), 
                            constant(48+0), constant(48+1),
                            constant(48+2), constant(48+3), 
                            constant(48+4), constant(48+5)
                        )
            

        #CT Memtile logic: For now, don't do any data reordering on CT yet
        @mem(CT_0_2)
        def CT_0_2_dma_body(block):
            s0 = dma_start(DMAChannelDir.S2MM, 0, dest=block[1], chain=block[3])
            with block[1]:  # receive from MT
                use_lock(CT_a_prod_lock, LockAction.AcquireGreaterEqual, value=1)
                dma_bd(CT_a_buffer[0], offset=0, len=CT_a_ty_len)
                use_lock(CT_a_con_lock, LockAction.Release, value=1)
                next_bd(block[2])
            with block[2]:
                use_lock(CT_a_prod_lock, LockAction.AcquireGreaterEqual, value=1)
                dma_bd(CT_a_buffer[1], offset=0, len=CT_a_ty_len)
                use_lock(CT_a_con_lock, LockAction.Release, value=1)
                next_bd(block[1])
            if not OPTIMIZED_MODE:
                with block[3]:
                    s1 = dma_start(DMAChannelDir.S2MM, 1, dest=block[4], chain=block[6])
                with block[4]:
                    use_lock(CT_b_prod_lock, LockAction.AcquireGreaterEqual, value=1)
                    dma_bd(CT_b_buffer[0], offset=0, len=CT_b_ty_len)
                    use_lock(CT_b_con_lock, LockAction.Release, value=1)
                    next_bd(block[5])
                with block[5]:
                    use_lock(CT_b_prod_lock, LockAction.AcquireGreaterEqual, value=1)
                    dma_bd(CT_b_buffer[1], offset=0, len=CT_b_ty_len)                
                    use_lock(CT_b_con_lock, LockAction.Release, value=1)
                    next_bd(block[4])
                with block[6]:
                    s2 = dma_start(DMAChannelDir.MM2S, 0, dest=block[7], chain=block[8])
                with block[7]: #For now, do not do any reorder at CT yet
                    use_lock(CT_out_con_lock, LockAction.AcquireGreaterEqual, value=1)
                    dma_bd(CT_out_buffer[0], offset=0, len=CT_out_ty_len)
                    use_lock(CT_out_prod_lock, LockAction.Release, value=1)
                    next_bd(block[7])
                with block[8]:
                    EndOp()
            else:
                with block[3]:
                    s1 = dma_start(DMAChannelDir.S2MM, 1, dest=block[4], chain=block[5])
                with block[4]:
                    use_lock(CT_b_prod_lock, LockAction.AcquireGreaterEqual, value=1)
                    dma_bd(CT_b_buffer[0], offset=0, len=CT_b_ty_len)
                    use_lock(CT_b_con_lock, LockAction.Release, value=1)
                    next_bd(block[4])
                with block[5]:
                    s2 = dma_start(DMAChannelDir.MM2S, 0, dest=block[6], chain=block[8])
                with block[6]: #For now, do not do any reorder at CT yet
                    use_lock(CT_out_con_lock, LockAction.AcquireGreaterEqual, value=1)
                    dma_bd(CT_out_buffer[0], offset=0, len=CT_out_ty_len)
                    use_lock(CT_out_prod_lock, LockAction.Release, value=1)
                    next_bd(block[7])
                with block[7]:
                    use_lock(CT_out_con_lock, LockAction.AcquireGreaterEqual, value=1)
                    dma_bd(CT_out_buffer[1], offset=0, len=CT_out_ty_len)
                    use_lock(CT_out_prod_lock, LockAction.Release, value=1)
                    next_bd(block[6])                    
                with block[8]:
                    EndOp()
            
            
            
        MT_a_ty_len = m_times_k
        MT_b_ty_len = k_times_n
        MT_out_ty_len = m_times_n
        MT_a_ty =  np.ndarray[ (MT_a_ty_len,), dtype_in]
        MT_b_ty = np.ndarray[ (MT_b_ty_len,), dtype_in]
        MT_out_ty = np.ndarray[(MT_out_ty_len,), dtype_out]
                                
        # define the buffer at MT for 
        MT_a_buffer = [
            buffer(MT_0_1, datatype=MT_a_ty),
            buffer(MT_0_1, datatype=MT_a_ty),
        ]
        MT_a_prod_lock = lock(MT_0_1, lock_id=0, init=2)
        MT_a_con_lock = lock(MT_0_1, lock_id=1, init=0)
        
        MT_b_buffer = [
            buffer(MT_0_1, datatype=MT_b_ty), 
            buffer(MT_0_1, datatype=MT_b_ty),
        ]
        MT_b_prod_lock = lock(MT_0_1, lock_id=2, init=2)
        MT_b_con_lock = lock(MT_0_1, lock_id=3, init=0)
        
        MT_out_buffer = [
            buffer(MT_0_1, datatype=MT_out_ty), 
            buffer(MT_0_1, datatype=MT_out_ty),
        ]
        MT_out_prod_lock = lock(MT_0_1, lock_id=4, init=2)
        MT_out_con_lock = lock(MT_0_1, lock_id=5, init=0)
        
        #Memtile logic
        
        @memtile_dma(MT_0_1)    
        def Memtile_0_1_dma_body(block):
            s0 = dma_start(DMAChannelDir.S2MM, 0, dest=block[1], chain=block[3])
            # simply receive data from Shimtile
            with block[1]:
                use_lock(MT_a_prod_lock, LockAction.AcquireGreaterEqual, value=1)
                dma_bd(MT_a_buffer[0], offset=0, len=MT_a_ty_len)
                use_lock(MT_a_con_lock, LockAction.Release, value=1)
                next_bd(block[2])
            with block[2]:
                use_lock(MT_a_prod_lock, LockAction.AcquireGreaterEqual, value=1)
                dma_bd(MT_a_buffer[1], offset=0, len=MT_a_ty_len)
                use_lock(MT_a_con_lock, LockAction.Release, value=1)
                next_bd(block[1])
            with block[3]:
                s1 = dma_start(DMAChannelDir.MM2S, 0, dest=block[4], chain=block[6])
            # when sending, MT reorder mxk block to mutliple rxs blocks
            with block[4]:
                use_lock(MT_a_con_lock, LockAction.AcquireGreaterEqual, value=1)
                dma_bd(MT_a_buffer[0], offset=0, len=MT_a_ty_len,
                       dimensions=[(m//r, r*k ), (k//s, s), (r, k), (s,1)  ])
                use_lock(MT_a_prod_lock, LockAction.Release, value=1)
                next_bd(block[5])
            with block[5]:
                use_lock(MT_a_con_lock, LockAction.AcquireGreaterEqual, value=1)
                dma_bd(MT_a_buffer[1], offset=0, len=MT_a_ty_len,
                       dimensions=[(m//r, r*k ), (k//s, s), (r, k), (s,1)  ])
                use_lock(MT_a_prod_lock, LockAction.Release, value=1)
                next_bd(block[4])
            with block[6]:
                s2 = dma_start(DMAChannelDir.S2MM, 1, dest=block[7], chain=block[9])
            with block[7]:
                use_lock(MT_b_prod_lock, LockAction.AcquireGreaterEqual, value=1)
                dma_bd(MT_b_buffer[0], offset=0, len=MT_b_ty_len)
                use_lock(MT_b_con_lock, LockAction.Release, value=1)
                next_bd(block[8])
            with block[8]:
                use_lock(MT_b_prod_lock, LockAction.AcquireGreaterEqual, value=1)
                dma_bd(MT_b_buffer[1], offset=0, len=MT_b_ty_len)
                use_lock(MT_b_con_lock, LockAction.Release, value=1)
                next_bd(block[7])
            with block[9]:
                s3 = dma_start(DMAChannelDir.MM2S, 1, dest=block[10], chain=block[12])
            with block[10]:
                use_lock(MT_b_con_lock, LockAction.AcquireGreaterEqual, value=1)
                if IS_B_ROW_MAJOR:
                    dma_bd(MT_b_buffer[0], offset=0, len=MT_b_ty_len,
                            dimensions=[ (k//s, s*n), (n//t, t), (s,n), (t,1) ]
                        )
                else:
                    dma_bd(MT_b_buffer[0], offset=0, len=MT_b_ty_len,
                            dimensions=[ (n//t, t*k), (k//s, s), (t,k), (s,1) ]
                        )
                use_lock(MT_b_prod_lock, LockAction.Release, value=1)
                next_bd(block[11])
            with block[11]:
                use_lock(MT_b_con_lock, LockAction.AcquireGreaterEqual, value=1)
                if IS_B_ROW_MAJOR:
                    dma_bd(MT_b_buffer[1], offset=0, len=MT_b_ty_len,
                            dimensions=[ (k//s, s*n), (n//t, t), (s,n), (t,1) ]
                        )
                else:
                    dma_bd(MT_b_buffer[1], offset=0, len=MT_b_ty_len,
                            dimensions=[ (n//t, t*k), (k//s, s), (t,k), (s,1) ]
                        )
                use_lock(MT_b_prod_lock, LockAction.Release, value=1)
                next_bd(block[10])
            with block[12]:
                #Receive from CT, for now, just do directy receive
                s4 = dma_start(DMAChannelDir.S2MM, 2, dest=block[13], chain=block[15])
            with block[13]:
                use_lock(MT_out_prod_lock, LockAction.AcquireGreaterEqual, value=1)
                dma_bd(MT_out_buffer[0], offset=0, len=MT_out_ty_len)
                use_lock(MT_out_con_lock, LockAction.Release, value=1)
                next_bd(block[14])
            with block[14]:
                use_lock(MT_out_prod_lock, LockAction.AcquireGreaterEqual, value=1)
                dma_bd(MT_out_buffer[1], offset=0, len=MT_out_ty_len)
                use_lock(MT_out_con_lock, LockAction.Release, value=1)
                next_bd(block[13])
            with block[15]:
                s5 = dma_start(DMAChannelDir.MM2S, 2, dest=block[16], chain=block[18])
            with block[16]:
                #TODO: attempt this in CT?
                # the MT_out block receiverd are mxn but in rxt small blocks
                # when sending, regroup it back to mxn blocks
                use_lock(MT_out_con_lock, LockAction.AcquireGreaterEqual, value=1)
                dma_bd(MT_out_buffer[0], offset=0, len=MT_out_ty_len,
                       dimensions=[(m // r, r * n),(r, t), (n // t, r * t), (t, 1), ])
                use_lock(MT_out_prod_lock, LockAction.Release, value=1)
                next_bd(block[17])
            with block[17]:
                use_lock(MT_out_con_lock, LockAction.AcquireGreaterEqual, value=1)
                dma_bd(MT_out_buffer[1], offset=0, len=MT_out_ty_len,
                       dimensions=[(m // r, r * n),(r, t), (n // t, r * t), (t, 1), ])
                use_lock(MT_out_prod_lock, LockAction.Release, value=1)
                next_bd(block[16])      
            with block[18]:
                EndOp()
        
        
        
        memref.global_("A_SHM", T.memref( A_sz, T.bf16() ), sym_visibility="public")            
        memref.global_("B_SHM", T.memref( B_sz, T.bf16()), sym_visibility="public" ) # result out
        memref.global_("C_SHM", T.memref(C_sz, T.bf16()), sym_visibility="public")
        # for shimtile 0
        shim_dma_allocation("A_SHM", DMAChannelDir.MM2S, 0, 0)
        shim_dma_allocation("B_SHM", DMAChannelDir.MM2S, 1,0)
        shim_dma_allocation("C_SHM", DMAChannelDir.S2MM, 0, 0)
        
        flow(Shimtile_0_0, WireBundle.DMA, 0,MT_0_1, WireBundle.DMA, 0)
        flow(Shimtile_0_0, WireBundle.DMA, 1,MT_0_1, WireBundle.DMA,1)
        flow(MT_0_1, WireBundle.DMA, 0, CT_0_2, WireBundle.DMA, 0)
        flow(MT_0_1, WireBundle.DMA, 1, CT_0_2, WireBundle.DMA, 1)
        flow(CT_0_2, WireBundle.DMA, 0, MT_0_1, WireBundle.DMA, 2)
        flow(MT_0_1, WireBundle.DMA, 2, Shimtile_0_0, WireBundle.DMA, 0)

        if(trace_size):
            tiles_to_trace = [CT_0_2,CT_0_2] #TODO: also shimtile?
            trace_utils.configure_packet_tracing_flow(tiles_to_trace, Shimtile_0_0)

        
        @runtime_sequence(
            np.ndarray[(A_sz, ), dtype_in],
            np.ndarray[(B_sz, ), dtype_in],
            np.ndarray[(C_sz, ), dtype_out]
        )
        def sequence(A,B,C):
            
            if(trace_size > 0):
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

            C_task_Stack = []
            for i in range(M_div_m):
                if len(C_task_Stack) == 2:
                    npu_dma_wait("C_SHM")
                    C_task_Stack.pop(0)
                
                A_offset = i*(m*K)
                C_offset = i*m*N
                
                npu_dma_memcpy_nd(
                    metadata="A_SHM",
                    bd_id=0 if i %2 == 0 else 8,
                    mem=A,
                    offsets = [0,0,0,A_offset],
                    sizes= [ N_div_n, K_div_k, m, k],
                    strides=[0,       k,       K, 1]
                    
                )

                if IS_B_ROW_MAJOR:
                    npu_dma_memcpy_nd(
                        metadata="B_SHM",
                        bd_id=1 if i %2 == 0 else 9,
                        mem=B,
                        offsets=[0, 0, 0, 0],
                        sizes=[1,   N_div_n,       K,      n], 
                        strides=[0, n,             N,     1],
                    )
                else:
                  npu_dma_memcpy_nd(
                        metadata="B_SHM",
                        bd_id=1 if i %2 == 0 else 9,
                        mem=B,
                        offsets=[0, 0, 0, 0],
                        sizes=[N_div_n,   K_div_k,       n,      k], 
                        strides=[n*K,     k,             K,     1],
                    )
                npu_dma_memcpy_nd(
                    metadata="C_SHM",
                    bd_id=2 if i %2 == 0 else 10,
                    mem=C,
                    offsets=[0, 0, 0, C_offset],
                    sizes= [ 1,       N_div_n,       m, n],
                    strides=[0,       n,       N, 1],
                    issue_token = True
                )
                
                # npu_dma_wait("C_SHM")
                C_task_Stack.append(0)

            for i in range(len(C_task_Stack)):
                npu_dma_wait("C_SHM")
            

with mlir_mod_ctx() as ctx:            
    matmul()
    res = ctx.module.operation.verify()
    if res == True:
        print(ctx.module)
    else:
        print(res)