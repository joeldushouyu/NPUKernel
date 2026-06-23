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






from aie.dialects.aiex import NpuDmaMemcpyNd


    

def enable_core_access_register(column:int, row:int):
    assert row >=2 and row < 6
    assert column >=0 and column < 8
    
    npu_maskwrite32(address=0x32038, column=column, row=row, value=0x1, mask=0x1)



def generate_packet_attribute(packet_type:int, packet_id:int):
    return Attribute.parse(f"#aie.packet_info<pkt_type = {packet_type}, pkt_id = {packet_id}>")


def vector_scalar_add(arch="npu2", trace_size:int=64*1024 ):
    
    
    #This is doing a simple vector-scalar add example, but to demonstrate the result of runtime fetching
    # trace_size are in byte
    
    single_in_out_vec_size = 1024
    
    total_in_out_vec_size = 4096
        

    dtype_in = np.dtype[bfloat16]    
    dtype_out = np.dtype[bfloat16]
    
    
    SHIM_0_control_packet_id = 8 #NOTEL need to be the same with host
    SHIM_0_control_response_id = 7
    #single CT for now
    @device(AIEDevice.npu2)
    def device_body():
        stack_size = 4096
        Shimtile_0_0 = tile(0,0)
        Shimtile_0_0.attributes["controlled_id"] = generate_packet_attribute(0, SHIM_0_control_packet_id)

        
        CT_0_2 = tile(0,2)


        
        CT_vec_in_ty = np.ndarray[ (single_in_out_vec_size,), dtype_in]
        CT_vec_out_ty = np.ndarray[ (single_in_out_vec_size, ), dtype_out]

        CT_control_packet_ty = np.ndarray[ (16,), np.dtype[np.uint32] ]
        
        
        link_o_name = "vector_scalar_add.o"
        vector_scalar_add_func = external_func(
            "vectorScalarAddOneBf16RuntimeFetch", inputs=[
                CT_vec_in_ty, CT_vec_in_ty,
                CT_vec_out_ty, CT_vec_out_ty,
                np.int32, np.int32,
                np.int32, np.int32,
                
                np.int32,
                np.int32,
                
                CT_control_packet_ty, CT_control_packet_ty,
                np.int32, np.int32,
                np.int32, np.int32,
                
                np.int32, np.int32,
                np.int32, np.int32,
                
                # relate to packet flow routing
                np.int32, np.int32,
                
                # The shimtile config for sendint the INPUT
                np.int32, np.int32
            ]
            
        )
        # data allocations for CT_0_2
        CT_in_buffer = [
            buffer(CT_0_2, datatype=CT_vec_in_ty, name="in_0"),
            buffer(CT_0_2, datatype=CT_vec_in_ty, name="in_1")
        ]
        CT_in_prod_lock = lock(CT_0_2, lock_id=0, init=2, sym_name="CT_0_2_in_prod_lock")
        CT_in_con_lock = lock(CT_0_2, lock_id=1, init=0, sym_name="CT_0_2_in_con_lock")


        
        CT_out_prod_lock  = lock(CT_0_2, lock_id=4, init=2, sym_name="CT_0_2_out_prod_lock")
        CT_out_con_lock = lock(CT_0_2, lock_id=5, init=0, sym_name="CT_0_2_out_con_lock")
        CT_out_buffer = [
            buffer(tile=CT_0_2, datatype=CT_vec_out_ty, name="out_0"),
            buffer(tile=CT_0_2, datatype=CT_vec_out_ty, name="out_1"),
            
        ]       
            
        CT_to_tile_control_buffer = buffer(CT_0_2, datatype=CT_control_packet_ty)
        control_packet_out_prod_lock = lock(CT_0_2, lock_id=6, init=1)
        control_packet_out_con_lock = lock(CT_0_2, lock_id=7, init=0)
        
        CT_from_tile_control_buffer = buffer(CT_0_2, datatype=CT_control_packet_ty)
        control_packet_in_prod_lock = lock(CT_0_2, lock_id=8, init=1)
        control_packet_in_con_lock = lock(CT_0_2, lock_id=9, init=0)
        
        
        CT_to_shimtile_control_bd_id = 10
        CT_to_shimtile_control_bd_port = 1
        CT_from_shimtile_control_bd_id = 11
        CT_from_shimtile_control_bd_port = 1 
        
        SHM_in_bd = 0
        SHM_in_MM2S_port = 0       
        @core(CT_0_2, link_o_name,  stack_size=stack_size )     
        def core_body():

            # assume we compute the result in a row base order
            # this need be in sync with runtimesequence on how it sends data to us
            for _ in range_(0xFFFFFFFF):
                # ping 
                vector_scalar_add_func(
                    CT_in_buffer[0], CT_in_buffer[1],
                    CT_out_buffer[0], CT_out_buffer[1],
                    constant(48+0), constant(48+1),
                    constant(48+4), constant(48+5),
                    constant(total_in_out_vec_size),
                    constant(single_in_out_vec_size),
                    
                    CT_to_tile_control_buffer, CT_from_tile_control_buffer,
                    constant(48+6), constant(48+7),
                    constant(48+8), constant(48+9),
                    
                    constant(CT_to_shimtile_control_bd_id), constant(CT_from_shimtile_control_bd_id),
                    constant(CT_to_shimtile_control_bd_port), constant(CT_from_shimtile_control_bd_port),
                    
                    constant(SHIM_0_control_packet_id), constant(SHIM_0_control_response_id),
                    constant(SHM_in_MM2S_port), constant(SHM_in_bd)
                )
                

        
        #CT Memtile logic: For now, don't do any data reordering on CT yet
        @mem(CT_0_2)
        def CT_0_2_dma_body(block):
            s0 = dma_start(DMAChannelDir.S2MM, 0, dest=block[1], chain=block[3])
            with block[1]:  # receive from MT
                use_lock(CT_in_prod_lock, LockAction.AcquireGreaterEqual, value=1)
                dma_bd(CT_in_buffer[0], offset=0, len=single_in_out_vec_size)
                use_lock(CT_in_con_lock, LockAction.Release, value=1)
                next_bd(block[2])
            with block[2]:
                use_lock(CT_in_prod_lock, LockAction.AcquireGreaterEqual, value=1)
                dma_bd(CT_in_buffer[1], offset=0, len=single_in_out_vec_size)
                use_lock(CT_in_con_lock, LockAction.Release, value=1)
                next_bd(block[1])
            with block[3]:
                s2 = dma_start(DMAChannelDir.MM2S, 0, dest=block[4], chain=block[6])
            with block[4]: 
                use_lock(CT_out_con_lock, LockAction.AcquireGreaterEqual, value=1)
                dma_bd(CT_out_buffer[0], offset=0, len=single_in_out_vec_size)
                use_lock(CT_out_prod_lock, LockAction.Release, value=1)
                next_bd(block[5])
            with block[5]:
                use_lock(CT_out_con_lock, LockAction.AcquireGreaterEqual, value=1)
                dma_bd(CT_out_buffer[1], offset=0, len=single_in_out_vec_size)
                use_lock(CT_out_prod_lock, LockAction.Release, value=1)
                next_bd(block[4])    
                
            with block[6]:
                # use to receive response from control packet
                s4 = dma_start(DMAChannelDir.S2MM, 1, dest=block[7], chain=block[8])
            with block[7]:
                use_lock(control_packet_in_prod_lock, LockAction.AcquireGreaterEqual, value=1)
                dma_bd(CT_from_tile_control_buffer, offset=0, len=1,
                       bd_id=CT_from_shimtile_control_bd_id)
                use_lock(control_packet_in_con_lock, LockAction.Release, value=1)
                next_bd(block[7])                  
            with block[8]:
                s3 =  dma_start(DMAChannelDir.MM2S, 1, dest=block[9], chain=block[10])
            with block[9]:
                # send control packet out
                use_lock(control_packet_out_con_lock, LockAction.AcquireGreaterEqual, value=1)
                #NOTE: the len is something changes dynamicaly
                dma_bd(CT_to_tile_control_buffer, offset=0, len=1, packet=(0, SHIM_0_control_packet_id),
                       bd_id=CT_to_shimtile_control_bd_id) 
                use_lock(control_packet_out_prod_lock, LockAction.Release, value=1)
                next_bd(block[9])             
                

            with block[10]:
                EndOp()
        
            
            

        IN_SHM_STR = "IN_SHM"
        OUT_SHM_STR = "OUT_SHM"
        memref.global_(IN_SHM_STR, T.memref( total_in_out_vec_size, T.bf16() ), sym_visibility="public")            
        memref.global_(OUT_SHM_STR, T.memref(total_in_out_vec_size, T.bf16()), sym_visibility="public")
        # for shimtile 0
        shim_dma_allocation(IN_SHM_STR, DMAChannelDir.MM2S, SHM_in_MM2S_port, 0)
        shim_dma_allocation(OUT_SHM_STR, DMAChannelDir.S2MM, 0, 0)
        
        flow(Shimtile_0_0, WireBundle.DMA, 0,CT_0_2, WireBundle.DMA, 0)
        flow(CT_0_2, WireBundle.DMA, 0,Shimtile_0_0, WireBundle.DMA, 0)

        packetflow(
            pkt_id=SHIM_0_control_response_id, 
            source=Shimtile_0_0, source_port=WireBundle.TileControl, source_channel=0,
            dest=CT_0_2, dest_port=WireBundle.DMA, dest_channel=1
        )
        packetflow(
            pkt_id=SHIM_0_control_packet_id,
            source=CT_0_2, source_port=WireBundle.DMA, source_channel=1,
            dest=Shimtile_0_0, dest_port=WireBundle.TileControl,dest_channel=0
        )
        
        

        if(trace_size):
            tiles_to_trace = [CT_0_2,CT_0_2] #TODO: also shimtile?
            trace_utils.configure_packet_tracing_flow(tiles_to_trace, Shimtile_0_0)


        @runtime_sequence(
            np.ndarray[(total_in_out_vec_size, ), dtype_in],
            np.ndarray[(total_in_out_vec_size, ), dtype_out]
        )
        def sequence(IN_param, OUT_param):
            pass
            # if(trace_size > 0):
            #     trace_utils.configure_packet_tracing_aie2(
            #         tiles_to_trace=tiles_to_trace,
            #         ddr_id=3,   # last in/out parameter(not just need to pass in host, did not define in sequence)
            #         shim =Shimtile_0_0,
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

            # #NOTE:
            # # first, pause this MM2S 0 or 1
            # npu_dma_memcpy_nd(
            #     metadata=IN_SHM_STR,
            #     bd_id=0,
            #     mem = IN_param,
            #     offsets = [0,0,0,0],
            #     sizes = [1,1,1, total_in_out_vec_size],
            #     strides = [0,0,0,1],
            # )
            

            # #NOTE: Can also add AXI Cache flag here
            # # At this point, Although the above bd_id is being configure successfully
            # # We purposefully disable the configuration
            
            
            # #NOTE: It is important to disable CT access until this point
            # enable_core_access_register(column=0, row=2)
            
            
            # npu_dma_memcpy_nd(
            #     metadata=OUT_SHM_STR,
            #     bd_id=1,
            #     mem = OUT_param,
            #     offsets = [0,0,0,0],
            #     sizes = [1,1,1, total_in_out_vec_size],
            #     strides = [0,0,0,1],
            #     issue_token=True
            # )
            # npu_dma_wait(OUT_SHM_STR)


with mlir_mod_ctx() as ctx:            
    vector_scalar_add()
    res = ctx.module.operation.verify()
    if res == True:
        print(ctx.module)
    else:
        print(res)