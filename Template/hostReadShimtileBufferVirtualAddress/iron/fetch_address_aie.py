from typing import ValuesView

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



def generate_packet_attribute(packet_type:int, packet_id:int):
    return Attribute.parse(f"#aie.packet_info<pkt_type = {packet_type}, pkt_id = {packet_id}>")

def vector_scalar_add(arch="npu2", trace_size:int=64*1024 ):
    

    dtype_packet = np.dtype[np.int32]
    dtype_res = np.dtype[np.int32]

        
    PKT_CONTROL = 10
    PKT_CONTROL_RES = 11
    
    packet_out_ty = np.ndarray[ (16,), dtype_packet]
    packet_in_ty = np.ndarray[ (16,), dtype_packet]
    res_ty = np.ndarray[ (16,), dtype_res]
    
    @device(AIEDevice.npu2)
    def device_body():
        stack_size = 4096
        
    
        Shimtile_x_0 = tile(0,0)
        Shimtile_x_0.attributes["controlled_id"] = generate_packet_attribute(0, PKT_CONTROL)

        CT_X_3 = tile(0, row=3)
        
        control_packet_out_buffer = buffer(CT_X_3, datatype=packet_out_ty)
        control_packet_out_prod_lock  = lock(CT_X_3, lock_id=0, init=1)
        control_packet_out_con_sume_lock = lock(CT_X_3, lock_id=1, init=0)
        
        control_packet_in_buffer = buffer(CT_X_3, datatype=packet_in_ty)
        control_packet_in_prod_lock  = lock(CT_X_3, lock_id=2, init=1)
        control_packet_in_con_sume_lock = lock(CT_X_3, lock_id=3, init=0)
        
        res_buffer = buffer(CT_X_3, datatype=res_ty)
        res_prod_lock  = lock(CT_X_3, lock_id=4, init=1)
        res_con_sume_lock = lock(CT_X_3, lock_id=5, init=0)

        main_func = external_func(
            name="hostReadShimtileBufferVirtualAddressFunc", inputs=[
                packet_out_ty, packet_in_ty,
                res_ty
            ]
        ) 

        @core(CT_X_3, "hostReadShimtileBufferVirtualAddress.o", stack_size=stack_size)
        def core_body():
            for _ in range_(start=0xFFFFFFFF):
                main_func( control_packet_out_buffer,control_packet_in_buffer, res_buffer )
                
        @mem(CT_X_3)
        def core_body(block):
            s0 = dma_start(DMAChannelDir.MM2S, 0, dest=block[1], chain=block[2] )
            with block[1]:
                use_lock(control_packet_out_con_sume_lock, LockAction.AcquireGreaterEqual, value=1)
                dma_bd(control_packet_out_buffer, len=1, bd_id=0) # 1 for packet flow, 1 for address
                use_lock(control_packet_out_prod_lock, LockAction.Release, value=1)
                next_bd(block[1])
            with block[2]:
                s1 = dma_start(DMAChannelDir.S2MM, 0, dest=block[3], chain=block[4])
            with block[3]:
                use_lock(control_packet_in_prod_lock, LockAction.AcquireGreaterEqual, value=1)
                dma_bd(control_packet_in_buffer, offset=0, len=1)
                use_lock(control_packet_in_con_sume_lock, LockAction.Release, value=1)
                next_bd(block[3])
            with block[4]:
                s2 = dma_start(DMAChannelDir.MM2S, 1, dest=block[5], chain=block[6])
            with block[5]:
                use_lock(res_con_sume_lock, LockAction.AcquireGreaterEqual, value=1)
                dma_bd(res_buffer, offset=0, len=4 )  # 2 int32 for each  
                use_lock(res_prod_lock, LockAction.Release, value=1)
                next_bd(block[5])
            with block[6]:
                EndOp()
        
        packetflow(
            PKT_CONTROL,
            CT_X_3, WireBundle.DMA, 0, 
            Shimtile_x_0, WireBundle.TileControl, 0
        )
        packetflow(
            PKT_CONTROL_RES,
            Shimtile_x_0, WireBundle.TileControl, 0,
            CT_X_3, WireBundle.DMA, 0
        )
        flow(CT_X_3, WireBundle.DMA, 1, Shimtile_x_0, WireBundle.DMA, 0)
        
        

with mlir_mod_ctx() as ctx:            
    
    vector_scalar_add()
    res = ctx.module.operation.verify()
    if res == True:
        print(ctx.module)
    else:
        print(res)