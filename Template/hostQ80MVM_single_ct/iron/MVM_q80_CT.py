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


import numpy.typing as npt

def setup_CT(
    row_idx:int, col_idx:int,
    stack_size:int,
    mvm_function, zero_int_1,
    link_o_name:str,
    
    CT_data_block_ty:npt.NDArray, 
    CT_vec_in_ty: npt.NDArray,
    CT_vec_out_ty:npt.NDArray,
    CT_acc_ty:npt.NDArray,
    ping_pong_ty:npt.NDArray,
    rtp_config_ty:npt.NDArray,
    
):
    
    
    assert row_idx >=2
    CT_core = tile(col_idx, row_idx)
            
    rtp_config_buffer_str = f"rtp_config_{row_idx}_{col_idx}"
    rtp_config_buffer = buffer(CT_core, datatype=rtp_config_ty, name=rtp_config_buffer_str, use_write_rtp=True, address=stack_size)  
    rtp_sync_lock = lock(CT_core, lock_id=10, init=0)
    
    

    CT_data_block_buffer = [
        buffer(CT_core, datatype=CT_data_block_ty),
        buffer(CT_core, datatype=CT_data_block_ty)
    ]
    CT_scalar_data_prod_lock = lock(CT_core, lock_id=0, init=2)
    CT_scalar_data_con_lock = lock(CT_core, lock_id=1, init=0)
    
    CT_vec_in_buffer = [
        buffer(CT_core, datatype=CT_vec_in_ty)
    ]
    CT_vec_in_prod_lock = lock(CT_core, lock_id=2, init=1)
    CT_vec_in_con_lock = lock(CT_core, lock_id=3, init=0)        
    
    
    CT_vec_out_buffer = [
        buffer(CT_core, datatype=CT_vec_out_ty),
        buffer(CT_core, datatype=CT_vec_out_ty)
    ]
    CT_vec_out_prod_lock = lock(CT_core, lock_id=4, init=2)
    CT_vec_out_con_lock = lock(CT_core, lock_id=5, init=0)
    
    
    CT_acc_buffer = [
        buffer(CT_core, datatype=CT_acc_ty)
    ]

    ping_pong_buf = [
        buffer(CT_core, datatype=ping_pong_ty), # for input ping_pong
        buffer(CT_core, datatype=ping_pong_ty) # for output_ping_pong
    ]
    
    
    
    @core(CT_core, link_o_name, stack_size=stack_size)
    def core_body():
        zero_int_1(ping_pong_buf[0])
        zero_int_1(ping_pong_buf[1])
    
        

        for _ in range_(0xFFFFFFFF):
            use_lock(rtp_sync_lock, LockAction.AcquireGreaterEqual, value=1)

            # now, process the MVM
            mvm_function(
                CT_data_block_buffer[0], CT_data_block_buffer[1],
                CT_vec_in_buffer[0],
                CT_vec_out_buffer[0], CT_vec_out_buffer[1],
                CT_acc_buffer[0],
                rtp_config_buffer,
                ping_pong_buf[0], ping_pong_buf[1]
            )

    @mem(CT_core)
    def CT_0_2_dma_body(block):
        # receive data_block buffer
        s0 = dma_start(DMAChannelDir.S2MM, 0,  dest=block[1], chain=block[3])
        with block[1]:
            use_lock(CT_scalar_data_prod_lock, LockAction.AcquireGreaterEqual, value=1)
            dma_bd(CT_data_block_buffer[0])
            use_lock(CT_scalar_data_con_lock, LockAction.Release, value=1)
            next_bd(block[2])
        with block[2]:
            use_lock(CT_scalar_data_prod_lock, LockAction.AcquireGreaterEqual, value=1)
            dma_bd(CT_data_block_buffer[1])
            use_lock(CT_scalar_data_con_lock, LockAction.Release, value=1)
            next_bd(block[1])
        with block[3]:
            # receve vec_in
            s1 = dma_start(DMAChannelDir.S2MM, 1, dest=block[4], chain=block[5])
        with block[4]:
            use_lock(CT_vec_in_prod_lock, LockAction.AcquireGreaterEqual, value=1)
            dma_bd(CT_vec_in_buffer[0])
            use_lock(CT_vec_in_con_lock, LockAction.Release, value=1)
            next_bd(block[4])
        with block[5]:
            # send out 
            s2 = dma_start(DMAChannelDir.MM2S, 0, dest=block[6], chain=block[8])
        with block[6]:
            use_lock(CT_vec_out_con_lock, LockAction.AcquireGreaterEqual, value=1)
            dma_bd(CT_vec_out_buffer[0])
            use_lock(CT_vec_out_prod_lock, LockAction.Release, value=1)
            next_bd(block[7])
        with block[7]:
            use_lock(CT_vec_out_con_lock, LockAction.AcquireGreaterEqual, value=1)
            dma_bd(CT_vec_out_buffer[1])
            use_lock(CT_vec_out_prod_lock, LockAction.Release, value=1)
            next_bd(block[6])
        with block[8]:
            EndOp()       
            
    return CT_core, rtp_sync_lock, rtp_config_buffer_str