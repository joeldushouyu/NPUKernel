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
def setup_MT(
    col_idx:int,
    MT_data_block_ty:npt.NDArray, 
    MT_vec_out_ty:npt.NDArray,
    CT_data_block_size:int,
    CT_vec_out_len:int,
    NUM_CT_PER_COLUMN:int,
    
):
            
    MT_core = tile(col_idx, 1)
        
    # define the buffer 
    MT_data_block_buffer = [
        buffer(MT_core, datatype=MT_data_block_ty),
        buffer(MT_core, datatype=MT_data_block_ty)
    ]
    MT_data_block_prod_lock_ping = lock(MT_core, lock_id=0, init = NUM_CT_PER_COLUMN)
    MT_data_block_con_lock_ping = lock(MT_core, lock_id=1, init=0)
    MT_data_block_prod_lock_pong = lock(MT_core, lock_id=2, init=NUM_CT_PER_COLUMN)
    MT_data_block_con_lock_pong = lock(MT_core, lock_id=3, init=0)
    
    
    
    MT_vec_out_buffer = [
        buffer(MT_core, datatype=MT_vec_out_ty),
        buffer(MT_core, datatype=MT_vec_out_ty)
    ]

    MT_vec_out_prod_lock_ping = lock(MT_core, lock_id=4, init=NUM_CT_PER_COLUMN)
    MT_vec_out_con_lock_ping = lock(MT_core, lock_id=5, init=0)
    MT_vec_out_prod_lock_pong = lock(MT_core, lock_id=6, init=NUM_CT_PER_COLUMN)
    MT_vec_out_con_lock_pong = lock(MT_core, lock_id=7, init=0)

    
    @memtile_dma(MT_core)
    def memtile_dma_body(block):
        s0  = dma_start(DMAChannelDir.S2MM, 0, dest=block[1], chain=block[3])
        with block[1]: # receive data_block
            use_lock(MT_data_block_prod_lock_ping, LockAction.AcquireGreaterEqual, value=NUM_CT_PER_COLUMN)
            dma_bd(MT_data_block_buffer[0])
            use_lock(MT_data_block_con_lock_ping, LockAction.Release, value=NUM_CT_PER_COLUMN)
            next_bd(block[2])
        with block[2]:
            use_lock(MT_data_block_prod_lock_pong, LockAction.AcquireGreaterEqual, value=NUM_CT_PER_COLUMN)
            dma_bd(MT_data_block_buffer[1])
            use_lock(MT_data_block_con_lock_pong, LockAction.Release, value=NUM_CT_PER_COLUMN)
            next_bd(block[1])
        with block[3]:
            # send out MT_data_block_buffer to CT x_@
            s1 = dma_start(DMAChannelDir.MM2S, 0, dest=block[4], chain=block[6])
        with block[4]:
            use_lock(MT_data_block_con_lock_ping, LockAction.AcquireGreaterEqual, value=1)
            dma_bd(MT_data_block_buffer[0], offset=0, len=CT_data_block_size)
            use_lock(MT_data_block_prod_lock_ping, LockAction.Release, value=1)
            next_bd(block[5])
        with block[5]:
            use_lock(MT_data_block_con_lock_pong, LockAction.AcquireGreaterEqual, value=1)
            dma_bd(MT_data_block_buffer[1], offset=0, len=CT_data_block_size)
            use_lock(MT_data_block_prod_lock_pong, LockAction.Release, value=1)
            next_bd(block[4])
        with block[6]:
            s2 = dma_start(DMAChannelDir.S2MM, 1, dest=block[7], chain=block[9])
        with block[7]:
            # recieve vec_out from CT_x_2
            use_lock(MT_vec_out_prod_lock_ping, LockAction.AcquireGreaterEqual, value=1)
            dma_bd(MT_vec_out_buffer[0], offset=0, len=CT_vec_out_len )
            use_lock(MT_vec_out_con_lock_ping, LockAction.Release, value=1)
            next_bd(block[8])
        with block[8]:
            use_lock(MT_vec_out_prod_lock_pong, LockAction.AcquireGreaterEqual, value=1)
            dma_bd(MT_vec_out_buffer[1], offset=0, len=CT_vec_out_len )
            use_lock(MT_vec_out_con_lock_pong, LockAction.Release, value=1)
            next_bd(block[7])
        with block[9]:
            s3 = dma_start(DMAChannelDir.MM2S,4, dest=block[10], chain=block[12] )
        with block[10]:
            use_lock(MT_vec_out_con_lock_ping, LockAction.AcquireGreaterEqual, value=NUM_CT_PER_COLUMN)
            dma_bd(MT_vec_out_buffer[0])
            use_lock(MT_vec_out_prod_lock_ping, LockAction.Release, value=NUM_CT_PER_COLUMN)
            next_bd(block[11])
        with block[11]:
            use_lock(MT_vec_out_con_lock_pong, LockAction.AcquireGreaterEqual, value=NUM_CT_PER_COLUMN)
            dma_bd(MT_vec_out_buffer[1])
            use_lock(MT_vec_out_prod_lock_pong, LockAction.Release, value=NUM_CT_PER_COLUMN)
            next_bd(block[10])
        with block[12]:
            EndOp()
    
    return MT_core