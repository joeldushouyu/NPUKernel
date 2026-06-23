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
    
    
    assert NUM_CT_PER_COLUMN  == 4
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

    # MT_vec_out_prod_lock_ping = lock(MT_core, lock_id=4, init=NUM_CT_PER_COLUMN)
    # MT_vec_out_con_lock_ping = lock(MT_core, lock_id=5, init=0)
    # MT_vec_out_prod_lock_pong = lock(MT_core, lock_id=6, init=NUM_CT_PER_COLUMN)
    # MT_vec_out_con_lock_pong = lock(MT_core, lock_id=7, init=0)
    MT_vec_out_0_prod = lock(MT_core, lock_id=4, init=2)
    MT_vec_out_1_prod = lock(MT_core, lock_id=5, init=0)
    MT_vec_out_2_prod = lock(MT_core, lock_id=6, init=0)
    MT_vec_out_3_prod = lock(MT_core, lock_id=7, init=0)
    
    MT_vec_out_con = lock(MT_core, lock_id=8, init=0)
    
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
            # send out MT_data_block_buffer to CT x_2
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
            # send out MT_data_block_buffer to CT x_3
            s2 = dma_start(DMAChannelDir.MM2S, 1, dest=block[7], chain=block[9])
        with block[7]:
            use_lock(MT_data_block_con_lock_ping, LockAction.AcquireGreaterEqual, value=1)
            dma_bd(MT_data_block_buffer[0], offset=CT_data_block_size, len=CT_data_block_size)
            use_lock(MT_data_block_prod_lock_ping, LockAction.Release, value=1)
            next_bd(block[8])
        with block[8]:
            use_lock(MT_data_block_con_lock_pong, LockAction.AcquireGreaterEqual, value=1)
            dma_bd(MT_data_block_buffer[1], offset=CT_data_block_size, len=CT_data_block_size)
            use_lock(MT_data_block_prod_lock_pong, LockAction.Release, value=1)
            next_bd(block[7])
        with block[9]:
            # send out MT_data_block_buffer to CT x_4
            s2 = dma_start(DMAChannelDir.MM2S, 2, dest=block[10], chain=block[12])
        with block[10]:
            use_lock(MT_data_block_con_lock_ping, LockAction.AcquireGreaterEqual, value=1)
            dma_bd(MT_data_block_buffer[0], offset=2*CT_data_block_size, len=CT_data_block_size)
            use_lock(MT_data_block_prod_lock_ping, LockAction.Release, value=1)
            next_bd(block[11])
        with block[11]:
            use_lock(MT_data_block_con_lock_pong, LockAction.AcquireGreaterEqual, value=1)
            dma_bd(MT_data_block_buffer[1], offset=2*CT_data_block_size, len=CT_data_block_size)
            use_lock(MT_data_block_prod_lock_pong, LockAction.Release, value=1)
            next_bd(block[10])
        with block[12]:
            # send out MT_data_block_buffer to CT x_5
            s2 = dma_start(DMAChannelDir.MM2S, 3, dest=block[13], chain=block[15])
        with block[13]:
            use_lock(MT_data_block_con_lock_ping, LockAction.AcquireGreaterEqual, value=1)
            dma_bd(MT_data_block_buffer[0], offset=3*CT_data_block_size, len=CT_data_block_size)
            use_lock(MT_data_block_prod_lock_ping, LockAction.Release, value=1)
            next_bd(block[14])
        with block[14]:
            use_lock(MT_data_block_con_lock_pong, LockAction.AcquireGreaterEqual, value=1)
            dma_bd(MT_data_block_buffer[1], offset=3*CT_data_block_size, len=CT_data_block_size)
            use_lock(MT_data_block_prod_lock_pong, LockAction.Release, value=1)
            next_bd(block[13])
            
        with block[15]:
            s2 = dma_start(DMAChannelDir.S2MM, 1, dest=block[16], chain=block[18])
        with block[16]:
            # recieve vec_out from CT_x_2
            use_lock(MT_vec_out_0_prod, LockAction.AcquireGreaterEqual, value=1)
            dma_bd(MT_vec_out_buffer[0], offset=0, len=CT_vec_out_len )
            use_lock(MT_vec_out_1_prod, LockAction.Release, value=1)
            next_bd(block[17])
        with block[17]:
            use_lock(MT_vec_out_0_prod, LockAction.AcquireGreaterEqual, value=1)
            dma_bd(MT_vec_out_buffer[1], offset=0, len=CT_vec_out_len )
            use_lock(MT_vec_out_1_prod, LockAction.Release, value=1)
            next_bd(block[16])
        with block[18]:
            # receive vec_out from CT_x_3
            s3 = dma_start(DMAChannelDir.S2MM,2, dest=block[19], chain=block[21])
        with block[19]:    
            use_lock(MT_vec_out_1_prod, LockAction.AcquireGreaterEqual, value=1)
            dma_bd(MT_vec_out_buffer[0], offset=CT_vec_out_len, len=CT_vec_out_len )
            use_lock(MT_vec_out_2_prod, LockAction.Release, value=1)
            next_bd(block[20])
        with block[20]:
            use_lock(MT_vec_out_1_prod, LockAction.AcquireGreaterEqual, value=1)
            dma_bd(MT_vec_out_buffer[1], offset=CT_vec_out_len, len=CT_vec_out_len )
            use_lock(MT_vec_out_2_prod, LockAction.Release, value=1)
            next_bd(block[19])
        with block[21]:
            # receive vec_out from CT_x_4
            s4 = dma_start(DMAChannelDir.S2MM,3, dest=block[22], chain=block[24])
        with block[22]:
            use_lock(MT_vec_out_2_prod, LockAction.AcquireGreaterEqual, value=1)
            dma_bd(MT_vec_out_buffer[0], offset=2*CT_vec_out_len, len=CT_vec_out_len )
            use_lock(MT_vec_out_3_prod, LockAction.Release, value=1)
            next_bd(block[23])
        with block[23]:
            use_lock(MT_vec_out_2_prod, LockAction.AcquireGreaterEqual, value=1)
            dma_bd(MT_vec_out_buffer[1], offset=2*CT_vec_out_len, len=CT_vec_out_len )
            use_lock(MT_vec_out_3_prod, LockAction.Release, value=1)
            next_bd(block[22])
        with block[24]:
            # receive vec_out from CT_x_5
            s5 = dma_start(DMAChannelDir.S2MM,4, dest=block[25], chain=block[27])
        with block[25]:
            use_lock(MT_vec_out_3_prod, LockAction.AcquireGreaterEqual, value=1)
            dma_bd(MT_vec_out_buffer[0], offset=3*CT_vec_out_len, len=CT_vec_out_len )
            use_lock(MT_vec_out_con, LockAction.Release, value=1)
            next_bd(block[26])
        with block[26]:
            use_lock(MT_vec_out_3_prod, LockAction.AcquireGreaterEqual, value=1)
            dma_bd(MT_vec_out_buffer[1], offset=3*CT_vec_out_len, len=CT_vec_out_len )
            use_lock(MT_vec_out_con, LockAction.Release, value=1)
            next_bd(block[25])
        with block[27]:
            s3 = dma_start(DMAChannelDir.MM2S,4, dest=block[28], chain=block[30] )
        with block[28]:
            use_lock(MT_vec_out_con, LockAction.AcquireGreaterEqual, value=1)
            dma_bd(MT_vec_out_buffer[0])
            use_lock(MT_vec_out_0_prod, LockAction.Release, value=1)
            next_bd(block[29])
        with block[29]:
            use_lock(MT_vec_out_con, LockAction.AcquireGreaterEqual, value=1)
            dma_bd(MT_vec_out_buffer[1])
            use_lock(MT_vec_out_0_prod, LockAction.Release, value=1)
            next_bd(block[28])
        with block[30]:
            EndOp()
    
    return MT_core