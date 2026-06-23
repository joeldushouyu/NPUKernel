from re import M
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

import numpy.typing as npt

import math

from torch import chain_matmul


def setup_MT(col:int, 
            dtype_in:np.dtype, dtype_out:np.dtype,
            r:int, t:int,
            _C_in:int,
            CT_input_line_buffer_row_per_channel:int,  CT_input_line_buffer_col_per_channel:int, 
            CT_output_line_buffer_row:int, CT_output_line_buffer_col:int, 
            MT_line_in_buffer_len:int, MT_line_out_buffer_len:int, 
            MT_kernel_in_size:int, CT_kernel_in_size:int,
            MT_input_line_buffer_row_per_channel:int, MT_input_line_buffer_col_per_channel:int, 
            MT_output_line_buffer_row:int, MT_output_line_buffer_col:int
            ):
    
    num_CT = 1 #TODO:
    
    MT_line_in_buffer_per_channel  = MT_input_line_buffer_row_per_channel* MT_input_line_buffer_col_per_channel
    CT_line_in_buffer_per_channel = CT_input_line_buffer_row_per_channel *CT_input_line_buffer_col_per_channel
    assert _C_in* MT_line_in_buffer_per_channel == MT_line_in_buffer_len
    assert MT_output_line_buffer_row *  MT_output_line_buffer_col == MT_line_out_buffer_len
    
    assert num_CT* CT_kernel_in_size == MT_kernel_in_size
    assert col>=0 and col<8
    
    MT_tile = tile(col=col, row=1)
    
    

    
    MT_kernel_buffer_ty = np.ndarray[ (MT_kernel_in_size, ), dtype_in ]
    MT_line_in_buffer_ty = np.ndarray[ (MT_line_in_buffer_len, ), dtype_in]
    MT_line_out_buffer_ty = np.ndarray[ (MT_line_out_buffer_len,), dtype_out]
    
    MT_kernel_buffer = [
        buffer(MT_tile, datatype=MT_kernel_buffer_ty, name=f"MT_kernel_buf_{1}_{col}")
    ]
    MT_lock_ticked_size = 1
    MT_kernel_prod_lock = lock(MT_tile, lock_id=0, init=MT_lock_ticked_size)
    MT_kernel_con_lock = lock(MT_tile, lock_id=1, init=0)
    
    MT_line_in_buffer = [
        buffer(MT_tile, datatype=MT_line_in_buffer_ty, name=f"MT_line_buffer_in_0_{1}_{col}"),
        buffer(MT_tile, datatype=MT_line_in_buffer_ty, name=f"MT_line_buffer_in_1_{1}_{col}")
    ]
    MT_line_in_prod_lock = lock(MT_tile, lock_id=2, init=2* _C_in)
    MT_line_in_con_lock = lock(MT_tile, lock_id=3, init=0)
    
    MT_line_out_buffer = [
        buffer(MT_tile, datatype=MT_line_out_buffer_ty, name=f"MT_line_buffer_out_0_{1}_{col}"),
        buffer(MT_tile, datatype=MT_line_out_buffer_ty, name=f"MT_line_buffer_out_1_{1}_{col}")
    ]
    MT_line_out_prod_lock = lock(MT_tile, lock_id=4, init=2)
    MT_line_out_con_lock = lock(MT_tile, lock_id=5, init=0)
    
    assert CT_output_line_buffer_row%r == 0
    assert CT_output_line_buffer_col %t == 0
    output_CT_to_MT_dim = [    
                    (CT_output_line_buffer_row//r  ,r*CT_output_line_buffer_col),
                    (CT_output_line_buffer_col//t, t),
                    (r, CT_output_line_buffer_col), 
                    (t, 1)]

    assert MT_output_line_buffer_row == CT_output_line_buffer_row #TODO: for now?
    assert MT_output_line_buffer_col % CT_output_line_buffer_col == 0    
    
    MT_output_line_col_div_CT_output_line_col =MT_output_line_buffer_col // CT_output_line_buffer_col
    # output_MT_to_SHM_dim = [
    #     (MT_output_line_buffer_row, CT_output_line_buffer_col),
    #     ( MT_output_line_col_div_CT_output_line_col,   CT_output_line_buffer_col*CT_output_line_buffer_row    ),
    #     ( CT_output_line_buffer_col, 1)
    # ]
    
    
    # when shmtile sends to MT, it is in row major column, the goal is to turn row-major column
    # to blocks of row major column, each block is also row major
    #TODO: for now, assume it holds all 3 channel
    assert MT_input_line_buffer_col_per_channel % CT_input_line_buffer_col_per_channel == 0
    assert MT_input_line_buffer_row_per_channel == CT_input_line_buffer_row_per_channel  #TODO: for now
    MT_input_line_col_div_CT_input_line_col =  MT_input_line_buffer_col_per_channel// CT_input_line_buffer_col_per_channel
    matrix_in_SHM_to_MT_dim = [
        (MT_input_line_buffer_row_per_channel, CT_input_line_buffer_col_per_channel),
        ( MT_input_line_col_div_CT_input_line_col, CT_line_in_buffer_per_channel ),
        (CT_input_line_buffer_col_per_channel, 1)
    ]
    

    
    assert MT_output_line_col_div_CT_output_line_col == MT_input_line_col_div_CT_input_line_col
    @memtile_dma(MT_tile)    
    def Memtile_dma_body(block):
        # receive line buffer in
        s0 = dma_start(DMAChannelDir.S2MM, 0, dest=block[1], chain=block[7])
        with block[1]:
            # for receive channel 1
            use_lock(MT_line_in_prod_lock, LockAction.AcquireGreaterEqual, value=1)
            dma_bd(MT_line_in_buffer[0], offset=0, len=MT_line_in_buffer_per_channel, dimensions=matrix_in_SHM_to_MT_dim)
            use_lock(MT_line_in_con_lock, LockAction.Release, value=1)
            next_bd(block[2])
        with block[2]:
            use_lock(MT_line_in_prod_lock, LockAction.AcquireGreaterEqual, value=1)
            dma_bd(MT_line_in_buffer[0], offset=MT_line_in_buffer_per_channel, len=MT_line_in_buffer_per_channel, dimensions=matrix_in_SHM_to_MT_dim)
            use_lock(MT_line_in_con_lock, LockAction.Release, value=1)            
            next_bd(block[3])
        with block[3]:
            use_lock(MT_line_in_prod_lock, LockAction.AcquireGreaterEqual, value=1)
            dma_bd(MT_line_in_buffer[0], offset=2*MT_line_in_buffer_per_channel, len=MT_line_in_buffer_per_channel, dimensions=matrix_in_SHM_to_MT_dim)
            use_lock(MT_line_in_con_lock, LockAction.Release, value=1)
            next_bd(block[4])
        with block[4]:
            use_lock(MT_line_in_prod_lock, LockAction.AcquireGreaterEqual, value=1)
            dma_bd(MT_line_in_buffer[1], offset=0, len=MT_line_in_buffer_per_channel, dimensions=matrix_in_SHM_to_MT_dim)
            use_lock(MT_line_in_con_lock, LockAction.Release, value=1)
            next_bd(block[5])
        with block[5]:
            use_lock(MT_line_in_prod_lock, LockAction.AcquireGreaterEqual, value=1)
            dma_bd(MT_line_in_buffer[1], offset=MT_line_in_buffer_per_channel, len=MT_line_in_buffer_per_channel, dimensions=matrix_in_SHM_to_MT_dim)
            use_lock(MT_line_in_con_lock, LockAction.Release, value=1)            
            next_bd(block[6])
        with block[6]:
            use_lock(MT_line_in_prod_lock, LockAction.AcquireGreaterEqual, value=1)
            dma_bd(MT_line_in_buffer[1], offset=2*MT_line_in_buffer_per_channel, len=MT_line_in_buffer_per_channel, dimensions=matrix_in_SHM_to_MT_dim)
            use_lock(MT_line_in_con_lock, LockAction.Release, value=1)
            next_bd(block[1])
        with block[7]:
            s1 = dma_start(DMAChannelDir.MM2S, 0, dest=block[8], chain=block[10])
        with block[8]:
            use_lock(MT_line_in_con_lock, LockAction.AcquireGreaterEqual, value=_C_in)
            dma_bd(MT_line_in_buffer[0],  offset=0, len=MT_line_in_buffer_len) #TODO: repeat send?
            use_lock(MT_line_in_prod_lock, LockAction.Release, value=_C_in)
            next_bd(block[9])
        with block[9]:
            use_lock(MT_line_in_con_lock, LockAction.AcquireGreaterEqual, value=_C_in)
            dma_bd(MT_line_in_buffer[1],  offset=0, len=MT_line_in_buffer_len ) #TODO: repeat send?
            use_lock(MT_line_in_prod_lock, LockAction.Release, value=_C_in)            
            next_bd(block[8])
        with block[10]:
            s1 = dma_start(DMAChannelDir.S2MM, 1, dest=block[11], chain=block[13])    
        with block[11]:
            use_lock(MT_line_out_prod_lock, LockAction.AcquireGreaterEqual, value=1)
            dma_bd(MT_line_out_buffer[0], offset=0, len=MT_line_out_buffer_len, dimensions=output_CT_to_MT_dim
                   )
            use_lock(MT_line_out_con_lock, LockAction.Release, value=1)
            next_bd(block[12])    
        with block[12]:
            use_lock(MT_line_out_prod_lock, LockAction.AcquireGreaterEqual, value=1)
            dma_bd(MT_line_out_buffer[1], offset=0, len=MT_line_out_buffer_len, dimensions=output_CT_to_MT_dim
                   )
            use_lock(MT_line_out_con_lock, LockAction.Release, value=1)            
            next_bd(block[11])
        with block[13]:
            s2 = dma_start(DMAChannelDir.MM2S,1, dest=block[14], chain=block[16])
            # send line buffer output
        with block[14]:
            use_lock(MT_line_out_con_lock, LockAction.AcquireGreaterEqual, value=1)
            dma_bd(MT_line_out_buffer[0], offset=0, len= MT_line_out_buffer_len)
            use_lock(MT_line_out_prod_lock, LockAction.Release, value=1)        
            next_bd(block[15])
        with block[15]:
            use_lock(MT_line_out_con_lock, LockAction.AcquireGreaterEqual, value=1)
            dma_bd(MT_line_out_buffer[1], offset=0, len= MT_line_out_buffer_len)
            use_lock(MT_line_out_prod_lock, LockAction.Release, value=1)
            next_bd(block[14])
        with block[16]:
            s3 = dma_start(DMAChannelDir.S2MM, 2, dest=block[17], chain=block[18])
        with block[17]:
            use_lock(MT_kernel_prod_lock, LockAction.AcquireGreaterEqual, value=MT_lock_ticked_size)
            dma_bd(MT_kernel_buffer[0])
            use_lock(MT_kernel_con_lock, LockAction.Release, value=MT_lock_ticked_size)
            next_bd(block[17])
        with block[18]:
            s4 = dma_start(DMAChannelDir.MM2S, 2, dest=block[19], chain=block[20])
        with block[19]:
            use_lock(MT_kernel_con_lock, LockAction.AcquireGreaterEqual, value=1)
            dma_bd(MT_kernel_buffer[0])
            use_lock(MT_kernel_prod_lock, LockAction.Release, value=1) 
            next_bd(block[19])
        with block[20]:
            EndOp()
    return MT_tile
    
    