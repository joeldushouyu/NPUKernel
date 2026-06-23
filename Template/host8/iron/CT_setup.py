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



def CT_setup(row:int, col:int,
             stack_size:int, 
            r:int, s:int, t:int,
            dtype_in:np.dtype, dtype_out:np.dtype,
            CT_output_line_buffer_row:int, # correlate with number of kernels
            CT_input_line_buffer_col:int,  CT_output_line_buffer_col:int,
            CT_input_col_process_per_t:int, 
            stride:int, padding:int, 
            CT_kernel_in_size:int, CT_line_in_buffer_len:int, CT_line_out_buffer_len:int,
            link_o_name:str,
            conv_func_name:str, 
             
             ):
    # for aie2p
    assert col< 8
    assert row >=2 and row <6
    CT_tile = tile(col=col, row=row, allocation_scheme="basic-sequential") 
        
    CT_kernel_buffer_ty = np.ndarray[ (CT_kernel_in_size,), dtype_in]
    CT_line_in_buffer_ty = np.ndarray[ (CT_line_in_buffer_len,), dtype_in]
    CT_line_out_buffer_ty = np.ndarray[ (CT_line_out_buffer_len,), dtype_out]
    
    # No ping-pong buffer for now
    ping_pong_buffer_ty = np.ndarray[ (32,), np.dtype[np.int32]]
    
    CT_kernel_buffer = [
        buffer(CT_tile, datatype=CT_kernel_buffer_ty, name=f"kernel_buf_{row}_{col}")
    ]
    CT_kernel_prod_lock = lock(CT_tile, lock_id=0, init=1)
    CT_kernel_con_lock = lock(CT_tile, lock_id=1, init=0)
    
    CT_line_in_buffer = [
        buffer(CT_tile, datatype=CT_line_in_buffer_ty, name=f"CT_line_buffer_in_0_{row}_{col}"),
        buffer(CT_tile, datatype=CT_line_in_buffer_ty, name=f"CT_line_buffer_in_1_{row}_{col}"),
    ]
    CT_line_in_prod_lock = lock(CT_tile, lock_id=2, init=2) 
    CT_line_in_con_lock = lock(CT_tile, lock_id=3, init=0)
    
    CT_line_out_buffer = [
        buffer(CT_tile, datatype=CT_line_out_buffer_ty, name=f"CT_line_buffer_out_0_{row}_{col}"),
        buffer(CT_tile, datatype=CT_line_out_buffer_ty, name=f"CT_line_buffer_out_1_{row}_{col}")

    ]
    CT_line_out_prod_lock = lock(tile=CT_tile, lock_id=4, init=2)
    CT_line_out_con_lock = lock(CT_tile, lock_id=5, init=0)

    # ping_pong_buf = [
    #     buffer(CT_0_2, datatype=ping_pong_buffer_ty)
    # ]
  
       
    conv_func = external_func( conv_func_name, inputs=[
        CT_kernel_buffer_ty, CT_line_in_buffer_ty, 
        CT_line_out_buffer_ty,
        np.int32, np.int32, np.int32,
        np.int32, np.int32,
        np.int32
    ])
    @core(CT_tile,link_o_name, stack_size=stack_size )
    def core_body():
        # for _ in range_(0xFFFFF):
        #NOTE: for testing, only run once
        use_lock(CT_kernel_con_lock,  LockAction.AcquireGreaterEqual, value=1)
        use_lock(CT_line_in_con_lock, LockAction.AcquireGreaterEqual, value=1)
        use_lock(CT_line_out_prod_lock, LockAction. AcquireGreaterEqual, value=1)
        
        conv_func(CT_kernel_buffer[0], CT_line_in_buffer[0], CT_line_out_buffer[0], 
                  constant(CT_input_line_buffer_col), constant(CT_output_line_buffer_col), constant(CT_input_col_process_per_t),
                  constant(stride), constant(padding),
                  constant(CT_output_line_buffer_row))  #TODO: remove this parameter???
        
        use_lock(CT_line_out_con_lock, LockAction.Release, value=1)
        use_lock(CT_line_in_prod_lock, LockAction.Release, value=1)
    
    

    
        use_lock(CT_line_in_con_lock, LockAction.AcquireGreaterEqual, value=1)
        use_lock(CT_line_out_prod_lock, LockAction. AcquireGreaterEqual, value=1)
        
        conv_func(CT_kernel_buffer[0], CT_line_in_buffer[1], CT_line_out_buffer[1], 
                  constant(CT_input_line_buffer_col), constant(CT_output_line_buffer_col), constant(CT_input_col_process_per_t),
                  constant(stride), constant(padding),
                  constant(CT_output_line_buffer_row))  #TODO: remove this parameter???
        
        use_lock(CT_line_out_con_lock, LockAction.Release, value=1)
        use_lock(CT_line_in_prod_lock, LockAction.Release, value=1)

        
        use_lock(CT_kernel_prod_lock, LockAction.Release, value=1)
    # because CT_line_out_buffer are row major block, each block is rxt. The goal is to restore to rxCT_ouput_line_buffer_col
    assert CT_output_line_buffer_col%t == 0
    assert CT_output_line_buffer_row%r == 0
    @mem(CT_tile)
    def CT_dma_body(block):
        s0 = dma_start(DMAChannelDir.S2MM, 0, dest=block[1], chain=block[2])
        with block[1]:
            use_lock(CT_kernel_prod_lock, LockAction.AcquireGreaterEqual, value=1)
            dma_bd(CT_kernel_buffer[0])
            use_lock(CT_kernel_con_lock, LockAction.Release, value=1)
            next_bd(block[1])
        with block[2]:
            s1 = dma_start(DMAChannelDir.S2MM, 1, dest=block[3], chain=block[5])
        with block[3]:
            use_lock(CT_line_in_prod_lock, LockAction.AcquireGreaterEqual, value=1)
            dma_bd(CT_line_in_buffer[0])
            use_lock(CT_line_in_con_lock, LockAction.Release, value=1)
            next_bd(block[4])
        with block[4]:
            use_lock(CT_line_in_prod_lock, LockAction.AcquireGreaterEqual, value=1)
            dma_bd(CT_line_in_buffer[1])
            use_lock(CT_line_in_con_lock, LockAction.Release, value=1)
            next_bd(block[3])
        with block[5]:
            s2 = dma_start(DMAChannelDir.MM2S, 0, dest=block[6], chain = block[8])
        with block[6]:
            use_lock(CT_line_out_con_lock, LockAction.AcquireGreaterEqual, value=1)
            dma_bd(CT_line_out_buffer[0])
            use_lock(CT_line_out_prod_lock, LockAction.Release, value=1)
            next_bd(block[7])
        with block[7]:
            use_lock(CT_line_out_con_lock, LockAction.AcquireGreaterEqual, value=1)
            dma_bd(CT_line_out_buffer[1])
            use_lock(CT_line_out_prod_lock, LockAction.Release, value=1)
            next_bd(block[6])
        with block[8]:
            EndOp()
    
    
    return CT_tile


