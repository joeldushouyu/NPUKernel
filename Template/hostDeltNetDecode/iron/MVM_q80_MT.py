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
    MT_S_size:int,
    MT_O_size:int,
    CT_S_chunk_size:int,
    CT_O_chunk_size:int,
    MT_S_block_ty, MT_O_ty,
    
    NUM_CT_PER_COLUMN:int,
    DQ:int, DK:int, DV:int, 
    DV_chunk:int,
):
      
      
    assert DV_chunk*NUM_CT_PER_COLUMN == DV
    assert CT_S_chunk_size*NUM_CT_PER_COLUMN == MT_S_size
    assert CT_O_chunk_size*NUM_CT_PER_COLUMN == MT_O_size
          
    MT_core = tile(col_idx, 1)
    

    
    
     
    # define the buffer 
    MT_S_IN_buffer = [
        buffer(MT_core, datatype=MT_S_block_ty, name=f"MT_S_IN_buffer_ping_col{col_idx}"),
        buffer(MT_core, datatype=MT_S_block_ty, name=f"MT_S_IN_buffer_pong_col{col_idx}")
    ]
    MT_S_IN_prod_lock_ping = lock(MT_core, lock_id=0, init = NUM_CT_PER_COLUMN, sym_name=f"MT_S_IN_prod_lock_ping_col{col_idx}")
    MT_S_IN_con_lock_ping = lock(MT_core, lock_id=1, init=0,sym_name=f"MT_S_IN_con_lock_ping_col{col_idx}")
    MT_S_IN_prod_lock_pong = lock(MT_core, lock_id=2, init=NUM_CT_PER_COLUMN, sym_name=f"MT_S_IN_prod_lock_pong_col{col_idx}")
    MT_S_IN_con_lock_pong = lock(MT_core, lock_id=3, init=0, sym_name=f"MT_S_IN_con_lock_pong_col{col_idx}")
    
    
    
    
    
    
    # NEED to use different style of lock for VEC_out due to too small? #NOTE: WARNING: TODO
    MT_vec_out_buffer = [
        buffer(MT_core, datatype=MT_O_ty),
        buffer(MT_core, datatype=MT_O_ty)
    ]
    MT_vec_out_0_prod = lock(MT_core, lock_id=12, init=2)
    MT_vec_out_1_prod = lock(MT_core, lock_id=13, init=0)
    MT_vec_out_2_prod = lock(MT_core, lock_id=14, init=0)
    MT_vec_out_3_prod = lock(MT_core, lock_id=15, init=0)
    MT_vec_out_con = lock(MT_core, lock_id=16, init=0)
    
    MT_S_OUT_buffer =[
        buffer(MT_core, datatype=MT_S_block_ty, name=f"MT_S_OUT_buffer_ping_col{col_idx}"),
        buffer(MT_core, datatype=MT_S_block_ty, name=f"MT_S_OUT_buffer_pong_col{col_idx}")
    ]
    MT_S_OUT_prod_lock_ping = lock(MT_core, lock_id=8, init=NUM_CT_PER_COLUMN, sym_name=f"MT_S_OUT_prod_lock_ping_col{col_idx}")
    MT_S_OUT_con_lock_ping = lock(MT_core, lock_id=9, init=0, sym_name=f"MT_S_OUT_con_lock_ping_col{col_idx}")
    MT_S_OUT_prod_lock_pong = lock(MT_core, lock_id=10, init=NUM_CT_PER_COLUMN, sym_name=f"MT_S_OUT_prod_lock_pong_col{col_idx}")
    MT_S_OUT_con_lock_pong = lock(MT_core, lock_id=11, init=0, sym_name=f"MT_S_OUT_con_lock_pong_col{col_idx}")
    
    
    
    
    #NOTE: assume the S input from Shimtile is already in column major order
    
    S_MT_TO_CT = [
        (DK, DV),
        (DV_chunk, 1)
    ]
    
    S_CT_TO_MT = [
        (DK, DV),
        (DV_chunk, 1)
    ]
    
    
    
    MT_to_CT_S_port_idx = [1,2,3,4]
    CT_to_MT_port_idx = [1,2,3,4]
    @memtile_dma(MT_core)
    def memtile_dma_body(block):
        s0  = dma_start(DMAChannelDir.S2MM, 0, dest=block[1], chain=block[3])
        with block[1]: # receive data_block
            use_lock(MT_S_IN_prod_lock_ping, LockAction.AcquireGreaterEqual, value=NUM_CT_PER_COLUMN)
            dma_bd(MT_S_IN_buffer[0])
            use_lock(MT_S_IN_con_lock_ping, LockAction.Release, value=NUM_CT_PER_COLUMN)
            next_bd(block[2])
        with block[2]:
            use_lock(MT_S_IN_prod_lock_pong, LockAction.AcquireGreaterEqual, value=NUM_CT_PER_COLUMN)
            dma_bd(MT_S_IN_buffer[1])
            use_lock(MT_S_IN_con_lock_pong, LockAction.Release, value=NUM_CT_PER_COLUMN)
            next_bd(block[1])
            
            
        cur_BD = 3   
        for row in range(NUM_CT_PER_COLUMN):
            with block[cur_BD]:
                cur_BD += 1
                s1 = dma_start(DMAChannelDir.MM2S, MT_to_CT_S_port_idx[row],
                               dest=block[cur_BD], chain=block[cur_BD+2]
                               )
            with block[cur_BD]:
                cur_BD = cur_BD+1
                use_lock(MT_S_IN_con_lock_ping, LockAction.AcquireGreaterEqual, value=1)
                dma_bd(MT_S_IN_buffer[0], offset=row*DV_chunk, len=CT_S_chunk_size, dimensions=S_MT_TO_CT)
                use_lock(MT_S_IN_prod_lock_ping, LockAction.Release, value=1)
                next_bd(block[cur_BD])
            with block[cur_BD]:
                cur_BD+= 1
                use_lock(MT_S_IN_con_lock_pong, LockAction.AcquireGreaterEqual, value=1)
                dma_bd(MT_S_IN_buffer[1], offset=row*DV_chunk, len=CT_S_chunk_size, dimensions=S_MT_TO_CT)
                use_lock(MT_S_IN_prod_lock_pong, LockAction.Release, value=1)
                next_bd(block[cur_BD-2])









        # for row in range(NUM_CT_PER_COLUMN):
        #     with block[cur_BD]:
        #         cur_BD += 1
        #         s1 = dma_start(DMAChannelDir.S2MM, channel_index=CT_to_MT_port_idx[row],
        #                        dest=block[cur_BD], chain=block[cur_BD+2]
        #                        )
        #     with block[cur_BD]:
        #         cur_BD += 1
        #         use_lock(MT_S_OUT_prod_lock_ping, LockAction.AcquireGreaterEqual, value=1)
        #         dma_bd( MT_S_OUT_buffer[0], offset = row*DV_chunk, len=CT_S_chunk_size, dimensions=S_CT_TO_MT)
        #         use_lock(MT_S_OUT_con_lock_ping, LockAction.Release, value=1)
        #         next_bd(block[cur_BD])
        #     with block[cur_BD]:
        #         cur_BD += 1
        #         use_lock(MT_S_OUT_prod_lock_pong, LockAction.AcquireGreaterEqual, value=1)
        #         dma_bd(MT_S_OUT_buffer[1], offset=row*DV_chunk, len=CT_S_chunk_size, dimensions=S_CT_TO_MT)
        #         use_lock(MT_S_OUT_con_lock_pong, LockAction.Release, value=1)
        #         next_bd(block[cur_BD-2])
        
        # with block[cur_BD]:
        #     cur_BD+= 1
        #     s3 = dma_start(DMAChannelDir.MM2S,0, dest=block[cur_BD], chain=block[cur_BD+2] )
        # with block[cur_BD]:
        #     cur_BD+= 1
        #     use_lock(MT_S_OUT_con_lock_ping, LockAction.AcquireGreaterEqual, value=NUM_CT_PER_COLUMN)
        #     dma_bd(MT_S_OUT_buffer[0])
        #     use_lock(MT_S_OUT_prod_lock_ping, LockAction.Release, value=NUM_CT_PER_COLUMN)
        #     next_bd(block[cur_BD])
        # with block[cur_BD]:
        #     cur_BD+= 1
        #     use_lock(MT_S_OUT_con_lock_pong, LockAction.AcquireGreaterEqual, value=NUM_CT_PER_COLUMN)            
        #     dma_bd(MT_S_OUT_buffer[1])
        #     use_lock(MT_S_OUT_prod_lock_pong, LockAction.Release, value=NUM_CT_PER_COLUMN)
        #     next_bd(block[cur_BD-2])
        # with block[cur_BD]:
        #     EndOp()








        list_of_vect_out_lock_order = [MT_vec_out_0_prod,MT_vec_out_1_prod, MT_vec_out_2_prod, MT_vec_out_3_prod, MT_vec_out_con]
        for row in range(NUM_CT_PER_COLUMN):
            with block[cur_BD]:
                cur_BD += 1
                s1 = dma_start(DMAChannelDir.S2MM, channel_index=CT_to_MT_port_idx[row],
                               dest=block[cur_BD], chain=block[cur_BD+4]
                               )
            with block[cur_BD]:
                cur_BD += 1
                use_lock(MT_S_OUT_prod_lock_ping, LockAction.AcquireGreaterEqual, value=1)
                dma_bd( MT_S_OUT_buffer[0], offset = row*DV_chunk, len=CT_S_chunk_size, dimensions=S_CT_TO_MT)
                use_lock(MT_S_OUT_con_lock_ping, LockAction.Release, value=1)
                next_bd(block[cur_BD])
            with block[cur_BD]:
                cur_BD +=1
                use_lock(list_of_vect_out_lock_order[  row], LockAction.AcquireGreaterEqual, value=1)
                dma_bd(MT_vec_out_buffer[0], offset=row*CT_O_chunk_size, len=CT_O_chunk_size)
                use_lock(list_of_vect_out_lock_order[ row+1], LockAction.Release, value=1)
                next_bd(block[cur_BD])
            with block[cur_BD]:
                cur_BD += 1
                use_lock(MT_S_OUT_prod_lock_pong, LockAction.AcquireGreaterEqual, value=1)
                dma_bd(MT_S_OUT_buffer[1], offset=row*DV_chunk, len=CT_S_chunk_size, dimensions=S_CT_TO_MT)
                use_lock(MT_S_OUT_con_lock_pong, LockAction.Release, value=1)
                next_bd(block[cur_BD])
            with block[cur_BD]:
                cur_BD +=1
                use_lock(list_of_vect_out_lock_order[  row], LockAction.AcquireGreaterEqual, value=1)
                dma_bd(MT_vec_out_buffer[1], offset=row*CT_O_chunk_size, len=CT_O_chunk_size )
                use_lock(list_of_vect_out_lock_order[  row+1], LockAction.Release, value=1)
                next_bd(block[cur_BD - 4])
        
        with block[cur_BD]:
            cur_BD+= 1
            s3 = dma_start(DMAChannelDir.MM2S,0, dest=block[cur_BD], chain=block[cur_BD+4] )
        with block[cur_BD]:
            cur_BD+= 1
            use_lock(MT_S_OUT_con_lock_ping, LockAction.AcquireGreaterEqual, value=NUM_CT_PER_COLUMN)
            dma_bd(MT_S_OUT_buffer[0])
            use_lock(MT_S_OUT_prod_lock_ping, LockAction.Release, value=NUM_CT_PER_COLUMN)
            next_bd(block[cur_BD])
        with block[cur_BD]:
            cur_BD+= 1
            use_lock(list_of_vect_out_lock_order[-1], LockAction.AcquireGreaterEqual, value=1)
            dma_bd(MT_vec_out_buffer[0])
            use_lock(list_of_vect_out_lock_order[0], LockAction.Release, value=1)
            next_bd(block[cur_BD])
        with block[cur_BD]:
            cur_BD+= 1
            use_lock(MT_S_OUT_con_lock_pong, LockAction.AcquireGreaterEqual, value=NUM_CT_PER_COLUMN)            
            dma_bd(MT_S_OUT_buffer[1])
            use_lock(MT_S_OUT_prod_lock_pong, LockAction.Release, value=NUM_CT_PER_COLUMN)
            next_bd(block[cur_BD])
        with block[cur_BD]:
            cur_BD +=1
            use_lock(list_of_vect_out_lock_order[-1], LockAction.AcquireGreaterEqual, value=1)
            dma_bd(MT_vec_out_buffer[1])
            use_lock(list_of_vect_out_lock_order[0], LockAction.Release, value=1)
            next_bd(block[cur_BD -4])
        with block[cur_BD]:
            EndOp()
    
    return MT_core