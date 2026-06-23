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



import numpy.typing as npt


from aie.dialects.aiex import NpuDmaMemcpyNd


def moe_router_setup(
    num_of_expert:int, TOPK:int, hidden_size:int,
    stack_size:int,
    BLOCK_ROWS:int, BLOCK_COLS:int, BLOCK_TILE_ROWS:int, BLOCK_SIZE:int, 
    bias_pad_to_block_size:int, 
    
    dtype_expert_weight:npt.DTypeLike, dtype_hidden_in:npt.DTypeLike, dtype_router_score:npt.DTypeLike,
    COL_INDEX:int
    
):
    
    assert bias_pad_to_block_size% BLOCK_SIZE == 0 and bias_pad_to_block_size > 0
    
    #NOTE: for this implementation, assume BLOCK_ROWS == NUM_EXPERT
    assert BLOCK_ROWS == num_of_expert

    dtype_acc_out = np.dtype[np.float32]
    
    assert num_of_expert%BLOCK_ROWS == 0
    assert num_of_expert%BLOCK_TILE_ROWS == 0
    assert BLOCK_ROWS % BLOCK_TILE_ROWS == 0
    assert hidden_size%BLOCK_COLS == 0
    
  
    
    
    Master_weight_block_in_ty = np.ndarray[ (BLOCK_SIZE,), dtype_expert_weight]
    Master_weight_bias_in_ty = np.ndarray [  (bias_pad_to_block_size,), dtype_expert_weight]
    
    Master_hidden_state_in_ty = np.ndarray[  (hidden_size,), dtype_hidden_in]  # this store the whole 1 x mat_in_col_size
    
    Master_router_score_ty = np.ndarray[ (num_of_expert,), dtype_router_score]
    Master_router_score_acc_ty = np.ndarray[ (num_of_expert,), dtype_acc_out]

    
    ping_pong_ty = np.ndarray[(16,), np.dtype[np.int32]]
    
    # specify for slave CT
    num_of_expert_ceil_16 = (num_of_expert + 15)//16 *16
    Slave_top_k_value_ty = np.ndarray[(num_of_expert_ceil_16,), dtype_router_score]
    Slave_top_k_index_ty = np.ndarray[(num_of_expert_ceil_16,), np.dtype[np.int32]]

    link_o_name = "moe_router.o"
    mvm_bf16_block_func_master = external_func(
        f"MVM_bf16_block_{BLOCK_ROWS}_{BLOCK_COLS}_{BLOCK_TILE_ROWS}_with_bias_master", inputs=[
            Master_weight_block_in_ty, Master_weight_block_in_ty,
            Master_hidden_state_in_ty,
            Master_router_score_ty,
            Master_router_score_acc_ty, Master_weight_bias_in_ty,
            
            np.int32, np.int32, 
            np.int32,
            ping_pong_ty,
            
            np.int32, np.int32,
            np.int32, np.int32,
            np.int32, np.int32,
            np.int32, np.int32  # two locks specifically used for master/slave sync
        ]   
    )
    mvm_bf16_block_func_slave = external_func(
        name="MVM_bf16_block_32_64_16_with_bias_slave", inputs=[
            Master_weight_block_in_ty, Master_weight_block_in_ty,
            Master_hidden_state_in_ty, 
            Master_router_score_acc_ty,
            ping_pong_ty,
            np.int32, np.int32,
            np.int32, np.int32, # two locks specifically used for master/slave sync
        ]
    )
    
    
    #TODO: a common zero function?
    zero_int_1 = external_func("zero_int32_1", inputs=[
        ping_pong_ty
    ])            


    select_top_k_func = external_func(
        name="select_top_k_with_index", inputs=[
            Slave_top_k_value_ty,
            Master_router_score_ty,
            Slave_top_k_index_ty,
            np.int32, np.int32,
            
            np.int32, np.int32,
            np.int32, np.int32
        ]
    ) 
    master_produce_slave_consume_lock_id = 10
    master_consume_slave_produce_lock_id = 11
    
    
    

    
    #MASTER
    CT_x_4 = tile(COL_INDEX,row=4)
    Master_hidden_state_in_buffer = [
        buffer(CT_x_4, datatype=Master_hidden_state_in_ty ),
    ]
    Master_hidden_state_in_prod_lock = lock(CT_x_4, lock_id=0, init=1, sym_name="Master_hidden_state_in_prod_lock")
    Master_hidden_state_in_con_lock = lock(CT_x_4, lock_id=1, init=0, sym_name="Master_hidden_state_in_con_lock")
    
    Master_weight_in_buffer = [
        buffer(CT_x_4, datatype=Master_weight_block_in_ty, name="mat_block_in_0"),
        buffer(CT_x_4, datatype=Master_weight_block_in_ty, name="mat_block_in_1")
    ]
    Master_weight_in_prod_lock = lock(CT_x_4, lock_id=2, init=2, sym_name="Master_weight_in_prod_lock")
    Master_weight_in_con_lock = lock(CT_x_4, lock_id=3, init=0, sym_name="Master_weight_in_con_lock")
    
    
    Master_router_score_buffer = [
        buffer(CT_x_4, datatype=Master_router_score_ty),
    ]
    Master_router_score_buffer_prod_lock = lock(CT_x_4, lock_id=4, init=1, sym_name="Master_router_score_buffer_prod_lock")
    Master_router_score_buffer_con_lock = lock(CT_x_4, lock_id=5, init=0, sym_name="Master_router_score_buffer_con_lock")
    
    Master_router_score_acc = [
        buffer(CT_x_4, datatype=Master_router_score_acc_ty, name="Master_router_score_acc"),
    ]
    Master_weight_bias_buffer = [
        buffer(CT_x_4, datatype=Master_weight_bias_in_ty, name="Master_weight_bias_buffer"),
    ]
    ping_pong_buffer = [
        buffer(CT_x_4, datatype=ping_pong_ty)
    ]
    
    #SLAVE

    CT_x_3 = tile(COL_INDEX,row=3)
    
    CT_master_produce_slave_consume_lock = lock(CT_x_3, lock_id=master_produce_slave_consume_lock_id, init=0)
    CT_master_consume_slave_produce_lock = lock(CT_x_3, lock_id=master_consume_slave_produce_lock_id, init=0)
    
    Slave_top_k_value_buffer = [
        buffer(CT_x_3, datatype=Slave_top_k_value_ty, name="top_k_value"),
    ]  
    Slave_top_k_index_buffer = [
        buffer(CT_x_3, datatype=Slave_top_k_index_ty, name="top_k_index"),
    ]
    Slave_top_k_value_prod_lock = lock(CT_x_3, lock_id=0, init = 1)
    Slave_top_k_value_con_lock = lock(CT_x_3, lock_id=1, init=0)

    @core(CT_x_3, link_o_name,  stack_size=stack_size )
    def core_body_slave():
        for _ in range_(start=0xFFFFFFFF):
            mvm_bf16_block_func_slave(
                Master_weight_in_buffer[0], Master_weight_in_buffer[1],
                Master_hidden_state_in_buffer[0], Master_router_score_acc[0],
                ping_pong_buffer[0],
                constant(num_of_expert), constant(hidden_size),
                constant(48+master_produce_slave_consume_lock_id), constant(48+master_consume_slave_produce_lock_id),
            )
            # top router
            select_top_k_func(
                Slave_top_k_value_buffer[0],
                Master_router_score_buffer[0], 
                
                Slave_top_k_index_buffer[0],
                constant(num_of_expert), constant(TOPK),
                
                constant(32 + 4), constant(32+5),
                constant(48 +0 ), constant(48 +1)
            )
    
    # dma send it out

    @mem(CT_x_3)
    def CT_dma_body_slave(block):
        s2 =dma_start(DMAChannelDir.MM2S, 0, dest=block[1], chain=block[2])
        with block[1]:
            use_lock(Slave_top_k_value_con_lock, LockAction.AcquireGreaterEqual, value=1)
            dma_bd(Slave_top_k_value_buffer[0])
            use_lock(Slave_top_k_value_prod_lock, LockAction.Release, value=1)
            next_bd(block[1])
        with block[2]:
            EndOp()
    
    
    @core(CT_x_4, link_o_name,  stack_size=stack_size )     
    def core_body():

        # assume we compute the result in a row base order
        # this need be in sync with runtimesequence on how it sends data to us
        zero_int_1(ping_pong_buffer[0])
        for _ in range_(start=0xFFFFFFFF):
            mvm_bf16_block_func_master(
                Master_weight_in_buffer[0], Master_weight_in_buffer[1],
                Master_hidden_state_in_buffer[0],
                Master_router_score_buffer[0], 
                Master_router_score_acc[0], Master_weight_bias_buffer[0],
        
                constant(num_of_expert), constant(hidden_size), constant(bias_pad_to_block_size//BLOCK_SIZE),
                ping_pong_buffer[0], 
                constant(48+ 2), constant(48+3),
                constant(48+0), constant(48+1),
                constant(48+4), constant(48+5),
                # 0 because the slave is below us
                constant(0+ master_produce_slave_consume_lock_id), constant(0+master_consume_slave_produce_lock_id)

            )
            
            
    
    
    #CT Memtile logic: For now, don't do any data reordering on CT yet
    @mem(CT_x_4)
    def CT_dma_body(block):
        # Receive matrix_in_block
        s0 = dma_start(DMAChannelDir.S2MM, 0, dest=block[1], chain=block[3])
        with block[1]:
            use_lock(Master_weight_in_prod_lock, LockAction.AcquireGreaterEqual, value=1)
            dma_bd(Master_weight_in_buffer[0])
            use_lock(Master_weight_in_con_lock, LockAction.Release, value=1)
            next_bd(block[2])
        with block[2]:
            use_lock(Master_weight_in_prod_lock, LockAction.AcquireGreaterEqual, value=1)
            dma_bd(Master_weight_in_buffer[1])
            use_lock(Master_weight_in_con_lock, LockAction.Release, value=1)
            next_bd(block[1])
        with block[3]:
            # receive vector_in
            s1 = dma_start(DMAChannelDir.S2MM, 1, dest=block[4], chain=block[5])
        with block[4]:
            use_lock(Master_hidden_state_in_prod_lock, LockAction.AcquireGreaterEqual, value=1)
            dma_bd(Master_hidden_state_in_buffer[0])
            use_lock(Master_hidden_state_in_con_lock, LockAction.Release, value=1)
            next_bd(block[4])
        with block[5]:
            EndOp()
    
    return CT_x_4, CT_x_3