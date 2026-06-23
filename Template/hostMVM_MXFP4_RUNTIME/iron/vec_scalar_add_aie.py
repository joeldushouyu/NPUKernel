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



import math


from aie.dialects.aiex import NpuDmaMemcpyNd


def ceil_to_multiple(number, multiple):
    """
    Rounds a number up to the nearest multiple of a given base.

    Args:
        number (float or int): The number to be rounded.
        multiple (int): The base multiple to round to.

    Returns:
        float or int: The number rounded up to the nearest multiple.
    """
    if multiple == 0:
        raise ValueError("Multiple cannot be zero.")
    return math.ceil(number / multiple) * multiple


from MVM_CT_MT import setupu_single_col_MVM_MXFP4_Q4NX
def vector_scalar_add(arch="npu2", trace_size:int=64*1024 ):
    
    
    #This is doing a simple vector-scalar add example, but to demonstrate the result of runtime fetching
    # trace_size are in byte
    

    Q4NX_ROW_SIZE = 32
    Q4NX_COL_SIZE = 256
    Q4NX_COL_STRIDE = 16
    
    #TODO: something configurable
    expert_per_matrix_type=32
    row_block_per_matrix=92
    col_block_per_matrix= 12
    
    
    
    mat_col_size =  col_block_per_matrix*  Q4NX_COL_SIZE
    mat_row_size = Q4NX_ROW_SIZE * row_block_per_matrix
    
    
    scalar_in_size = Q4NX_ROW_SIZE * (Q4NX_COL_SIZE//32) *4 # times 4 due to padding
    data_in_size = (Q4NX_ROW_SIZE* Q4NX_COL_SIZE) // 2
    
    CT_vec_in_size  =  mat_col_size  #NOTE: single vec_in buffer store the whole vec_in
    CT_vec_out_size = Q4NX_ROW_SIZE
    
    assert mat_col_size%Q4NX_COL_SIZE == 0
    assert mat_row_size%Q4NX_ROW_SIZE == 0

    Q4NX_BLOCK_BYTE_SIZE = scalar_in_size + data_in_size

    dtype_scalar_data_in = np.dtype[np.uint8]
    dtype_vec_in = np.dtype[bfloat16] 
    dtype_out_acc = np.dtype[np.float32]
    dtype_out = np.dtype[bfloat16]
    
    @device(AIEDevice.npu2)
    def device_body():
        stack_size = 4096
        link_o_name = "mvm_MXFP4.o"

        #byte size of MXfP4's matrix scalar size, per expert
        mat_scal_per_expert_len = scalar_in_size *(row_block_per_matrix*col_block_per_matrix)
        mat_data_per_expert_len = data_in_size *(row_block_per_matrix*col_block_per_matrix)
        
        MATRIX_byte_per_expert = mat_scal_per_expert_len+mat_data_per_expert_len
        OUTPUT_per_Column = mat_row_size # Each shimtile output a different vector, since each column perform MVM on different M

        
        
        CT_scalar_data_in = np.ndarray[ (Q4NX_BLOCK_BYTE_SIZE,), dtype_scalar_data_in]
        CT_out = np.ndarray[ (CT_vec_out_size, ), dtype_out]
        CT_acc = np.ndarray[ (CT_vec_out_size, ), dtype_out_acc]
        CT_vec_in = np.ndarray[ (CT_vec_in_size,), dtype_vec_in]
        ping_pong_ty = np.ndarray[(16,), np.dtype[np.int32]]
        
        dequant_block_func = external_func(
            name=f"MVM_Q4NX_MFP4_block_{Q4NX_ROW_SIZE}_{Q4NX_COL_SIZE}_{Q4NX_COL_STRIDE}",
            inputs=[
                CT_scalar_data_in, CT_scalar_data_in,
                CT_vec_in,           # bfloat16* vec_in
                CT_out,              # bfloat16* output_ping
                CT_out,              # bfloat16* output_pong
                CT_acc,
                np.int32,            # q4nx_mat_row
                np.int32,            # q4nx_mat_col
                ping_pong_ty,        # int32* input_ping_pong_flag
                ping_pong_ty,        # int32* output_ping_pong_flag
                np.int32,            # scalar_data_block_prod_lock
                np.int32,            # scalar_data_block_con_lock
                np.int32,            # vec_in_prod_lock
                np.int32,            # vec_in_con_lock
                np.int32,            # output_prod_lock
                np.int32             # output_con_lock
            ]
            
            )
        zero_int_1 = external_func("zero_int32_1", inputs=[
            ping_pong_ty
        ])    
        TOTAL_CT_PER_COL = 4
        MT_scalar_data_in = np.ndarray[ ( (Q4NX_BLOCK_BYTE_SIZE)*TOTAL_CT_PER_COL,), dtype_scalar_data_in] # times 4 for 4 CT
        MT_out = np.ndarray[ (CT_vec_out_size*TOTAL_CT_PER_COL, ), dtype_out]
                
            

        
        SHIM_x_in_bd_list = [1,1,1,1]  #bd_id in shimtile that setupt for transfer
        SHIM_x_in_MM2S_port_list = [0,0,0,0] # the MM2S port(0 or 1) that the bd_is intended to queue to
        SHIM_x_control_packet_id_list = [25, 27,29,31]
        SHIM_x_control_respose_id_list = [24,26,28,30]
        
        experts_to_fetch_per_col = [30,2,4,6]
        assert len(SHIM_x_in_bd_list) == len(SHIM_x_in_MM2S_port_list) == len(SHIM_x_control_packet_id_list) == len(SHIM_x_control_respose_id_list)
        
        
        shimtile_lists = []
        
        for i in range(len(SHIM_x_in_bd_list)):
        
            shimtile_x_0 = setupu_single_col_MVM_MXFP4_Q4NX( 
                col_index=2+i, stack_size=stack_size, mat_row_size=mat_row_size, mat_col_size=mat_col_size,
                CT_link_o=link_o_name, 
                dequant_block_func=dequant_block_func, zero_int_1=zero_int_1,
              
                Q4NX_BLOCK_BYTE_SIZE=Q4NX_BLOCK_BYTE_SIZE, CT_vec_out_size=CT_vec_out_size,
                CT_vec_in_size=CT_vec_in_size, 
                CT_scalar_data_in=CT_scalar_data_in, CT_out=CT_out, CT_acc=CT_acc, CT_vec_in=CT_vec_in, ping_pong_ty=ping_pong_ty,
                
                MT_scalar_data_in=MT_scalar_data_in, MT_out=MT_out,
                
                MATRIX_byte_per_expert=MATRIX_byte_per_expert, TOTAL_OUTPUT=OUTPUT_per_Column,
                SHM_control_packet_id=SHIM_x_control_packet_id_list[i], SHM_control_response_id=SHIM_x_control_respose_id_list[i]
            )
            shimtile_lists.append(shimtile_x_0)

        
        
        # allocate CT_6_3 for control
        CT_6_3 = tile(6, 3)
        
        CT_to_shimtile_control_bd_id = 10
        CT_to_shimtile_control_bd_port = 1
        CT_from_shimtile_control_bd_id = 11
        CT_from_shimtile_control_bd_port = 1         
        
        #TODO: paramter need to sync with host runtimesequence

                
        CT_control_packet_ty = np.ndarray[ (16, ), np.dtype[np.uint32]]
        CT_to_tile_control_buffer = buffer(CT_6_3, datatype=CT_control_packet_ty)
        control_packet_out_prod_lock = lock(CT_6_3, lock_id=6, init=1)
        control_packet_out_con_lock = lock(CT_6_3, lock_id=7, init=0)
        
        CT_from_tile_control_buffer = buffer(CT_6_3, datatype=CT_control_packet_ty)
        control_packet_in_prod_lock = lock(CT_6_3, lock_id=8, init=1)
        control_packet_in_con_lock = lock(CT_6_3, lock_id=9, init=0)
        
        link_o_name = "host13_run_time_fetch.o"
        runtime_fetch_func = external_func(
            "host13_runtimeFetch_MXFP4_MM_Q4NX_for_MVM", inputs= [
                CT_control_packet_ty, CT_control_packet_ty,
                np.int32, np.int32,
                np.int32, np.int32,
                
                np.int32, np.int32,
                np.int32, np.int32,
                
                # relate to packet flow routing
                np.int32, np.int32,
                
                # The shimtile config for sendint the INPUT
                np.int32, np.int32,
                
                np.int32, np.int32, np.int32
            ]
        )
        
        
        down_proj_constant_offset = 2* expert_per_matrix_type* MATRIX_byte_per_expert 
        @core(CT_6_3, link_o_name, stack_size=stack_size)
        def core_body():

            #NOTE: for now, unroll the loop
            for idx in range(len(SHIM_x_in_bd_list)):
                
                runtime_fetch_func(
                    CT_to_tile_control_buffer, CT_from_tile_control_buffer,
                    constant(48+6), constant(48+7),
                    constant(48+8), constant(48+9),
                    
                    constant(CT_to_shimtile_control_bd_id), constant(CT_from_shimtile_control_bd_id),
                    constant(CT_to_shimtile_control_bd_port), constant(CT_from_shimtile_control_bd_port),
                    
                    constant(SHIM_x_control_packet_id_list[idx]), constant(SHIM_x_control_respose_id_list[idx]),
                    constant(SHIM_x_in_MM2S_port_list[idx]), constant(SHIM_x_in_bd_list[idx]),
                    # matrix byte size for fetching   #The given expert          # constant offset, like from up, gate, down (since up, gate, down matrixes store in one host buffer)
                    constant(MATRIX_byte_per_expert), constant(experts_to_fetch_per_col[idx]), constant(down_proj_constant_offset)
                )
            
        
        @mem(CT_6_3)
        def CT_6_3_dma_body(block):
            s0 = dma_start(DMAChannelDir.S2MM, channel_index=CT_from_shimtile_control_bd_port, dest=block[1], chain=block[2])
            with block[1]:
                use_lock(control_packet_in_prod_lock, LockAction.AcquireGreaterEqual, value=1)
                dma_bd(CT_from_tile_control_buffer, offset=0, len=1,  # len=1 since we expect a single value per read to shimtile
                       bd_id=CT_from_shimtile_control_bd_id)
                use_lock(control_packet_in_con_lock, LockAction.Release, value=1)
                next_bd(block[1])
            with block[2]:
                s1 = dma_start(DMAChannelDir.MM2S, channel_index=CT_to_shimtile_control_bd_port, dest=block[3], chain=block[4])
            with block[3]:
                use_lock(control_packet_out_con_lock, LockAction.AcquireGreaterEqual, value=1)
                #NOTE: the len is something changes dynamicaly
                dma_bd(CT_to_tile_control_buffer, offset=0, len=1, #NOTE: for now
                       bd_id=CT_to_shimtile_control_bd_id) 
                use_lock(control_packet_out_prod_lock, LockAction.Release, value=1)
                next_bd(block[3])
            with block[4]:
                EndOp()
        
        
        
        for i in range(len(shimtile_lists)):
                
            packetflow(
                pkt_id=SHIM_x_control_respose_id_list[i], 
                source=shimtile_lists[i], source_port=WireBundle.TileControl, source_channel=0,
                dest=CT_6_3, dest_port=WireBundle.DMA, dest_channel=CT_from_shimtile_control_bd_port
            )
            packetflow(
                pkt_id=SHIM_x_control_packet_id_list[i],
                source=CT_6_3, source_port=WireBundle.DMA, source_channel=CT_to_shimtile_control_bd_port,
                dest=shimtile_lists[i], dest_port=WireBundle.TileControl,dest_channel=0
            )
        
        @runtime_sequence(
            np.ndarray[(mat_scal_per_expert_len + mat_data_per_expert_len , ), dtype_scalar_data_in],
            np.ndarray[(CT_vec_in_size,), dtype_vec_in ], 
            np.ndarray[(OUTPUT_per_Column, ), dtype_out]
        )
        def sequence(SCALAR_DATA_IN, VEC_IN,  OUT_param):
            pass
            # npu_dma_memcpy_nd(
            #     metadata=SCALAR_DATA_IN_STR,
            #     bd_id=1,
            #     mem = SCALAR_DATA_IN,
            #     offsets = [0,0,0,0],
            #     sizes = [1,1,1, TOTAL_SCALAR_IN + TOTAL_DATA_IN],
            #     strides = [0,0,0,1],
            # )


            # npu_dma_memcpy_nd(
            #     metadata= VEC_in_STR,
            #     bd_id = 0,
            #     mem=VEC_IN,
            #     offsets = [0,0,0,0],
            #     sizes = [1,1,1,CT_vec_in_size ],
            #     strides = [0,0,0,1]
            # )
            

            # npu_dma_memcpy_nd(
            #     metadata=OUT_SHM_STR,
            #     bd_id=2,
            #     mem = OUT_param,
            #     offsets = [0,0,0,0],
            #     sizes = [1,1,1, TOTAL_OUTPUT],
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