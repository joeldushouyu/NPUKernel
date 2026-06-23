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


from setup_moe_CT import moe_router_setup

def vector_scalar_add(arch="npu2", trace_size:int=64*1024 ):
    
    TOPK = 4
    num_of_expert = 32
    hidden_size = 2880

    BLOCK_ROWS=32
    BLOCK_COLS=64
    BLOCK_TILE_ROWS  = 16 # stride for matrix when in column major oder
    BLOCK_SIZE = BLOCK_ROWS * BLOCK_COLS
    
    
    dtype_expert_weight = np.dtype[bfloat16]
    dtype_hidden_in = np.dtype[bfloat16]
    dtype_router_score = np.dtype[bfloat16] # result after the first mlp

   
    bias_pad_to_block_size = ((num_of_expert + BLOCK_SIZE -1)//BLOCK_SIZE ) * BLOCK_SIZE  #pad to BLOCK_SIZE
    
    

    @device(AIEDevice.npu2)
    def device_body():
        stack_size = 4096
        
        COL_INDEX = 6  #NOTE: for now        


        
        CT_x_4, CT_x_3 = moe_router_setup(
            num_of_expert=num_of_expert, TOPK=TOPK, hidden_size=hidden_size,stack_size=stack_size,
            BLOCK_ROWS=BLOCK_ROWS, BLOCK_COLS=BLOCK_COLS, BLOCK_TILE_ROWS=BLOCK_TILE_ROWS,
            BLOCK_SIZE=BLOCK_SIZE,bias_pad_to_block_size = bias_pad_to_block_size,
            dtype_expert_weight=dtype_expert_weight, dtype_hidden_in=dtype_hidden_in,
            dtype_router_score=dtype_router_score, COL_INDEX=COL_INDEX
        )

        Shimtile_x_0 = tile(COL_INDEX,0)
        
        MATRIX_IN_STR = "MATRIX_IN"
        VECTOR_IN_STR = "VECTOR_IN"
        TOPK_OUT_STR = "TOPK_OUT_STR"
        
        MATRIX_IN_SIZE =  hidden_size*num_of_expert 
        BIAS_IN_SIZE =bias_pad_to_block_size  #pad to BLOCK_SIZE
        
        VECTOR_IN_SIZE =  hidden_size
        TOPK_OUT_SIZE = TOPK
        
        memref.global_(MATRIX_IN_STR, T.memref(MATRIX_IN_SIZE+BIAS_IN_SIZE, T.bf16() ), sym_visibility="public")
        memref.global_(VECTOR_IN_STR, T.memref(VECTOR_IN_SIZE, T.bf16()), sym_visibility="public")
        memref.global_(TOPK_OUT_STR, T.memref(TOPK_OUT_SIZE, T.bf16()), sym_visibility="public")
        

        shim_dma_allocation(MATRIX_IN_STR, DMAChannelDir.MM2S, 0, COL_INDEX)
        shim_dma_allocation(VECTOR_IN_STR, DMAChannelDir.MM2S, 1, COL_INDEX)
        shim_dma_allocation(TOPK_OUT_STR, DMAChannelDir.S2MM, 0, COL_INDEX)
        
        flow(Shimtile_x_0, WireBundle.DMA, 0,CT_x_4, WireBundle.DMA, 0)
        flow(Shimtile_x_0, WireBundle.DMA, 1,CT_x_4, WireBundle.DMA, 1)
        
        

        
        flow(CT_x_3, WireBundle.DMA, 0,Shimtile_x_0, WireBundle.DMA, 0)

        @runtime_sequence(
            np.ndarray[(MATRIX_IN_SIZE+BIAS_IN_SIZE, ), dtype_expert_weight],
            np.ndarray[(VECTOR_IN_SIZE,),dtype_hidden_in ],
            np.ndarray[(TOPK_OUT_SIZE, ), dtype_router_score]
        )
        def sequence(mat_in_param, vec_in_param,  vec_out_param):
            npu_dma_memcpy_nd(
                metadata=VECTOR_IN_STR,
                bd_id=1,
                mem=vec_in_param,
                offsets=[0,0,0,0],
                sizes=[1,1,1, VECTOR_IN_SIZE],
                strides=[0,0,0,1]
            )
            npu_dma_memcpy_nd(
                metadata=TOPK_OUT_STR,
                bd_id=2,
                mem=vec_out_param,
                offsets=[0,0,0,0],
                sizes=[1,1,1, TOPK_OUT_SIZE],
                strides=[0,0,0,1],
                issue_token=True
            )
            
            # give the bias blocks first, then weight blocks
            npu_dma_memcpy_nd(
                metadata=MATRIX_IN_STR,
                bd_id=0,
                mem=mat_in_param,
                offsets=[0,0,0,0],
                sizes=[    1,1,1,BIAS_IN_SIZE+MATRIX_IN_SIZE],
                strides=[  0,0,0,1],
            )

            npu_dma_wait(TOPK_OUT_STR)



with mlir_mod_ctx() as ctx:            
    
    vector_scalar_add()
    res = ctx.module.operation.verify()
    if res == True:
        print(ctx.module)
    else:
        print(res)