from platform import release
from re import L
from threading import stack_size
from anyio import Lock
import numpy as np
import sys
from ml_dtypes import bfloat16

from aie.extras.context import mlir_mod_ctx
from aie.dialects.aie import *
from aie.dialects.aiex import *
from aie.helpers.dialects.ext.scf import _for as range_
from aie.extras.dialects.ext.arith import constant, index_cast
from pyparsing import col
from sympy import use
from aie.utils.trace_events_enum import CoreEvent, MemEvent, ShimTileEvent, MemTileEvent
from aie.utils.trace import MemTilePortEvent

from aie.ir import *
from aie.ir import MemRefType, IndexType
from aie.dialects import arith, memref
from aie.dialects.memref import AllocaScopeOp
from aie.extras.dialects.ext.arith import Scalar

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

from mm_CT_setup import define_CT_for_MM
from mm_MT_setup import define_MT_for_MM
from mm_shm_setup import get_shim_A_B_C_str, generate_runtime_sequence
import argparse
def matmul(arch="npu2", trace_size:int=0, M_size:int=0, K_size:int=0, N_size:int=0,
           m=0,k=0,n=0, IS_B_ROW_MAJOR=None, total_row:int=0, total_col:int=0):
    #HARDCODe for now
    # assert(arch=="npu2")
    # assert(M>0 and K>0 and N>0 and m >0 and k >0 and n >0)
    # dev = AIEDevice.npu2
    # total_row = 4 #TODO
    # total_col = 8
    assert IS_B_ROW_MAJOR is not None
    # #TODO:
    # trace_size = 16384 # in byte
    # IS_B_ROW_MAJOR = False
    # M_size = 256
    # K_size = 64
    # N_size = 512
    # m = 64
    # k = 64
    # n =64
    
    r=8
    s=8
    t=8
    
    assert M_size%(m*total_row) == 0
    assert K_size%k == 0
    assert N_size%(n*total_col) == 0
    assert m %r == 0
    assert k %s == 0
    assert n %t == 0

    
    # #tiles is number of mxn this CT needs to produce for
    # tiles = M_div_m * N_div_n
    
    dtype_in = np.dtype[bfloat16]    
    dtype_out = np.dtype[bfloat16]
    dtype_acc = np.dtype[np.float32]
    
    m_times_k = m*k
    m_times_n = m*n
    k_times_n = k*n
    
    A_sz = M_size * K_size
    B_sz = K_size * N_size
    C_sz = M_size * N_size
        
    M_div_m_row = M_size//(m*total_row)
    K_div_k = K_size//k
    N_div_n_col = N_size//(n*total_col)
    
    #TODO: do not optimized it yet
    OPTIMIZED_MODE = m == 128
    @device(AIEDevice.npu2)
    def device_body():
        

        stack_size = 2048
        if not OPTIMIZED_MODE:
            CT_a_ty_len = m_times_k
            CT_out_ty_len = m_times_n
        else:
            CT_a_ty_len = 16*k
            CT_out_ty_len = 32
     
        CT_b_ty_len = k_times_n
         
        
        CT_a_ty = np.ndarray[ (CT_a_ty_len,), dtype_in]
        CT_b_ty = np.ndarray[ (CT_b_ty_len, ), dtype_in]
        CT_out_ty = np.ndarray[ (CT_out_ty_len, ), dtype_out]
        CT_acc_ty = np.ndarray[ (m_times_n, ), dtype_acc]
            
        
        # a_ty = np.ndarray[ (m_times_k,), dtype_in]
        # b_ty = np.ndarray[ (k_times_n, ), dtype_in]
        # out_CT_ty = np.ndarray[ (m_times_n, ), dtype_out]
        # acc_ty = np.ndarray[ (m_times_n, ), dtype_acc]   
        ping_pong_ty = np.ndarray[(1,), np.dtype[np.int32]]


        zero_int_1 = external_func("zero_int32_1", inputs=[
            ping_pong_ty
        ])
        
        mm_func = external_func("matmul_64_64_64_8_8_8_ping_pong_float_acc", inputs=[
            CT_a_ty, CT_a_ty, 
            CT_b_ty, CT_b_ty,
            CT_acc_ty,
            CT_out_ty,
            ping_pong_ty,
            np.int32, np.int32, np.int32,
            np.int32, np.int32, np.int32,
            np.int32
        ])
        
        mm_func_b_col = external_func("matmul_64_64_64_8_8_8_ping_pong_float_acc_col_major", inputs=[
            CT_a_ty, CT_a_ty, 
            CT_b_ty, CT_b_ty,
            CT_acc_ty,
            CT_out_ty,
            ping_pong_ty,
            np.int32, np.int32, np.int32,
            np.int32, np.int32, np.int32,
            np.int32
        ])        
        assert k == 128
        mm_func_optimized = external_func("matmul_128_128_64_8_8_8_ping_pong_float_acc", inputs=[
            CT_a_ty, CT_a_ty,
            CT_b_ty,
            CT_acc_ty,
            CT_out_ty, CT_out_ty,
            ping_pong_ty,
            np.int32,
            np.int32, np.int32, 
            np.int32, np.int32,
            np.int32, np.int32
        ])
        mm_func_b_col_optimized = external_func("matmul_128_128_64_8_8_8_ping_pong_float_acc_col_major", inputs=[
            CT_a_ty, CT_a_ty,
            CT_b_ty,
            CT_acc_ty,
            CT_out_ty, CT_out_ty,
            ping_pong_ty,
            np.int32,
            np.int32, np.int32, 
            np.int32, np.int32,
            np.int32, np.int32
        ])      
        
        

        
        
        CT_list =[[None for _ in range(total_col)] for _ in range(total_row)]
        for row_idx in range(total_row):
            for col_idx in range(total_col):
                CT_list[row_idx][col_idx] =define_CT_for_MM(stack_size=stack_size, col=col_idx, row=2+row_idx, K_div_k=K_div_k,
                         CT_a_ty=CT_a_ty, CT_b_ty=CT_b_ty, CT_out_ty=CT_out_ty, CT_acc_ty=CT_acc_ty, ping_pong_ty=ping_pong_ty,
                         CT_a_ty_len=CT_a_ty_len, CT_b_ty_len=CT_b_ty_len, CT_out_ty_len=CT_out_ty_len,
                         zero_int_1=zero_int_1, mm_func=mm_func, mm_func_b_col=mm_func_b_col,
                         mm_func_optimized=mm_func_optimized, mm_func_b_col_optimized=mm_func_b_col_optimized,
                         IS_B_ROW_MAJOR=IS_B_ROW_MAJOR, OPTIMIZED_MODE=OPTIMIZED_MODE
                         ) 
                
                
        MT_list = [None for _  in range(total_col)]
            
        MT_a_ty_len = m_times_k
        MT_b_ty_len = k_times_n

        MT_a_ty =  np.ndarray[ (MT_a_ty_len,), dtype_in]
        MT_b_ty = np.ndarray[ (MT_b_ty_len,), dtype_in]


        out_MT_size = m_times_n*4
        out_MT_ty = np.ndarray[ (out_MT_size, ), dtype_out]  # gather 4 CT's result at a time                
        for col_idx in range(total_col):

            MT_list[col_idx] = define_MT_for_MM(col=col_idx, 
                                    MT_a_ty=MT_a_ty, MT_b_ty=MT_b_ty, out_MT_ty=out_MT_ty,
                                    out_MT_size=out_MT_size, 
                                    MT_a_ty_len=MT_a_ty_len, MT_b_ty_len=MT_b_ty_len, m_times_n=m_times_n,
                                    r=r, s=s, t= t, m=m, n=n, k=k,
                                    IS_B_ROW_MAJOR=IS_B_ROW_MAJOR
                                    )

        Shim_list = [None for _ in range(max(total_col, total_row))]
        for idx in range(max(total_col, total_row)):
            Shim_list[idx]=tile(col=idx, row=0)
        
        for i in range(len(Shim_list)):
            A_str, B_str, C_str = get_shim_A_B_C_str(i)
            memref.global_(A_str, T.memref( A_sz, T.bf16() ), sym_visibility="public")            
            memref.global_(B_str, T.memref( B_sz, T.bf16()), sym_visibility="public" ) # result outTODO:
            memref.global_(C_str, T.memref(C_sz, T.bf16()), sym_visibility="public")
         
            shim_dma_allocation(A_str, DMAChannelDir.MM2S, 0, i)
            shim_dma_allocation(B_str, DMAChannelDir.MM2S, 1,i)
            shim_dma_allocation(C_str, DMAChannelDir.S2MM, 0, i)
        

        # mt-> shimtile                  
        #SHM to MT mapping, direct mapping
        assert(len(Shim_list)  ==len(MT_list))
        for i in range(len(MT_list)):
            shm_temp = Shim_list[i]
            MT_temp = MT_list[i]
            flow(shm_temp, WireBundle.DMA, 0, MT_temp, WireBundle.DMA, 0)
            flow(shm_temp, WireBundle.DMA, 1, MT_temp, WireBundle.DMA, 1)
            
            flow(MT_temp, WireBundle.DMA, 2, shm_temp, WireBundle.DMA, 0)
            
        # MT to CT mapping
        # A: broadcast to row
        for i in range(total_row):
            # A is broadcast across row from MT to all rows in CT
            MT_temp = MT_list[i]
            row_CTS = CT_list[i]
            for CT_temp in row_CTS:
                flow(MT_temp, WireBundle.DMA, 0, CT_temp, WireBundle.DMA, 0)
        # B: broadcast to all column
        for i in range(total_col):
            MT_temp = MT_list[i]
            for row_id in range(total_row):
                CT_temp =CT_list[row_id][i]
                flow(MT_temp, WireBundle.DMA, 1, CT_temp, WireBundle.DMA, 1 )
        # Result:
        # EACH MT gather 4 CT result
        #MT0: CT0_2-> CT_3_2
        #MT1: CT_
        for row_idx in range(total_row):
            MT_offset = row_idx*2
            for col_idx in range(total_col):
                flow(
                        CT_list[row_idx][col_idx], WireBundle.DMA, 0, 
                        MT_list[MT_offset + (col_idx//4) ], WireBundle.DMA, 2+(col_idx%4)
                        )

        @runtime_sequence(
            np.ndarray[(A_sz, ), dtype_in],
            np.ndarray[(B_sz, ), dtype_in],
            np.ndarray[(C_sz, ), dtype_out]
        )
        def sequence(A,B,C):
            
            
            
            
            list_shim_queue = [  [] for _ in range(len(Shim_list))]
            generate_runtime_sequence(
                A=A,B=B,C=C, M_size=M_size, N_size=N_size,
                K_size=K_size, m=m,n=n,k=k, total_npu_row=total_row, total_npu_col = total_col,
                list_shim_queue=list_shim_queue,IS_B_ROW_MAJOR=IS_B_ROW_MAJOR
            )
            
            #now, wait for every C
            max_C_remain = 0
            for li in list_shim_queue:

                max_C_remain =max( len(li), max_C_remain)


            for _ in range(max_C_remain):
                for shim_index in range(total_col):
                    if len(list_shim_queue[shim_index]) > 0:
                        _,_, C_str = get_shim_A_B_C_str(shim_index)
                        npu_dma_wait(C_str)
                        list_shim_queue[shim_index].pop(0)
          
            
          


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Run matmul with command line arguments.")

    parser.add_argument("arch",type=str)
    parser.add_argument("trace_size", type=int)
    parser.add_argument("M_size", type=int)
    parser.add_argument("K_size", type=int)
    parser.add_argument("N_size", type=int)
    parser.add_argument("m", type=int)
    parser.add_argument("k", type=int)
    parser.add_argument("n", type=int)
    parser.add_argument("IS_B_ROW_MAJOR", type=int)
    parser.add_argument("total_row", type=int)
    parser.add_argument("total_col", type=int)

    args = parser.parse_args()
    
  
    with mlir_mod_ctx() as ctx:
        matmul(
            arch=args.arch,
            trace_size=args.trace_size,
            M_size=args.M_size,
            K_size=args.K_size,
            N_size=args.N_size,
            m=args.m,
            k=args.k,
            n=args.n,
            IS_B_ROW_MAJOR=args.IS_B_ROW_MAJOR==1, # 1 if row major order
            total_row=args.total_row,
            total_col=args.total_col
        )
        res = ctx.module.operation.verify()
        if res == True:
            print(ctx.module)
        else:
            print(res)
