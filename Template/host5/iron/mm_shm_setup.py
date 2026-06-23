from re import L
from termios import N_SLIP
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
from sympy import true, use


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

import numpy as np
import numpy.typing as npt



def get_shim_A_B_C_str(col:int):
    return f"A_SHM_{col}",f"B_SHM_{col}",f"C_SHM_{col}", 









def generate_shimtile_sequence_per_k_block(shim_index:int, 
                               total_npu_row:int, total_npu_col:int,
                               mega_block_row_idx:int, mega_block_col_idx:int,
                               M_size:int, K_size:int, N_size:int,
                               m:int, k:int, n:int,
                               A:npt.NDArray, B:npt.NDArray, C:npt.NDArray,
                               shim_wait_queue:list[int],
                               IS_B_ROW_MAJOR:bool
                         
                               ):

    K_div_k = K_size//k
    A_str, B_str, C_str = get_shim_A_B_C_str(shim_index)
    
    #EACH A,B can use 6 id. Ping-pong but every 3 ids
    
    
    if len(shim_wait_queue ) == 2:
        npu_dma_wait(C_str)
        shim_wait_queue.pop(0)
    
    
    A_offset = mega_block_row_idx *(total_npu_row*m) * K_size
    A_offset += shim_index *(m*K_size)


    
    if shim_index < 4 and shim_index< total_npu_row:
        # generate A sequence   
        npu_dma_memcpy_nd(
            metadata=A_str,
            bd_id = 0 if len(shim_wait_queue)%2 == 0 else 1,
            mem=A,
            offsets= [0,0,0,A_offset],
            sizes = [1,K_div_k, m,     k],
            strides=[0,k      , K_size,1],
           
        )
        
        
    #TODO: assume B is row major order for now
    if IS_B_ROW_MAJOR:
        B_offset = mega_block_col_idx * (total_npu_col*n)
        B_offset += shim_index *n

        npu_dma_memcpy_nd(
            metadata=B_str,
            bd_id= 2 if len(shim_wait_queue)%2 == 0 else 3,
            mem=B,
            offsets=[0,0,0,B_offset],
            sizes = [1,K_div_k,   k     ,n],
            strides=[0,k* N_size, N_size,1],
        
        )
    else:
        B_offset = mega_block_col_idx * (total_npu_col*n) * K_size
        B_offset += shim_index *n*K_size

        npu_dma_memcpy_nd(
            metadata=B_str,
            bd_id= 2 if len(shim_wait_queue)%2 == 0 else 3,
            mem=B,
            offsets=[0,0,0,B_offset],
            sizes = [   1,K_div_k,       n,     k],
            strides=[   0,k,             K_size,1]
        
        )
    
    C_offset  = mega_block_col_idx*(n*total_npu_col)
    if(total_npu_col == 8):
        C_offset += (shim_index%2) * (n* 4)  # one CT cover first mx4n, other covert 2nd mx4n
    C_offset += (shim_index//2)* (m*N_size)
    C_offset += mega_block_row_idx*(m*total_npu_row)* N_size

    valid_C=False
    if total_npu_col == 4 and shim_index <  total_npu_row:
        valid_C = True
    elif total_npu_col == 8 and shim_index < total_npu_row*2:
        valid_C = True
    if valid_C :  
        npu_dma_memcpy_nd(
            metadata=C_str,
            bd_id= 14 if len(shim_wait_queue)%2 == 0 else 15,
            mem=C,
            offsets=[0,0,0,C_offset],
            sizes = [1,1, m ,     4*n],
            strides=[0,0, N_size ,1],
            issue_token=True
        )
        shim_wait_queue.append(0)
        

def generate_one_mega_block_sequence(mega_block_row_idx:int, mega_block_col_idx:int,
                                    total_npu_row:int, total_npu_col:int,
                                     M_size, N_size, K_size,
                                     m,k,n,
                                     A:npt.NDArray, B:npt.NDArray,C:npt.NDArray,
                                     list_shim_queue:List[List[int]],
                                        IS_B_ROW_MAJOR:bool
                                     ):
    
  
    
    for shim_index in range(max(total_npu_col, total_npu_row)):
        
        generate_shimtile_sequence_per_k_block(
            shim_index=shim_index, 
            total_npu_col=total_npu_col, total_npu_row=total_npu_row,
            mega_block_col_idx=mega_block_col_idx, mega_block_row_idx=mega_block_row_idx,
            M_size=M_size, K_size=K_size, N_size=N_size,
            m=m,k=k,n=n, 
            A=A,B=B, C=C, 
            shim_wait_queue=list_shim_queue[shim_index],
            IS_B_ROW_MAJOR=IS_B_ROW_MAJOR
        )



def generate_runtime_sequence(
    A:npt.NDArray,
    B:npt.NDArray,
    C:npt.NDArray,
    M_size:int, N_size:int, K_size:int,
    m:int, n:int, k:int,
    total_npu_row:int, total_npu_col:int,
    list_shim_queue:List[List[int]],
    IS_B_ROW_MAJOR:bool
    
):
    M_div_num_row_m = M_size//(m*total_npu_row)
    N_div_num_col_n = N_size//(n*total_npu_col)
    K_div_k = K_size//k    
    # MEGA block is 
    # total_row*m x total_col *n
    mega_block_size = (total_npu_row*m) * (total_npu_col*n)

    assert (M_size*N_size ) % mega_block_size == 0
    
    num_mega_block = (M_size*N_size)//mega_block_size
    assert num_mega_block == N_div_num_col_n *M_div_num_row_m
    
    """C in row_major
    [ num_row*mxnum_col*n_0,   num_row*mxnum_col*n_1, ....... repeat for N//(num_col*n) ]
    .... repeat for M//(num_row*n)
    """
    
    """A in row_major
    [ num_rowxmxk_0,  num_rowxmxk_1 ,.... repeat for K/k],
    [ num_rowxmxk_k,  num_rowxmxk_k+1,.... repeat for K/k],
    .. repeat for M/(num_row*m)
    """
    

    for mega_block_row_idx in range(M_div_num_row_m):
        for mega_block_col_idx in range(N_div_num_col_n):
            generate_one_mega_block_sequence(
                mega_block_row_idx=mega_block_row_idx, mega_block_col_idx=mega_block_col_idx,
                total_npu_row=total_npu_row, total_npu_col=total_npu_col,
                M_size=M_size, N_size=N_size,K_size=K_size,
                m=m, k=k,n=n,
                A=A,B=B,C=C,list_shim_queue=list_shim_queue,
                IS_B_ROW_MAJOR=IS_B_ROW_MAJOR
            )
            
        


# def generate_runtime_for_ith_m(
#                                i:int, shim_index:int,
#                                A:npt.NDArray,
#                                B:npt.NDArray,
#                                C:npt.NDArray,
#                                M_div_m_row:int, K_div_k:int, N_div_n_col:int,
#                                total_row:int, total_col:int,
#                                m:int, k:int, n:int,
#                                M:int, K:int, N:int,
#                                shim_C_list:list[int], # use to determine when should it wait "C"
#                                IS_B_ROW_MAJOR:bool
                          
#                                ):

#     A_str,B_str,C_str = get_shim_A_B_C_str(shim_index)
#     # i is the index of range M_div_m_row from (0, .... M_div_m_row-1)
    
#     if len(shim_C_list) == 2:
#         npu_dma_wait(C_str)
#         shim_C_list.pop(0)
    
#     A_offset = i* (m*total_row) * K
#     A_offset += m*K*shim_index
#     if shim_index <4 and shim_index<total_row  : # only first 4 shimtile send A
#         npu_dma_memcpy_nd(
#             metadata= A_str,
#             bd_id= 0 ,#if i%2 else 8,
#             mem=A,
#             offsets = [0,0,0,  A_offset],
#             sizes=[N_div_n_col, K_div_k, m, k],
#             strides=[0,         k,       K, 1]
            
#         )
#     assert IS_B_ROW_MAJOR==true # TODO: for now
#     B_offset = shim_index *n
#     npu_dma_memcpy_nd(
#         metadata=B_str,
#         bd_id = 1,# if i%2 else 9,
#         mem=B,
#         offsets=[0,0,0,B_offset],
#         sizes=[      1,N_div_n_col,K,n],
#         strides=[    0,  n*total_col,N,1]
        
#     )
#     assert (total_row*total_col)%4 == 0
#     total_C_SHM_COL = total_col//4
#     total_C_SHM_ROW = total_row
#     if shim_index < total_C_SHM_COL*total_C_SHM_ROW :
#         #Result is a m*m_row x n*n_column
#         #[SHIM0 (mx4n), SHIM1(mx4n),
#         #[SHIm2,        SHIM3]
#         C_offset =  i* (m*total_row) * N  
#         if (shim_index%2 == 1 ) and total_col!=4:
#             assert total_col == 8
#             C_offset += 4*n
#         C_offset += (shim_index//2)* m * N
        
#         # If matrix is too large, it will become
#         #[SHIM0, SHIM1,  SHIM0, SHIM1, ..... ]  
#         #[SHIM0, SHIM1, SHIM0, SHIM1]
#         #This reflected in the strids and size
        
#         #recall each MT gather 4 CT result
#         N_div_4n_shm_col = N//(4*n*total_C_SHM_COL)  #MAX  Two SHIM for each mxN
#         npu_dma_memcpy_nd(
#             metadata=C_str,
#             bd_id= 2,# if i%2 else 10,
#             mem=C,
#             offsets=[0,0,0,C_offset],
#             sizes=[  1,      N_div_4n_shm_col ,m,4*n], 
#             strides=[0,    4*n*total_C_SHM_COL,N,1],
#             issue_token=True
            
#         )
#         shim_C_list.append(0)
# def generate_C(
    
#                                    i:int, shim_index:int,
#                                A:npt.NDArray,
#                                B:npt.NDArray,
#                                C:npt.NDArray,
#                                M_div_m_row:int, K_div_k:int, N_div_n_col:int,
#                                total_row:int, total_col:int,
#                                m:int, k:int, n:int,
#                                M:int, K:int, N:int,
#                                shim_C_list:list[int], # use to determine when should it wait "C"
#                                IS_B_ROW_MAJOR:bool
    
# ):
#     A_str,B_str,C_str = get_shim_A_B_C_str(shim_index)    
#     assert (total_row*total_col)%4 == 0
#     total_C_SHM_COL = total_col//4
#     total_C_SHM_ROW = total_row
#     if shim_index < total_C_SHM_COL*total_C_SHM_ROW :
#         #Result is a m*m_row x n*n_column
#         #[SHIM0 (mx4n), SHIM1(mx4n),
#         #[SHIm2,        SHIM3]
#         C_offset =  i* (m*total_row) * N  
#         if (shim_index%2 == 1 ) and total_col!=4:
#             assert total_col == 8
#             C_offset += 4*n
#         C_offset += (shim_index//2)* m * N
        
#         # If matrix is too large, it will become
#         #[SHIM0, SHIM1,  SHIM0, SHIM1, ..... ]  
#         #[SHIM0, SHIM1, SHIM0, SHIM1]
#         #This reflected in the strids and size
        
#         #recall each MT gather 4 CT result
#         N_div_4n_shm_col = N//(4*n*total_C_SHM_COL)  #MAX  Two SHIM for each mxN
#         npu_dma_memcpy_nd(
#             metadata=C_str,
#             bd_id= 2,# if i%2 else 10,
#             mem=C,
#             offsets=[0,0,0,C_offset],
#             sizes=[  1,      N_div_4n_shm_col ,m,4*n], 
#             strides=[0,    4*n*total_C_SHM_COL,N,1],
#             issue_token=True
            
#         )
#         shim_C_list.append(0)