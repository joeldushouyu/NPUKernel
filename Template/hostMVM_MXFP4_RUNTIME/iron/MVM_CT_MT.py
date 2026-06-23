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



def generate_packet_attribute(packet_type:int, packet_id:int):
    return Attribute.parse(f"#aie.packet_info<pkt_type = {packet_type}, pkt_id = {packet_id}>")


def setup_CT_MVM_q4NX(col:int, row:int, stack_size:int,
    CT_scalar_data_in:npt.NDArray,
    CT_out:npt.NDArray, CT_acc:npt.NDArray,
    CT_vec_in: npt.NDArray, ping_pong_ty:npt.NDArray,
    dequant_mvm_func, zero_int_1,
    mat_row_size:int, mat_col_size:int,
    CT_link_o:str):
    
    assert (row >=2 and row<6)
    assert (col>=0 and col<8) 
    
    CT = tile(col=col, row=row)
    
    # data llocations
    CT_scalar_data_in_buffer = [
        buffer(CT, datatype=CT_scalar_data_in, name=f"scalar_in_0_{col}_{row}"),
        buffer(CT, datatype=CT_scalar_data_in, name=f"scalar_in_1_{col}_{row}"),
    ]
    CT_scalar_data_in_prod_lock = lock(CT, lock_id=0, init=2, sym_name=f"CT_scalar_in_prod_lock_{col}_{row}")
    CT_scalar_data_in_con_lock = lock(CT, lock_id=1, init=0, sym_name=f"CT_scalar_in_con_lock_{col}_{row}")


    CT_out_buffer = [
        buffer(CT, datatype=CT_out, name=f"CT_out_0_{col}_{row}"),
        buffer(CT, datatype=CT_out, name=f"CT_out_1_{col}_{row}"),            
    ]
    CT_out_prod_lock = lock(CT, lock_id=4, init=2, sym_name=f"CT_out_prod_lock_{col}_{row}")
    CT_out_con_lock = lock(CT, lock_id=5, init=0, sym_name=f"CT_out_con_lock_{col}_{row}")
    
    CT_vec_in_buffer = [
        buffer(CT, datatype=CT_vec_in, name=f"CT_vec_in_{col}_{row}")
    ]
    CT_vec_in_prod_lock = lock(CT, lock_id=6, init=1)
    CT_vec_in_con_lock = lock(CT, lock_id=7, init=0)
    
    CT_vec_acc_buffer = [
        buffer(CT, datatype=CT_acc)
    ]
    ping_pong_buf =[
        buffer(CT, ping_pong_ty   ),
        buffer(CT, ping_pong_ty   )
    ]
    
    
    @core(CT, CT_link_o, stack_size=stack_size)
    def core_body():
        zero_int_1(ping_pong_buf[0])
        zero_int_1(ping_pong_buf[1])
        
        for _ in range_(0xFFFFFFFF):
            dequant_mvm_func(
            CT_scalar_data_in_buffer[0], CT_scalar_data_in_buffer[1],
            CT_vec_in_buffer[0],
            CT_out_buffer[0], CT_out_buffer[1],
            CT_vec_acc_buffer[0],
            constant(mat_row_size), constant(mat_col_size),
            ping_pong_buf[0], ping_pong_buf[1],
            
            constant(48+ 0), constant(48+1),
            constant(48 + 6), constant(48 + 7),
            constant(48 + 4), constant(48 + 5)
            
            )
    
    @mem(CT)
    def CT_dma_body(block):
        s0 = dma_start(DMAChannelDir.S2MM, 0, dest=block[1], chain=block[3])
        with block[1]:  # receive from MT
            use_lock(CT_scalar_data_in_prod_lock, LockAction.AcquireGreaterEqual, value=1)
            dma_bd(CT_scalar_data_in_buffer[0])
            use_lock(CT_scalar_data_in_con_lock, LockAction.Release, value=1)
            next_bd(block[2])
        with block[2]:
            use_lock(CT_scalar_data_in_prod_lock, LockAction.AcquireGreaterEqual, value=1)
            dma_bd(CT_scalar_data_in_buffer[1])    
            use_lock(CT_scalar_data_in_con_lock, LockAction.Release, value=1)
            next_bd(block[1])
        with block[3]:
            s2 = dma_start(DMAChannelDir.MM2S, 0, dest=block[4], chain=block[6])
        with block[4]: 
            use_lock(CT_out_con_lock, LockAction.AcquireGreaterEqual, value=1)
            dma_bd(CT_out_buffer[0])
            use_lock(CT_out_prod_lock, LockAction.Release, value=1)
            next_bd(block[5])
        with block[5]:
            use_lock(CT_out_con_lock, LockAction.AcquireGreaterEqual, value=1)
            dma_bd(CT_out_buffer[1])
            use_lock(CT_out_prod_lock, LockAction.Release, value=1)
            next_bd(block[4])
        with block[6]:
            s3 = dma_start(DMAChannelDir.S2MM, 1,  dest=block[7], chain=block[8])
        with block[7]:
            use_lock(CT_vec_in_prod_lock, LockAction.AcquireGreaterEqual, value=1)
            dma_bd(CT_vec_in_buffer[0])
            use_lock(CT_vec_in_con_lock, LockAction.Release, value=1)
            next_bd(block[7])
        with block[8]:
            EndOp()
    
    return CT


def setup_MT_MVM_q4nx(col:int,
                      Q4NX_BLOCK_BYTE_SIZE:int,CT_vec_out_size:int,
                      MT_scalar_data_in:npt.NDArray, MT_out:npt.NDArray
                      ):
    
    # setup the memorytile
    TOTAL_CT_PER_COL = 4
    MX_x_1 = tile(col, 1)

    
    MT_scalar_data_in_buffer = [
        buffer(MX_x_1,  MT_scalar_data_in ),
        buffer(MX_x_1, MT_scalar_data_in)
    ]
    MT_scalar_data_CT_0_2_prod_lock = lock(MX_x_1, lock_id=0, init=2)
    MT_scalar_data_CT_0_2_con_lock = lock(MX_x_1, lock_id=1, init=0)
    
    MT_scalar_data_CT_0_3_prod_lock = lock(MX_x_1, lock_id=2, init=2)
    MT_scalar_data_CT_0_3_con_lock = lock(MX_x_1, lock_id=3, init=0)

    MT_scalar_data_CT_0_4_prod_lock = lock(MX_x_1, lock_id=4, init=2)
    MT_scalar_data_CT_0_4_con_lock = lock(MX_x_1, lock_id=5, init=0)
            
    MT_scalar_data_CT_0_5_prod_lock = lock(MX_x_1, lock_id=6, init=2)
    MT_scalar_data_CT_0_5_con_lock = lock(MX_x_1, lock_id=7, init=0)
                    
    MT_out_buffer  = [
        buffer(MX_x_1, MT_out),
        buffer(MX_x_1, MT_out)
    ]
    MT_out_buffer_CT_0_2_prod_lock = lock(MX_x_1, lock_id=8, init=2)
    MT_out_buffer_CT_0_2_con_lock = lock(MX_x_1, lock_id=9, init=0)
    MT_out_buffer_CT_0_3_prod_lock = lock(MX_x_1, lock_id=10, init=2)
    MT_out_buffer_CT_0_3_con_lock = lock(MX_x_1, lock_id=11, init=0)
    MT_out_buffer_CT_0_4_prod_lock = lock(MX_x_1, lock_id=12, init=2)
    MT_out_buffer_CT_0_4_con_lock = lock(MX_x_1, lock_id=13, init=0)
    MT_out_buffer_CT_0_5_prod_lock = lock(MX_x_1, lock_id=14, init=2)
    MT_out_buffer_CT_0_5_con_lock = lock(MX_x_1, lock_id=15, init=0)       
                
    @memtile_dma(MX_x_1)
    def mem_dma_body(block):
        s0 = dma_start(DMAChannelDir.S2MM, channel_index=4, dest=block[1],chain=block[9] )
        with block[1]:
            use_lock(MT_scalar_data_CT_0_2_prod_lock, LockAction.AcquireGreaterEqual, value=1)
            dma_bd(MT_scalar_data_in_buffer[0], offset=0, len=Q4NX_BLOCK_BYTE_SIZE)
            use_lock(MT_scalar_data_CT_0_2_con_lock, LockAction.Release, value=1)
            next_bd(block[2])
        with block[2]:
            use_lock(MT_scalar_data_CT_0_3_prod_lock, LockAction.AcquireGreaterEqual, value=1)
            dma_bd(MT_scalar_data_in_buffer[0], offset=Q4NX_BLOCK_BYTE_SIZE, len=Q4NX_BLOCK_BYTE_SIZE)
            use_lock(MT_scalar_data_CT_0_3_con_lock, LockAction.Release, value=1)
            next_bd(block[3])
        with block[3]:
            use_lock(MT_scalar_data_CT_0_4_prod_lock, LockAction.AcquireGreaterEqual, value=1)
            dma_bd(MT_scalar_data_in_buffer[0], offset=Q4NX_BLOCK_BYTE_SIZE*2, len=Q4NX_BLOCK_BYTE_SIZE)
            use_lock(MT_scalar_data_CT_0_4_con_lock, LockAction.Release, value=1)    
            next_bd(block[4])
        with block[4]:
            use_lock(MT_scalar_data_CT_0_5_prod_lock, LockAction.AcquireGreaterEqual, value=1)
            dma_bd(MT_scalar_data_in_buffer[0], offset=Q4NX_BLOCK_BYTE_SIZE*3, len=Q4NX_BLOCK_BYTE_SIZE)
            use_lock(MT_scalar_data_CT_0_5_con_lock, LockAction.Release, value=1)
            next_bd(block[5])
        with block[5]:
            use_lock(MT_scalar_data_CT_0_2_prod_lock, LockAction.AcquireGreaterEqual, value=1)
            dma_bd(MT_scalar_data_in_buffer[1], offset=0, len=Q4NX_BLOCK_BYTE_SIZE)
            use_lock(MT_scalar_data_CT_0_2_con_lock, LockAction.Release, value=1)
            next_bd(block[6])
        with block[6]:
            use_lock(MT_scalar_data_CT_0_3_prod_lock, LockAction.AcquireGreaterEqual, value=1)
            dma_bd(MT_scalar_data_in_buffer[1], offset=Q4NX_BLOCK_BYTE_SIZE, len=Q4NX_BLOCK_BYTE_SIZE)
            use_lock(MT_scalar_data_CT_0_3_con_lock, LockAction.Release, value=1)
            next_bd(block[7])
        with block[7]:
            use_lock(MT_scalar_data_CT_0_4_prod_lock, LockAction.AcquireGreaterEqual, value=1)
            dma_bd(MT_scalar_data_in_buffer[1], offset=Q4NX_BLOCK_BYTE_SIZE*2, len=Q4NX_BLOCK_BYTE_SIZE)
            use_lock(MT_scalar_data_CT_0_4_con_lock, LockAction.Release, value=1)
            next_bd(block[8])
        with block[8]:
            use_lock(MT_scalar_data_CT_0_5_prod_lock, LockAction.AcquireGreaterEqual, value=1)
            dma_bd(MT_scalar_data_in_buffer[1], offset=Q4NX_BLOCK_BYTE_SIZE*3, len=Q4NX_BLOCK_BYTE_SIZE)
            use_lock(MT_scalar_data_CT_0_5_con_lock, LockAction.Release, value=1)
            next_bd(block[1])
        with block[9]:
            s1 = dma_start(DMAChannelDir.MM2S, 0, dest=block[10], chain=block[12])
        with block[10]:
            use_lock(MT_scalar_data_CT_0_2_con_lock, LockAction.AcquireGreaterEqual, value=1)
            dma_bd(MT_scalar_data_in_buffer[0], offset=0, len=Q4NX_BLOCK_BYTE_SIZE)
            use_lock(MT_scalar_data_CT_0_2_prod_lock, LockAction.Release, value=1)
            next_bd(block[11])
        with block[11]:
            use_lock(MT_scalar_data_CT_0_2_con_lock, LockAction.AcquireGreaterEqual, value=1)
            dma_bd(MT_scalar_data_in_buffer[1], offset=0, len=Q4NX_BLOCK_BYTE_SIZE)
            use_lock(MT_scalar_data_CT_0_2_prod_lock, LockAction.Release, value=1)
            next_bd(block[10])
        with block[12]:
            s2 = dma_start(DMAChannelDir.MM2S, 1, dest=block[13], chain=block[15])
        with block[13]:
            use_lock(MT_scalar_data_CT_0_3_con_lock, LockAction.AcquireGreaterEqual, value=1)
            dma_bd(MT_scalar_data_in_buffer[0], offset=Q4NX_BLOCK_BYTE_SIZE, len=Q4NX_BLOCK_BYTE_SIZE)
            use_lock(MT_scalar_data_CT_0_3_prod_lock, LockAction.Release, value=1)
            next_bd(block[14])
        with block[14]:
            use_lock(MT_scalar_data_CT_0_3_con_lock, LockAction.AcquireGreaterEqual, value=1)
            dma_bd(MT_scalar_data_in_buffer[1], offset=Q4NX_BLOCK_BYTE_SIZE, len=Q4NX_BLOCK_BYTE_SIZE)
            use_lock(MT_scalar_data_CT_0_3_prod_lock, LockAction.Release, value=1)
            next_bd(block[13])
        with block[15]:
            s3 = dma_start(DMAChannelDir.MM2S, 2, dest=block[16], chain=block[18])
        with block[16]:
            use_lock(MT_scalar_data_CT_0_4_con_lock, LockAction.AcquireGreaterEqual, value=1)
            dma_bd(MT_scalar_data_in_buffer[0], offset=Q4NX_BLOCK_BYTE_SIZE*2, len=Q4NX_BLOCK_BYTE_SIZE)
            use_lock(MT_scalar_data_CT_0_4_prod_lock, LockAction.Release, value=1)
            next_bd(block[17])
        with block[17]:
            use_lock(MT_scalar_data_CT_0_4_con_lock, LockAction.AcquireGreaterEqual, value=1)
            dma_bd(MT_scalar_data_in_buffer[1], offset=Q4NX_BLOCK_BYTE_SIZE*2, len=Q4NX_BLOCK_BYTE_SIZE)
            use_lock(MT_scalar_data_CT_0_4_prod_lock, LockAction.Release, value=1)
            next_bd(block[16])
        with block[18]:
            s4 = dma_start(DMAChannelDir.MM2S, 3, dest=block[19], chain=block[21])
        with block[19]:
            use_lock(MT_scalar_data_CT_0_5_con_lock, LockAction.AcquireGreaterEqual, value=1)
            dma_bd(MT_scalar_data_in_buffer[0], offset=Q4NX_BLOCK_BYTE_SIZE*3, len=Q4NX_BLOCK_BYTE_SIZE)
            use_lock(MT_scalar_data_CT_0_5_prod_lock, LockAction.Release, value=1)
            next_bd(block[20])
        with block[20]:
            use_lock(MT_scalar_data_CT_0_5_con_lock, LockAction.AcquireGreaterEqual, value=1)
            dma_bd(MT_scalar_data_in_buffer[1], offset=Q4NX_BLOCK_BYTE_SIZE*3, len=Q4NX_BLOCK_BYTE_SIZE)
            use_lock(MT_scalar_data_CT_0_5_prod_lock, LockAction.Release, value=1)
            next_bd(block[19])
        with block[21]:
            s5 = dma_start(DMAChannelDir.S2MM, channel_index=0, dest=block[22], chain=block[24])
        with block[22]:
            use_lock(MT_out_buffer_CT_0_2_prod_lock, LockAction.AcquireGreaterEqual, value=1)
            dma_bd(MT_out_buffer[0], offset=0, len=CT_vec_out_size)
            use_lock(MT_out_buffer_CT_0_2_con_lock, LockAction.Release, value=1)
            next_bd(block[23])
        with block[23]:
            use_lock(MT_out_buffer_CT_0_2_prod_lock, LockAction.AcquireGreaterEqual, value=1)
            dma_bd(MT_out_buffer[1], offset=0, len=CT_vec_out_size)
            use_lock(MT_out_buffer_CT_0_2_con_lock, LockAction.Release, value=1)
            next_bd(block[22])
        with block[24]:
            s6 = dma_start(DMAChannelDir.S2MM, channel_index=1, dest=block[25], chain=block[27])
        with block[25]:
            use_lock(MT_out_buffer_CT_0_3_prod_lock, LockAction.AcquireGreaterEqual, value=1)
            dma_bd(MT_out_buffer[0], offset=CT_vec_out_size, len=CT_vec_out_size)
            use_lock(MT_out_buffer_CT_0_3_con_lock, LockAction.Release, value=1)
            next_bd(block[26])
        with block[26]:
            use_lock(MT_out_buffer_CT_0_3_prod_lock, LockAction.AcquireGreaterEqual, value=1)
            dma_bd(MT_out_buffer[1], offset=CT_vec_out_size, len=CT_vec_out_size)
            use_lock(MT_out_buffer_CT_0_3_con_lock, LockAction.Release, value=1)
            next_bd(block[25])
        with block[27]:
            s7 = dma_start(DMAChannelDir.S2MM, channel_index=2, dest=block[28], chain=block[30])
        with block[28]:
            use_lock(MT_out_buffer_CT_0_4_prod_lock, LockAction.AcquireGreaterEqual, value=1)
            dma_bd(MT_out_buffer[0], offset=CT_vec_out_size*2, len=CT_vec_out_size)
            use_lock(MT_out_buffer_CT_0_4_con_lock, LockAction.Release, value=1)
            next_bd(block[29])
        with block[29]:
            use_lock(MT_out_buffer_CT_0_4_prod_lock, LockAction.AcquireGreaterEqual, value=1)
            dma_bd(MT_out_buffer[1], offset=CT_vec_out_size*2, len=CT_vec_out_size)
            use_lock(MT_out_buffer_CT_0_4_con_lock, LockAction.Release, value=1)
            next_bd(block[28])
        with block[30]:
            s8 = dma_start(DMAChannelDir.S2MM, channel_index=3, dest=block[31], chain=block[33])
        with block[31]:
            use_lock(MT_out_buffer_CT_0_5_prod_lock, LockAction.AcquireGreaterEqual, value=1)
            dma_bd(MT_out_buffer[0], offset=CT_vec_out_size*3, len=CT_vec_out_size)
            use_lock(MT_out_buffer_CT_0_5_con_lock, LockAction.Release, value=1)
            next_bd(block[32])
        with block[32]:
            use_lock(MT_out_buffer_CT_0_5_prod_lock, LockAction.AcquireGreaterEqual, value=1)
            dma_bd(MT_out_buffer[1], offset=CT_vec_out_size*3, len=CT_vec_out_size)
            use_lock(MT_out_buffer_CT_0_5_con_lock, LockAction.Release, value=1)
            next_bd(block[31])
        with block[33]:
            s7 = dma_start(DMAChannelDir.MM2S, channel_index=4, dest=block[34], chain=block[42])
        with block[34]:
            use_lock(MT_out_buffer_CT_0_2_con_lock, LockAction.AcquireGreaterEqual, value=1)
            dma_bd(MT_out_buffer[0], offset=0, len=CT_vec_out_size)
            use_lock(MT_out_buffer_CT_0_2_prod_lock, LockAction.Release, value=1)
            next_bd(block[35])
        with block[35]:
            use_lock(MT_out_buffer_CT_0_3_con_lock, LockAction.AcquireGreaterEqual, value=1)
            dma_bd(MT_out_buffer[0], offset=CT_vec_out_size, len=CT_vec_out_size)
            use_lock(MT_out_buffer_CT_0_3_prod_lock, LockAction.Release, value=1)
            next_bd(block[36])
        with block[36]:
            use_lock(MT_out_buffer_CT_0_4_con_lock, LockAction.AcquireGreaterEqual, value=1)
            dma_bd(MT_out_buffer[0], offset=CT_vec_out_size*2, len=CT_vec_out_size)
            use_lock(MT_out_buffer_CT_0_4_prod_lock, LockAction.Release, value=1)    
            next_bd(block[37])
        with block[37]:
            use_lock(MT_out_buffer_CT_0_5_con_lock, LockAction.AcquireGreaterEqual, value=1)
            dma_bd(MT_out_buffer[0], offset=CT_vec_out_size*3, len=CT_vec_out_size)
            use_lock(MT_out_buffer_CT_0_5_prod_lock, LockAction.Release, value=1)
            next_bd(block[38])
        with block[38]:
            use_lock(MT_out_buffer_CT_0_2_con_lock, LockAction.AcquireGreaterEqual, value=1)
            dma_bd(MT_out_buffer[1], offset=0, len=CT_vec_out_size)
            use_lock(MT_out_buffer_CT_0_2_prod_lock, LockAction.Release, value=1)
            next_bd(block[39])
        with block[39]:
            use_lock(MT_out_buffer_CT_0_3_con_lock, LockAction.AcquireGreaterEqual, value=1)
            dma_bd(MT_out_buffer[1], offset=CT_vec_out_size, len=CT_vec_out_size)
            use_lock(MT_out_buffer_CT_0_3_prod_lock, LockAction.Release, value=1)
            next_bd(block[40])
        with block[40]:
            use_lock(MT_out_buffer_CT_0_4_con_lock, LockAction.AcquireGreaterEqual, value=1)
            dma_bd(MT_out_buffer[1], offset=CT_vec_out_size*2, len=CT_vec_out_size)
            use_lock(MT_out_buffer_CT_0_4_prod_lock, LockAction.Release, value=1)  
            next_bd(block[41])
        with block[41]:
            use_lock(MT_out_buffer_CT_0_5_con_lock, LockAction.AcquireGreaterEqual, value=1)
            dma_bd(MT_out_buffer[1], offset=CT_vec_out_size*3, len=CT_vec_out_size)
            use_lock(MT_out_buffer_CT_0_5_prod_lock, LockAction.Release, value=1)                
            next_bd(block[34])
        with block[42]:
            EndOp()
    return MX_x_1


def setupu_single_col_MVM_MXFP4_Q4NX(
    col_index:int, 
    stack_size:int,
    
    mat_row_size:int, mat_col_size:int,
    CT_link_o:str,
    dequant_block_func,zero_int_1 ,
    
    Q4NX_BLOCK_BYTE_SIZE:int,
    CT_vec_out_size:int,
    CT_vec_in_size:int,
    
    CT_scalar_data_in:npt.NDArray, CT_out:npt.NDArray,
    CT_acc:npt.NDArray, CT_vec_in:npt.NDArray, ping_pong_ty:npt.NDArray,
    #MT specific
    MT_scalar_data_in:npt.NDArray, MT_out:npt.NDArray,

    #shimtile specific
    MATRIX_byte_per_expert, TOTAL_OUTPUT:int,
    SHM_control_packet_id:int, SHM_control_response_id:int
):
    
    

    TOTAL_CT_PER_COL = 4
    CT_lists = []
    # lets do all rows
    for i in range(TOTAL_CT_PER_COL):
        CT_x=  setup_CT_MVM_q4NX(
        col=col_index, row=2 + i,
        stack_size=stack_size,
        CT_scalar_data_in=CT_scalar_data_in,
        CT_out=CT_out, CT_acc=CT_acc,
        CT_vec_in=CT_vec_in, ping_pong_ty=ping_pong_ty,
        dequant_mvm_func=dequant_block_func, zero_int_1=zero_int_1,
        mat_row_size=mat_row_size//TOTAL_CT_PER_COL, mat_col_size=mat_col_size,
        CT_link_o=CT_link_o
        )
        CT_lists.append(CT_x)

        
    MT_x_1 = setup_MT_MVM_q4nx(
        col=col_index,
        Q4NX_BLOCK_BYTE_SIZE=Q4NX_BLOCK_BYTE_SIZE, CT_vec_out_size=CT_vec_out_size,
        MT_scalar_data_in=MT_scalar_data_in, MT_out=MT_out
    )
    
    
    # allocate the corresponding Shimtiles
    
    shimtile_x_0  = tile(col=col_index,row=0)
    shimtile_x_0.attributes["controlled_id"] = generate_packet_attribute(0, SHM_control_packet_id)

    SCALAR_DATA_IN_STR= f"SCALAR_DATA_IN_SHM_{col_index}"
    VEC_in_STR = f"VEC_IN_{col_index}"
    OUT_SHM_STR = f"OUT_SHM_{col_index}"
    
    
    memref.global_(SCALAR_DATA_IN_STR, T.memref(MATRIX_byte_per_expert, T.i8() ), sym_visibility="public")
    memref.global_(VEC_in_STR, T.memref( CT_vec_in_size,T.i16()), sym_visibility="public")
    memref.global_(OUT_SHM_STR, T.memref(TOTAL_OUTPUT, T.bf16()), sym_visibility="public")
        
    # for shimtile 0
    shim_dma_allocation(SCALAR_DATA_IN_STR, DMAChannelDir.MM2S, 0, col_index)
    shim_dma_allocation(VEC_in_STR, DMAChannelDir.MM2S, 1, col_index)
    shim_dma_allocation(OUT_SHM_STR, DMAChannelDir.S2MM, 0, col_index)


    #data_and_Scalar
    flow(shimtile_x_0, WireBundle.DMA, 0,MT_x_1, WireBundle.DMA, 4)
    flow(MT_x_1, WireBundle.DMA, 0, CT_lists[0], WireBundle.DMA, 0)
    flow(MT_x_1, WireBundle.DMA, 1, CT_lists[1], WireBundle.DMA, 0)
    flow(MT_x_1, WireBundle.DMA, 2, CT_lists[2], WireBundle.DMA, 0)
    flow(MT_x_1, WireBundle.DMA, 3, CT_lists[3], WireBundle.DMA, 0)
    
    # vector in is broadcast to all 
    flow(shimtile_x_0, WireBundle.DMA, 1, CT_lists[0], WireBundle.DMA, 1)
    flow(shimtile_x_0, WireBundle.DMA, 1, CT_lists[1], WireBundle.DMA, 1)
    flow(shimtile_x_0, WireBundle.DMA, 1, CT_lists[2], WireBundle.DMA, 1)
    flow(shimtile_x_0, WireBundle.DMA, 1, CT_lists[3], WireBundle.DMA, 1)
    
    
    flow(CT_lists[0], WireBundle.DMA, 0,MT_x_1, WireBundle.DMA, 0)
    flow(CT_lists[1], WireBundle.DMA, 0, MT_x_1, WireBundle.DMA, 1)
    flow(CT_lists[2], WireBundle.DMA, 0, MT_x_1, WireBundle.DMA, 2)
    flow(CT_lists[3], WireBundle.DMA, 0, MT_x_1, WireBundle.DMA, 3)
    flow(MT_x_1, WireBundle.DMA, 4, shimtile_x_0, WireBundle.DMA, 0)

    return shimtile_x_0