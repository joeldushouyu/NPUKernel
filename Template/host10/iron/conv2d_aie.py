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

from CT_setup import CT_setup
from MT_setup import setup_MT
import math

from torch import chain_matmul


def round_up_to_multiple(x, multiple):
    return ((x + multiple - 1) // multiple) * multiple



def conv2d():
    
    
    trace_size = 16*1024
    
    # size of image
    
    _Row_in =14 # row len or call height
    _Column_in=56  # col len o call width
    _C_in = 3 #TODO: for now only assume single channel
    _stride=14
    _padding=0 #TODO: should allow padding at npu??
    
    _K_Row = 14
    _K_Column =14
    _C_out =16 # this is depend on number of kernel
    
    _Row_out = math.floor(     (_Row_in+2*_padding - _K_Row)//_stride + 1 )
    _Column_out =  math.floor(     (_Column_in+2*_padding - _K_Column)//_stride + 1 )

    assert _Row_in + 2 * _padding >= _K_Row, "Input height is too small for the kernel size."
    assert _Column_in + 2 * _padding >= _K_Column, "Input width is too small for the kernel size."
    assert _stride > 0, "Stride must be greater than 0."

    r = 4
    s= 8
    t= 4
    
    
    input_indiv_kernel_size = round_up_to_multiple(_K_Row*_K_Column, s) * _C_in
    input_C_out = round_up_to_multiple(_C_out, r)
    #NOTE: while we can easiy round up the kernel of [ C_in, C_out, K_Row*K_Column ] to 
    #[ C_in, round(C_out, r), round(K_Row*K_column, s) ]
    
    #NOTE: for now, we assume CT_input_line_buffer_col is divisible by t, CT_output_line_buffer_col divisible by r
    
    
    #TODO: for now assume 1 CT holds all kernels and matrixes
    CT_kernel_in_size = input_C_out*input_indiv_kernel_size


    
    #NOTE: basically reverse the equation, given I know t(view as ouput_column)
    CT_input_col_process_per_t =  (t-1)*_stride + _K_Column
    
    CT_output_line_buffer_row = _C_out  #TODO: for now, assume all kernels fits into it  
    
    CT_input_line_buffer_row = _K_Row  #NOTE: should be same as _K_row 
    CT_input_line_buffer_col =     CT_input_col_process_per_t  #TODO: need calculate a better value, but for now
    CT_output_line_buffer_col = math.floor(     (CT_input_line_buffer_col +2*_padding - _K_Column)//_stride + 1 )
    
    CT_line_in_buffer_len = _C_in *  (CT_input_line_buffer_row * CT_input_line_buffer_col) #[C_in, Row_in*Column_in]
    CT_line_out_buffer_len = CT_output_line_buffer_row  * CT_output_line_buffer_col 
    
    assert CT_input_line_buffer_col <= _Column_in and _Column_in%CT_input_line_buffer_col ==0 
    assert CT_output_line_buffer_row%r == 0, "not divisible"
    assert CT_input_line_buffer_col % CT_input_col_process_per_t== 0
    assert CT_output_line_buffer_col%t == 0     
    assert (CT_output_line_buffer_col//t)* CT_input_col_process_per_t == CT_input_line_buffer_col
    
    dtype_in = np.dtype[np.float32]
    dtype_out = np.dtype[np.float32]

    
    
    # define MT stuff
    MT_kernel_in_size = CT_kernel_in_size #TODO: muliple by number of CT
    MT_input_line_buffer_row = _K_Row
    MT_input_line_buffer_col = _Column_in  
    MT_output_line_buffer_row = _C_out #TODO: Larger in future
    MT_output_line_buffer_col = _Column_out  
    

    
    MT_line_in_buffer_len =_C_in* MT_input_line_buffer_row* MT_input_line_buffer_col
    MT_line_out_buffer_len =  MT_output_line_buffer_row *  MT_output_line_buffer_col
    @device(AIEDevice.npu2)
    def device_body():
        stack_size = 4096
        Shimtile_0_0 = tile(0,0)
        
        CT_0_2 =CT_setup(
            row=2, col=0, stack_size=stack_size, 
            r=r,s=s,t=t,
            dtype_in=dtype_in, dtype_out=dtype_out,
            CT_output_line_buffer_row=CT_output_line_buffer_row, 
            CT_input_line_buffer_col=CT_input_line_buffer_col,CT_output_line_buffer_col=CT_output_line_buffer_col, CT_input_col_process_per_t=CT_input_col_process_per_t,
            stride=_stride, padding=_padding,  
            CT_kernel_in_size=CT_kernel_in_size,
            CT_line_in_buffer_len =CT_line_in_buffer_len,
            CT_line_out_buffer_len=CT_line_out_buffer_len, 
            link_o_name="conv2d_float.o",
            conv_func_name=f"conv2d_test_kernel_{_C_in}_{_K_Row}_{_K_Column}_in_{r}x{s}x{t}"
            
        )         
        
        MT_0_1 = setup_MT(
            col=0, 
            dtype_in=dtype_in, dtype_out=dtype_out, 
            r=r, t=t,
            _C_in=_C_in,
            CT_input_line_buffer_row_per_channel=CT_input_line_buffer_row, CT_input_line_buffer_col_per_channel=CT_input_line_buffer_col,
            CT_output_line_buffer_row=CT_output_line_buffer_row,     CT_output_line_buffer_col=CT_output_line_buffer_col,
            MT_line_in_buffer_len=MT_line_in_buffer_len, MT_line_out_buffer_len=MT_line_out_buffer_len,
            MT_kernel_in_size=MT_kernel_in_size, CT_kernel_in_size=CT_kernel_in_size,
            MT_input_line_buffer_row_per_channel=MT_input_line_buffer_row, MT_input_line_buffer_col_per_channel=MT_input_line_buffer_col,
            MT_output_line_buffer_row=MT_output_line_buffer_row, MT_output_line_buffer_col=MT_output_line_buffer_col
        )
        
        SHM_kernel_in_size = input_C_out * input_indiv_kernel_size
        SHM_matrix_in_size =  _Row_in * _Column_in * _C_in 
        SHM_matrix_out_size =   _Row_out* _Column_out* _C_out

        
        memref.global_("kernel_SHM", T.memref(SHM_kernel_in_size, T.f32()), sym_visibility="public")
        memref.global_("Mat_SHM", T.memref(SHM_matrix_in_size, T.f32()), sym_visibility="public")
        memref.global_("Out_SHM", T.memref(SHM_matrix_out_size, T.f32()),  sym_visibility="public")
        
        shim_dma_allocation("kernel_SHM", DMAChannelDir.MM2S, 0, 0)
        shim_dma_allocation("Mat_SHM", DMAChannelDir.MM2S, 1, 0 )
        shim_dma_allocation("Out_SHM", DMAChannelDir.S2MM, 0,0)

        flow(Shimtile_0_0, WireBundle.DMA, 0, MT_0_1, WireBundle.DMA, 2)
        flow(MT_0_1, WireBundle.DMA, 2, CT_0_2, WireBundle.DMA,  0)
        
        flow(Shimtile_0_0, WireBundle.DMA, 1, MT_0_1, WireBundle.DMA, 0)
        flow(MT_0_1, WireBundle.DMA, 0, CT_0_2, WireBundle.DMA, 1)
        
        flow(CT_0_2, WireBundle.DMA, 0, MT_0_1, WireBundle.DMA, 1)
        flow(MT_0_1, WireBundle.DMA, 1, Shimtile_0_0, WireBundle.DMA, 0)
    
        
        
        @runtime_sequence(
            np.ndarray[  (SHM_kernel_in_size, ), dtype_in],
            np.ndarray[ (SHM_matrix_in_size, ), dtype_in],
            np.ndarray[ (SHM_matrix_out_size,), dtype_out]
        )
        def sequence(Kernel, Matrix, Output):
            
            # first send kernel and line buffer
            npu_dma_memcpy_nd(
                metadata="kernel_SHM",
                bd_id=0,
                mem=Kernel,
                offsets=[0,0,0,0],
                sizes=[1,1,1,SHM_kernel_in_size],
                strides=[0,0,0,1]
            )
            npu_dma_memcpy_nd(
                metadata="Mat_SHM",
                bd_id=1,
                mem=Matrix,
                offsets=[0,0,0,0],
                sizes = [1,1,1, SHM_matrix_in_size],
                strides=[0,0,0,1]
            )
            
            npu_dma_memcpy_nd(
                metadata="Out_SHM",
                bd_id=2,
                mem=Output,
                offsets=[0,0,0,0],
                sizes=[1,1,1, SHM_matrix_out_size],
                strides=[0,0,0,1],
                issue_token=True
            )
            npu_dma_wait("Out_SHM")
            
            
            
        
with mlir_mod_ctx() as ctx:            
    conv2d()
    res = ctx.module.operation.verify()
    if res == True:
        print(ctx.module)
    else:
        print(res)