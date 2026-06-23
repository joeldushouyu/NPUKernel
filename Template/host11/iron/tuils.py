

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

def verifyStridesWraps(
    element_type_byte_size:int,
    tileCol:int, tileRow:int,
    inputSizes:list[int], inputStrides:list[int],
    hardwareSizes:list[int], hardwareStrides:list[int],
    skipTransformationChecks:bool
    
):
    assert element_type_byte_size >=1
    
    elemWidth = element_type_byte_size*8
    addressGranularity = 32 # fix 4 byte granduality for xdna2
    # FOR now, only support shimtile
    
    assert tileRow== 0
    assert tileCol > 0 and tileCol <8
    step_bits = 20 # XAIEMLGBL_NOC_MODULE_DMA_BD0_3_D0_STEPSIZE_WIDTH
    wrap_bits = 10 # XAIEMLGBL_NOC_MODULE_DMA_BD0_3_D0_WRAP_WIDTH
    iter_bits = 6
    
    
    
    for i in range(4):
        if inputSizes[i] < 0:
            raise ValueError(f"Size {i} must be a positive integer.")
    if (inputSizes[0] * elemWidth % addressGranularity )!= 0:
       raise ValueError(
            f"Transfer sizes must be multiples of {addressGranularity//8} bytes. "
            f"Size 0 ({inputSizes[0]} elements) at {elemWidth//8} bytes each "
            f"equals {elemWidth//8} bytes, which is not divisible by "
            f"{addressGranularity//8}."
        )
       
    # 3. Verify stride values are valid.
    for i in range(3):
        # Stride is only relevant if the dimension size is > 1.
        if inputSizes[i] > 1 and inputStrides[i] < 1:
            raise ValueError(
                f"Stride {i} must be a positive integer when size {i} > 1, but got {inputStrides[i]}."
            )
    # The fourth-dimension stride can be zero.
    if inputSizes[3] > 1 and inputStrides[3] < 0:
        raise ValueError(
            f"Stride 3 must be a non-negative integer when size 3 > 1, but got {inputStrides[3]}."
        )

    for i in range(4):
        # strides[0] == 1 is okay; its alignment is covered by the transfer size check.
        if i == 0 and inputStrides[i] == 1:
            continue
        if (inputStrides[i] * elemWidth) % addressGranularity != 0:
            msg = (
                f"Stride {i} is {inputStrides[i]} elements * {elemWidth // 8} bytes = "
                f"{(inputStrides[i] * elemWidth) // 8} bytes, which is not divisible by "
                f"{addressGranularity // 8}. "
            )
            raise ValueError(msg)
    if not skipTransformationChecks:
        if hardwareSizes[0] > (1 << wrap_bits) - 1:
            raise ValueError(f"Size 0 exceeds the [0:{(1 << wrap_bits) - 1}] range.")
        if hardwareSizes[1] > (1 << wrap_bits) - 1:
            raise ValueError(f"Size 1 exceeds the [0:{(1 << wrap_bits) - 1}] range.")
        if hardwareSizes[3] > (1 << iter_bits):
            raise ValueError(f"Size 3 exceeds the [1:{1 << iter_bits}] range.")
        if hardwareStrides[0] > (1 << step_bits):
            raise ValueError(f"Stride 0 exceeds the [1:{1 << step_bits}] range.")
        if hardwareStrides[1] > (1 << step_bits):
            raise ValueError(f"Stride 1 exceeds the [1:{1 << step_bits}] range.")
        if hardwareStrides[2] > (1 << step_bits):
            raise ValueError(f"Stride 2 exceeds the [1:{1 << step_bits}] range.")
        # strides[3] exceeding the range is ok iff sizes[3] is one (hw size 0).
        if hardwareStrides[3] > (1 << step_bits) and hardwareSizes[3] > 0:
            raise ValueError(f"Stride 3 exceeds the [1:{1 << step_bits}] range.")

    return True  # Corresponds to C++ success()






def isLinearTransferWithoutTransformation(inputSizes:list[int], 
                                          inputStrides:list[int]
                                          ):
    
  return (inputSizes[1] == 1 and inputSizes[2] == 1 and inputStrides[0] == 1 and
          inputStrides[1] == 0 and inputStrides[2] == 0)


def getHardwareStrideWarps(element_type_byte_size:int,
                           inputSizes:list[int], inputStrides:list[int]
                           ):
    assert len(inputSizes) == 4
    assert len(inputStrides) == 4
    elemWidth = element_type_byte_size*8 # number of bit
    
    addressGranularity = 32 # fixed for xdna2, 4 byte granduality
    
    sizes = [0,0,0,0]
    strides = [0,0,0,0]
    
    if inputSizes[0] == 0:
        # Illegal input, this won't transfer anything at all.
        # Leave it to the verification functions to complain to the user.
        raise ValueError("Invalud inputSize")

    # d0_size, d0_stride
    sizes[0] = inputSizes[0] * elemWidth // addressGranularity
    if (inputStrides[0] * elemWidth < addressGranularity or
            (elemWidth > addressGranularity)):
        # While the hardware cannot transfer less than addressGranularity bits at
        # a time, the user may express a contiguous transfer of multiple
        # elements with a stride smaller than addressGranularity. We can thus set
        # the stride to 1 (encoded in hardware as 0) here to allow such transfers.
        strides[0] = 0
    else:
        strides[0] = inputStrides[0] * elemWidth // addressGranularity - 1

    # d1_size, d1_stride
    sizes[1] = inputSizes[1]
    if inputSizes[1] > 1:
        # Stride only matters if we have more than one iteration.
        strides[1] = inputStrides[1] * elemWidth // addressGranularity - 1

    # d2_size, d2_stride
    sizes[2] = inputSizes[2]
    if inputSizes[2] > 1:
        # Stride only matters if we have more than one iteration.
        strides[2] = inputStrides[2] * elemWidth // addressGranularity - 1

    # iteration_size, iteration_stride
    if inputSizes[3] > 1:
        # Stride only matters if we have more than one iteration.
        sizes[3] = inputSizes[3] - 1
        # Note that the iteration_stride must be positive. However, a zero-stride
        # "repeat" can be encoded by setting a positive repeat_count and setting
        # the size here to 1. This causes the BD to "wrap" at every single
        # iteration, effectively never adding the stride.
        if inputStrides[3] > 0:
            strides[3] = inputStrides[3] * elemWidth // addressGranularity - 1

    
    return sizes, strides



def getOffsetInBytes(element_type_byte_size:int,
                     offsets:list[int], strides:list[int]):

    
    assert element_type_byte_size >0
    
    offset = 0
    assert len(offsets) == 4
    for i in range( 4):
        offset += offsets[i] * strides[i] * element_type_byte_size


def NpuDmaMemcpyNd_NopushToQueue(
    element_type_byte_size:int, # byte size of element, 4byte for float, 2 byte for bfloat16, 1 byte for uint8
    buffer_arg_idx:int,
    channel_direction:DMAChannelDir, channel_index:int,
    tile_row:int, tile_col:int,
    bd_id:int, 
    input_offsets:list[int],
    input_sizes:list[int],
    input_strides:list[int],
    packet:None|list[int], # packet type follw by packet_id
    issue_token:bool
):
    # sanity checkts
    # see reference of https://github.com/Xilinx/mlir-aie/blob/main/lib/Dialect/AIEX/Transforms/AIEDmaToNpu.cpp
    
    assert tile_row == 0, "Only support shimtile for now"
    
    
    # first, reverse the order of inputstride and inputsizes
    input_sizes = list(reversed(input_sizes))
    input_strides = list(reversed(input_strides))
    input_offsets = list(reversed(input_offsets))
    
    sizes, strides = getHardwareStrideWarps(element_type_byte_size=element_type_byte_size,
                                          inputSizes=input_sizes, inputStrides=input_strides
                                          )
    # offset specificed by user
    offset =getOffsetInBytes(
        element_type_byte_size=element_type_byte_size, offsets=input_offsets, strides=strides
    )
    
    skipTransformationChecks = isLinearTransferWithoutTransformation(inputSizes=sizes, inputStrides=strides)
    
    
    check = verifyStridesWraps(
        element_type_byte_size=element_type_byte_size,
        tileRow=tile_row, tileCol=tile_col,
        inputSizes=input_sizes, inputStrides=input_strides,
        hardwareSizes = sizes, hardwareStrides=strides,
        skipTransformationChecks=skipTransformationChecks
    )
    assert check==True
    
    
    assert buffer_arg_idx>=0
    
    buffer_length = input_sizes[0] * element_type_byte_size
    for i in range(1, 4):
        buffer_length *= input_sizes[i]
    
    # buffer_offset should be replace by offset
    EnablePacketFlow = False
    packet_type = 0
    packet_id = 0
    if packet is not None:
        EnablePacketFlow = True
        packet_type = packet[0]
        packet_id = packet[1]
    
    
    if not skipTransformationChecks:
      d0_size = sizes[0];
      d0_stride =  strides[0];

        #d1_size, d1_stride
      d1_size = sizes[1];
      d1_stride = strides[1];

      # d2_stride
      d2_stride = strides[2];
      # d2_size
      d2_size =  sizes[2];
     
    else:
        d0_size = 0
        d0_stride = 1
        
        d1_size = 0
        d1_stride = 1
        
        d2_size = 0
        d2_stride = 1    