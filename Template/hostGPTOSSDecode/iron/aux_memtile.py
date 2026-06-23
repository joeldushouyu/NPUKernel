import numpy as np
import sys

from ml_dtypes import bfloat16
from aie.extras.context import mlir_mod_ctx
import aie.dialects.aie as aie
import aie.dialects.aiex as aiex
from aie.helpers.dialects.ext.scf import _for as range_
import aie.utils.trace as trace_utils
from aie.utils.trace import MemTilePortEvent, MemTileEvent, PortEvent
from aie.utils.trace_events_enum import CoreEvent, MemEvent, ShimTileEvent, MemTileEvent
from aie.dialects import memref

from utils import mlir_context, tile_with_location, lock_acquire, lock_release

def aux_memtile(tile: tile_with_location, ctx: mlir_context):

    mt = tile.tile
    mt_row = tile.row
    mt_col = tile.col

    DH = ctx.parameters["DH"]
    D = ctx.parameters["D"]
    D_PADDED_Q4NX_COL = ctx.parameters["D_PADDED_Q4NX_COL"]
    D_PADDED_FOUR_Q4NX_ROW = ctx.parameters["D_PADDED_FOUR_Q4NX_ROW"]
    Q4NX_ROW = ctx.parameters["Q4NX_ROW"]
    repeats = D_PADDED_Q4NX_COL // Q4NX_ROW // 16 # NOTE: configure for q4nx, and num of CT, but for now
    
    down_repeats = (D_PADDED_FOUR_Q4NX_ROW)//Q4NX_ROW// 4  # each column process separate expert
    
    q_ty = ctx.data_tys["q_ty"]
    out_ty = ctx.data_tys["out_ty"]

    down_ty = ctx.data_tys["down_ty"]
    down_prod_lock = aie.lock(mt, lock_id = 0, init = down_repeats)
    down_cons_lock = aie.lock(mt, lock_id = 1, init = 0)
    q_prod_lock = aie.lock(mt, lock_id = 2, init = 1)
    q_cons_lock_0 = aie.lock(mt, lock_id = 3, init = 0)
    q_cons_lock_1 = aie.lock(mt, lock_id = 4, init = 0)
    q_cons_lock_2 = aie.lock(mt, lock_id = 5, init = 0)
    q_cons_lock_3 = aie.lock(mt, lock_id = 6, init = 0)
    o_prod_lock_0 = aie.lock(mt, lock_id = 7, init = repeats)
    o_prod_lock_1 = aie.lock(mt, lock_id = 8, init = 0)
    o_prod_lock_2 = aie.lock(mt, lock_id = 9, init = 0)
    o_prod_lock_3 = aie.lock(mt, lock_id = 10, init = 0)
    o_cons_lock = aie.lock(mt, lock_id = 11, init = 0)

    q_buffer = aie.buffer(tile = mt, datatype = q_ty, name = f"q_buffer_{mt_row}_{mt_col}")
    o_buffer = aie.buffer(tile = mt, datatype = out_ty, name = f"o_buffer_{mt_row}_{mt_col}")

    G = ctx.parameters["kv_groups"]

    down_buffer = aie.buffer(tile = mt, datatype = down_ty, name = f"down_buffer_{mt_row}_{mt_col}")
    @aie.memtile_dma(mt)
    def memtile_dma_body(block):
        with block[0]:
            aie.dma_start(channel_dir = aie.DMAChannelDir.S2MM, channel_index = 0, dest = block[1], chain = block[3])

        with block[1]:
            lock_acquire(down_prod_lock, down_repeats)
            aie.dma_bd(down_buffer)
            lock_release(down_cons_lock, down_repeats)
            aie.next_bd(block[2])

        with block[2]:
            lock_acquire(down_prod_lock,down_repeats)
            aie.dma_bd(down_buffer)
            lock_release(down_cons_lock, down_repeats)
            aie.next_bd(block[1])


        with block[3]:
            aie.dma_start(channel_dir = aie.DMAChannelDir.MM2S, channel_index = 0, dest = block[4], chain = block[5])

        with block[4]:
            lock_acquire(down_cons_lock, 1)
            aie.dma_bd_packet(0, 0)
            aie.dma_bd(down_buffer)
            lock_release(down_prod_lock, 1)
            aie.next_bd(block[4])


        with block[5]:

            aie.EndOp()