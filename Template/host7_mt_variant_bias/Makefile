#
# This file is licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# Copyright (C) 2024, Advanced Micro Devices, Inc.
# Modified by Alfred
CXXFLAGS?= -O3 -march=native -mavx512f -mavx512bf16
include ../makefiles/common.mk

DEVICE ?= npu2
TRACE_SIZE ?= 0
HOME_DIR := $(shell dirname $(realpath $(firstword $(MAKEFILE_LIST))))/..
HOST_DIR := $(shell dirname $(realpath $(firstword $(MAKEFILE_LIST))))
MlirDIR ?= ${HOME_DIR}/../mlir-aie
# do you want chesscc? compiles slower
ENABLE_CHESSCC ?= 1

M=512
K=2560
N=256
m=128
k=256
n=64
IS_B_ROW_MAJOR?=0
row_num= 4
col_num= 8
r=8
s=8
t=8
ENABLE_AXI4 ?= 1
IS_B_COL_MAJOR_S_T_ROW_MAJOR?=0  # only vaild when B is Col major. True if B is Col major, but sxt block is row major
IS_BFLOAT16_OUT_TY?=1 # 1 if output in bfloat16, else output in float32 type
ADD_BIAS?=1 # 1 if add bias, 0 else wise
OUTPUT_MODE?=3 # 0 oputput directly, 1 with gelu
OUTPUT_CLAMP?=1 # 1 if clamp output, 0 else wise

IRON_ARGS := ${DEVICE}
IRON_ARGS += ${TRACE_SIZE}
IRON_ARGS += ${M}
IRON_ARGS += ${K}
IRON_ARGS += ${N}
IRON_ARGS += ${m}
IRON_ARGS += ${k}
IRON_ARGS += ${n}
IRON_ARGS += ${IS_B_ROW_MAJOR}
IRON_ARGS += ${row_num}
IRON_ARGS += ${col_num}
IRON_ARGS += ${r}
IRON_ARGS += ${s}
IRON_ARGS += ${t}
IRON_ARGS += ${ENABLE_AXI4}
IRON_ARGS += ${IS_B_COL_MAJOR_S_T_ROW_MAJOR}
IRON_ARGS += ${IS_BFLOAT16_OUT_TY}
IRON_ARGS += ${ADD_BIAS}
IRON_ARGS += ${OUTPUT_MODE}
IRON_ARGS += ${OUTPUT_CLAMP}
# Kernel makefile
include ../makefiles/kernel.mk

# Bitstream makefile
include ../makefiles/bitstream.mk
include ../makefiles/mlir_bitstream.mk

# Host makefile
include ../makefiles/host.mk

.PHONY: run all kernel link bitstream host clean instructions
all: ${XCLBIN_TARGETS} ${INSTS_TARGETS} ${HOST_C_TARGET}

clean:
	-@rm -rf build 
	-@rm -rf log
	-@rm -rf *.exe
	-@rm -rf trace*
	-@rm -rf routes
	-@rm -rf *.json

test:
	echo "test"
	echo ${AIEOPT_DIR}


kernel: ${KERNEL_OBJS}


instructions: ${INSTS_TARGETS}



bitstream: ${XCLBIN_TARGETS}


host: ${HOST_C_TARGET}

mlir_test:
	python ./iron/mm_bf16_accf32_aie.py ${IRON_ARGS}

clean_host:
	-@rm -rf build/host


run: ${HOST_C_TARGET} ${XCLBIN_TARGETS} ${INSTS_TARGETS}
	./${HOST_C_TARGET} ${IRON_ARGS} | tee out.log

route: ${IRON_BOTH_MLIR_TARGET}
	mkdir -p routes
	aie-opt --aie-create-pathfinder-flows --aie-find-flows ${<} | aie-translate --aie-flows-to-json > ./routes/route.json
	python ../visualize.py -j ./routes/route.json


trace: trace.txt
	${MlirDIR}/programming_examples/utils/parse_trace.py --input trace.txt --mlir build/mlir/mm_bf16_accf32.mlir  --output mm.json
	${MlirDIR}/programming_examples/utils/get_trace_summary.py --input mm.json
