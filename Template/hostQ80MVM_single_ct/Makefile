#
# This file is licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# Copyright (C) 2024, Advanced Micro Devices, Inc.
# Modified by Alfred

include ../makefiles/common.mk

DEVICE ?= npu2
TRACE_SIZE ?= 0
HOME_DIR := $(shell dirname $(realpath $(firstword $(MAKEFILE_LIST))))/..
HOST_DIR := $(shell dirname $(realpath $(firstword $(MAKEFILE_LIST))))
MlirDIR ?= ${HOME_DIR}/../mlir-aie
# do you want chesscc? compiles slower
ENABLE_CHESSCC ?= 1



Q4NX_ROW ?= 32
Q4NX_COL ?= 256
Q4NX_COL_STRIDE ?= 32
Vector_IN_SIZE ?= 2560
Vector_OUT_SIZE ?= 4096
NUM_CT_PER_COLUMN ?= 1
NUM_OF_COLUMN ?= 1
ENABLE_RMS_NORMALIZATION ?= 0
NX_TYPE ?= "Q80"

IRON_ARGS := ${DEVICE}
IRON_ARGS += ${TRACE_SIZE}
IRON_ARGS += ${Q4NX_ROW}
IRON_ARGS += ${Q4NX_COL}
IRON_ARGS += ${Q4NX_COL_STRIDE}
IRON_ARGS += ${Vector_IN_SIZE}
IRON_ARGS += ${Vector_OUT_SIZE}
IRON_ARGS += ${NUM_CT_PER_COLUMN}
IRON_ARGS += ${NUM_OF_COLUMN}
IRON_ARGS += ${ENABLE_RMS_NORMALIZATION}
IRON_ARGS += ${NX_TYPE}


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


clean_host:
	-@rm -rf build/host


run: ${HOST_C_TARGET} ${XCLBIN_TARGETS} ${INSTS_TARGETS}
	./${HOST_C_TARGET} ${IRON_ARGS} | tee out.log

route: ${IRON_BOTH_MLIR_TARGET}
	mkdir -p routes
	aie-opt --aie-create-pathfinder-flows --aie-find-flows ${<} | aie-translate --aie-flows-to-json > ./routes/route.json
	python visualize.py -j ./routes/route.json


trace: trace.txt
	${MlirDIR}/programming_examples/utils/parse_trace.py --input trace.txt --mlir build/mlir/attention_bf16.mlir  --output attention_bf16.json
	${MlirDIR}/programming_examples/utils/get_trace_summary.py --input attention_bf16.json
