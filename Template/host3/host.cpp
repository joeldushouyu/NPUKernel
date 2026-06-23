//===- test.cpp -------------------------------------------000---*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Copyright (C) 2024, Advanced Micro Devices, Inc.
//
//===----------------------------------------------------------------------===//
#include <bits/stdc++.h>
#include <boost/program_options.hpp>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdfloat>
#include "debug_utils.hpp"

#include "typedef.hpp"
#include "npu_utils.hpp"
#include "vm_args.hpp"
#include "utils.hpp"
#include "mvm_sequence.hpp"
#include "experimental/xrt_kernel.h"
#include "experimental/xrt_queue.h"


#define IN_DATATYPE int8_t
#define OUT_DATATYPE int8_t


int main(int argc, const char *argv[]) {
    std::vector<uint32_t> instr_v;
    int app_id = 1;
    if (argc > 1){
        app_id = atoi(argv[1]);
    }


    int IN_SIZE;
    int OUT_SIZE;

    if(app_id == 1){
        IN_SIZE = 260; //4 byte for packet header of both Shim->MT->CT 
        OUT_SIZE = 256;
    }
    else{
        IN_SIZE = 260;
        OUT_SIZE = 256;
    }
    OUT_SIZE = 264;// 4 byte for packet header (CT->MT) then another 4 byte (MT->shimtile)
    std::cout << "APP id is " <<  app_id << std::endl;


    
    npu_manager npu_instance(npu_device::device_npu2);
    if (VERBOSE >= 1){
        npu_instance.get_npu_power(true);
        npu_instance.print_npu_info();
    }




    npu_app_desc accel_desc_0;
    accel_desc_0.xclbin_name = "build/xclbins/aie.xclbin";
    accel_desc_0.app_name = "aie";

    npu_app app_0 = npu_instance.create_app(accel_desc_0);
    app_0.instr_seq->from_file("build/insts/aie.txt");

    
    buffer<IN_DATATYPE> app0_in = app_0.create_bo_buffer<IN_DATATYPE>(IN_SIZE, 3);
    buffer<OUT_DATATYPE> app0_out = app_0.create_bo_buffer<OUT_DATATYPE>(OUT_SIZE, 4);




    std::vector<IN_DATATYPE> srcVecA(IN_SIZE);
    for (int i = 0; i < IN_SIZE; i++){
        if (i < 4){
            if(app_id == 1){
                app0_in[0] = 7; // packet id matters
                app0_in[1] = 0xf;  // the top 3 byte doesn't matter for now
                app0_in[2] = 0x10;
                app0_in[3] = 0xf0;
                // srcVecA[i] = 1;
            }
            else{

                srcVecA[i] = 0;
                app0_in[i] = srcVecA[i];
            }
        }
        else{
            srcVecA[i] = i % 10;
            app0_in[i] = srcVecA[i];
        }
    }

    // copy the reference data to app_0_in

    app0_in.sync_to_device();

    app_0(app0_in, app0_out);
    app0_out.sync_from_device();




    int errors = 0;

    // packet is in LSB order
    uint8_t d = static_cast<uint8_t>(*(app0_out.data()));
    uint8_t c = static_cast<uint8_t>(*(app0_out.data()+1));
    uint8_t b = static_cast<uint8_t>(*(app0_out.data()+2));
    uint8_t a = static_cast<uint8_t>(*(app0_out.data()+3));
    unsigned int packet_header_receive_1 = (a << 24) | (b << 16) | (c << 8) | d;
    // Print each variable as a 2-digit hex value
    std::cout << "a: 0x" << std::hex << std::setw(2) << std::setfill('0') << +a << std::endl;
    std::cout << "b: 0x" << std::hex << std::setw(2) << std::setfill('0') << +b << std::endl;
    std::cout << "c: 0x" << std::hex << std::setw(2) << std::setfill('0') << +c << std::endl;
    std::cout << "d: 0x" << std::hex << std::setw(2) << std::setfill('0') << +d << std::endl;

    std::cout << "Header 0(CT->MT): 0x" << std::hex << std::uppercase << packet_header_receive_1 << std::endl;

    // packet is in LSB order
    d = static_cast<uint8_t>(*(app0_out.data()+4));
    c = static_cast<uint8_t>(*(app0_out.data()+5));
    b = static_cast<uint8_t>(*(app0_out.data()+6));
    a = static_cast<uint8_t>(*(app0_out.data()+7));
    unsigned int packet_header_receive_2 = (a << 24) | (b << 16) | (c << 8) | d;
    // Print each variable as a 2-digit hex value
    std::cout << "a: 0x" << std::hex << std::setw(2) << std::setfill('0') << +a << std::endl;
    std::cout << "b: 0x" << std::hex << std::setw(2) << std::setfill('0') << +b << std::endl;
    std::cout << "c: 0x" << std::hex << std::setw(2) << std::setfill('0') << +c << std::endl;
    std::cout << "d: 0x" << std::hex << std::setw(2) << std::setfill('0') << +d << std::endl;

    std::cout << "Header 0(CT->MT): 0x" << std::hex << std::uppercase << packet_header_receive_2 << std::endl;

    int result_offset = 8; // 4 byte of header come out of it
    int input_offset = 4; // 4 byte pass into it
    for (uint32_t i = result_offset; i < OUT_SIZE; i++) {
        uint32_t ref;
        if(app_id == 1){
        ref = srcVecA[i+( input_offset - result_offset)] * 3; // ref for the first input packet
        }
        else{
            ref = srcVecA[i+ ( input_offset - result_offset) ] + 2;
        }
        if (*(app0_out.data() + i ) != ref) { // plus 4 to get ride of the 4 byte packet header that
            std::cout << "Error in output " << std::to_string(app0_out[i])
                    << " != " <<  std::to_string(ref) << " at i " << i << std::endl;
            errors++;
        } else
        ;
            // std::cout << "Correct output " << std::to_string(bufOut[i])
            //           << " == " << ref << std::endl;
        }

    if (!errors) {
        std::cout << "\nPASS!\n\n";
        return 0;
    }

    std::cout << "\nfailed.\n\n";
    return 1;
}