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
#include <cassert>
#include <stdfloat>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <bit>
#include <cstdint>
#include <vector>
#include <thread>
#include <cinttypes>
#include "typedef.hpp"
#include "npu_utils.hpp"
#include "vm_args.hpp"
#include "utils.hpp"
#include "experimental/xrt_kernel.h"
#include "experimental/xrt_queue.h"
#include <iomanip>
#include "error_measure.hpp"
#include <bit>          // std::bit_cast (C++20+)
#include <cstdint>
#include "debug_utils.hpp"

#include "typedef.hpp"
#include "npu_utils.hpp"
#include "vm_args.hpp"
#include "utils.hpp"


#include "addressFetchRuntimeSequence.hpp"

// // #if !defined(SAFETENSORS_CPP_NO_IMPLEMENTATION)
// // #define SAFETENSORS_CPP_IMPLEMENTATION
// // #endif
// // #include "safetensors.hh"

// #include "safe_tensors_util.hpp"
namespace po = boost::program_options;





#include <fstream>
#include <vector>
#include <string>



bool is_magic_number( uint64_t address){
    if ( ((address & 0xF0000000) == 0x60000000) ||
        ((address & 0xF0000000) == 0x70000000) ) {
        return true;
    }
    return false;

}
int main(int argc, const char *argv[])
{   

    // print the pid of this process
    std::cout << "PID: " << getpid() << std::endl;

    // Fix the seed to ensure reproducibility in CI.
    srand(0);
    
    //load the bitstream
    npu_manager npu_instance(npu_device::device_npu2);
    std::string xclbin_name = "build/xclbins/fetch_address.xclbin";
    npu_app_desc accel_desc_0;
    accel_desc_0.xclbin_name = xclbin_name;
    accel_desc_0.app_name = "fetch_address";
    npu_app app_0 = npu_instance.create_app(accel_desc_0);

    
    // generate the runtime sequence for it
    generate_sequence(*app_0.instr_seq);

    buffer<uint8_t> fake_in = app_0.create_bo_buffer<uint8_t>(
        1024*1024, 3 // also include the bias size here
    );
    buffer<uint32_t> address_out = app_0.create_bo_buffer<uint32_t>(
        16, 4
    );


    
    std::cout << "Start the NPU kernel execution ...... " << std::endl;
    // launch the kernel
    time_utils::time_with_unit npu_time = {0.0, "us"};
    npu_time.first = 0;

    auto start = std::chrono::high_resolution_clock::now();    
    fake_in.sync_to_device();
    app_0(fake_in, address_out);
    address_out.sync_from_device();
    auto end = std::chrono::high_resolution_clock::now();
    
    npu_time.first +=std::chrono::duration_cast<std::chrono::microseconds>(end - start).count();
    MSG_BOX_LINE(60, "NPU time with runlist: " << npu_time.first << " us");



    // now 
    uint64_t fake_in_buffer_address = reinterpret_cast<uint64_t>(fake_in.data());
    uint64_t address_out_buffer_address = reinterpret_cast<uint64_t>(address_out.data());
    
    // address that we read from the NPU
    uint32_t lower_fake_in_read_address = address_out[0];
    uint32_t upper_fake_in_read_address = address_out[1] &0xFFFF;

    uint32_t lower_address_out_read_address = address_out[2];
    uint32_t upper_address_out_read_address = address_out[3]&0xFFFF;

    //std::cout << "Debug " << address_out[0] << " " << address_out[1] << " " << address_out[2] << " " << address_out[3] << std::endl;

    // // now print it out for comparsion
    std::cout << "Host virtual address for fake_in_buffer " << std::hex << fake_in_buffer_address << std::endl;
    std::cout << "NPU virtual address for fake_in_buffer " << std::hex << upper_fake_in_read_address << " " << lower_fake_in_read_address << std::endl;

    std::cout << "Host virtual address for address_out " << std::hex << address_out_buffer_address << std::endl;
    std::cout << "NPU virtual address for address_out " << std::hex << upper_address_out_read_address << " " << lower_address_out_read_address << std::endl;

    
    if(is_magic_number(fake_in_buffer_address) || is_magic_number(address_out_buffer_address)){
        std::cout << "At least one of the buffer is in the magic number range" << std::endl;
    }


    // sleep for 10 second
    std::this_thread::sleep_for(std::chrono::seconds(10));
    return 0;   
}
