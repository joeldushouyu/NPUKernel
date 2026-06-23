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


#include <fstream>
#include <vector>
#include <string>
#include "gptossDecode.hpp"






// // #include "safe_tensors_util.hpp"
// namespace po = boost::program_options;







int main(int argc, const char *argv[])
{
    GPTOSSTensorData gptoss_data;

    npu_manager npu_instance(npu_device::device_npu2);
    std::string xclbin_name = "build/xclbins/flowArch.xclbin";
    npu_app_desc accel_desc_0;
    accel_desc_0.xclbin_name = xclbin_name;
    accel_desc_0.app_name = "flowArch";
    gptoss_data.app0 = npu_instance.create_app(accel_desc_0);
    
    
    
    // Fix the seed to ensure reproducibility in CI.
    srand(0);
       

    std::string gpt_oss_filename = "gpt-oss-20b.safetensors";
    {
        if(!load_saftensor_file(gpt_oss_filename, &gptoss_data.gpt_oss_st, true)){
            return -1;
        }
        gptoss_data.gpt_oss_weight_ptr = gptoss_data.gpt_oss_st.mmaped ?  gptoss_data.gpt_oss_st.databuffer_addr  : gptoss_data.gpt_oss_st.storage.data();
        gptoss_data.gpt_oss_weight_name_to_tensor_idx = name_to_tensor_index(gptoss_data.gpt_oss_st);
    }

    // now, load the prefill data filename
    std::string prefill_data_filename = "prefill_data.safetensors";
    {
        if(!load_saftensor_file(prefill_data_filename,&gptoss_data.prefill_data_st, true )){
            return -1;
        }
        gptoss_data.prefill_data_ptr = gptoss_data.prefill_data_st.mmaped?  gptoss_data.prefill_data_st.databuffer_addr : gptoss_data.prefill_data_st.storage.data();
        gptoss_data.prefill_data_to_tensor_idx = name_to_tensor_index(gptoss_data.prefill_data_st);
    }

    safetensors::tensor_t input_ids;
    int64_t *input_ids_ptr;
    // {
    //     gptoss_data.prefill_data_st.tensors.at(gptoss_data.prefill_data_to_tensor_idx["input_ids"], &input_ids);
    //     input_ids_ptr = reinterpret_cast<int64_t*>(get_tensor_data_ptr(gptoss_data.prefill_data_ptr, input_ids ));
    // }
    
    retrieveDataPtr<int64_t>(
        "input_ids", gptoss_data.prefill_data_st, gptoss_data.prefill_data_ptr, gptoss_data.prefill_data_to_tensor_idx,
        input_ids, &input_ids_ptr
    );

    // for now, only do thie first token
    decode_token(gptoss_data, 
             input_ids_ptr[0], 0
        );
    std::cout << "Done with decode layer0" << std::endl;
    // // print out thhe input index
    // for(int i = 0; i < input_ids.shape[1]; i++){

    //     std::cout <<input_ids_ptr[i] <<std::endl;
    //     decode_token(gptoss_data, 
    //          input_ids_ptr[i], i
    //     );


    // }


    
    return 0;   
}
