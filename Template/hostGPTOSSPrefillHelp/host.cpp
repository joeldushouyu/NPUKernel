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
#include <bit> // std::bit_cast (C++20+)
#include <cstdint>
#include "debug_utils.hpp"
#include <cassert>
#include "typedef.hpp"
#include "npu_utils.hpp"
#include "vm_args.hpp"
#include "utils.hpp"

#include "safe_tensors_util.hpp"
#include "gptossParam.hpp"
#include "MoeRouter.hpp"
#include "MoeMLP.hpp"

namespace po = boost::program_options;

int round_up_to_multiple(int x, int multiple)
{
    return ((x + multiple - 1) / multiple) * multiple;
}

namespace
{

inline std::bfloat16_t float_to_bfloat16(float value)
{
    const uint32_t bits = std::bit_cast<uint32_t>(value);
    const uint32_t lsb = (bits >> 16) & 1u;
    const uint32_t rounding_bias = 0x7FFFu + lsb;
    const uint32_t rounded = bits + rounding_bias;
    const uint16_t bf_bits = static_cast<uint16_t>(rounded >> 16);
    return std::bit_cast<std::bfloat16_t>(bf_bits);
}

} // namespace

#include <fstream>
#include <vector>
#include <string>

int main(int argc, const char *argv[])
{

    // Fix the seed to ensure reproducibility in CI.
    srand(0);

    // now, load the reference version from file
    std::string q4nx_reference_filename = "prefill_data.safetensors";
    safetensors::safetensors_t q4nx_reference_st;
    std::map<std::string, int> q4nx_reference_name_to_tensor_idx;
    const uint8_t *q4nx_reference_ptr;
    {
        if (!load_saftensor_file(q4nx_reference_filename, &q4nx_reference_st, false))
        {
            return -1;
        }
        q4nx_reference_ptr = q4nx_reference_st.mmaped ? q4nx_reference_st.databuffer_addr : q4nx_reference_st.storage.data();
        q4nx_reference_name_to_tensor_idx = name_to_tensor_index(q4nx_reference_st);
    }

    std::bfloat16_t *ref_layer_0_router_logits_ptr;
    std::int64_t *ref_layer_0_top_k_value_indices_ptr;

    std::bfloat16_t *ref_layer_0_top_k_value_ptr;
    std::bfloat16_t *ref_layer_0_top_k_value_after_softmax_ptr;
    uint32_t L = -1;

    {

        // for now, veriy layer 0 data
        safetensors::tensor_t layer_0_router_logits_st;
        safetensors::tensor_t layer_0_top_k_value_indices_st;
        safetensors::tensor_t layer_0_top_k_value_st;
        safetensors::tensor_t layer_0_top_k_value_after_softmax_st;

        retrieveDataPtr<std::bfloat16_t>(
            "layer_0_router_logits",
            q4nx_reference_st, q4nx_reference_ptr,
            q4nx_reference_name_to_tensor_idx,
            layer_0_router_logits_st, &ref_layer_0_router_logits_ptr);
        L = layer_0_router_logits_st.shape[0];

        retrieveDataPtr<std::int64_t>(
            "layer_0_top_k_value_indices",
            q4nx_reference_st, q4nx_reference_ptr,
            q4nx_reference_name_to_tensor_idx,
            layer_0_top_k_value_indices_st, &ref_layer_0_top_k_value_indices_ptr);
        retrieveDataPtr<std::bfloat16_t>(
            "layer_0_top_k_value",
            q4nx_reference_st, q4nx_reference_ptr,
            q4nx_reference_name_to_tensor_idx,
            layer_0_top_k_value_st, &ref_layer_0_top_k_value_ptr);

        retrieveDataPtr<std::bfloat16_t>(
            "layer_0_top_k_value_after_softmax",
            q4nx_reference_st, q4nx_reference_ptr,
            q4nx_reference_name_to_tensor_idx,
            layer_0_top_k_value_after_softmax_st, &ref_layer_0_top_k_value_after_softmax_ptr);
    }

    std::vector<int> layer_0_top_k_value_indices(L * TOP_K);
    std::vector<std::bfloat16_t> layer_0_top_k_value(L * TOP_K);

    // create a unorder map for every expert
    // key is expert id, valueis the L index
    std::unordered_map<int, int> expert_to_index_map;

    moeRouterPrefill<TOP_K, NUM_OF_EXPERT>(
        ref_layer_0_router_logits_ptr,
        expert_to_index_map,
        layer_0_top_k_value.data(),
        (uint32_t *)layer_0_top_k_value_indices.data(),
        L);

    print_error_metrics<std::bfloat16_t, std::bfloat16_t>(
        ref_layer_0_top_k_value_after_softmax_ptr, layer_0_top_k_value.data(),
        1, L, TOP_K, L, TOP_K

    );


    std::cout << "TESTING clamp_bfloat16" << std::endl;
    // Now, test the clamp and non-linear avx code

    constexpr float CLAMP_VAL = 7.0;
    std::vector<std::bfloat16_t> layer_0_gate;
    std::vector<std::bfloat16_t> layer_0_down;

    std::bfloat16_t *ref_layer_0_gate_after_clamp_ptr;
    std::bfloat16_t *ref_layer_0_up_after_clamp_ptr;

    {
        std::bfloat16_t *ref_layer_0_gate_ptr;
        std::bfloat16_t *ref_layer_0_up_ptr;
        // for now, veriy layer 0 data
        safetensors::tensor_t layer_0_gate_st;
        safetensors::tensor_t layer_0_gate_after_clamp_st;
        safetensors::tensor_t layer_0_up_st;
        safetensors::tensor_t layer_0_up_after_clamp_st;

        retrieveDataPtr<std::bfloat16_t>(
            "layer_0_gate",
            q4nx_reference_st, q4nx_reference_ptr,
            q4nx_reference_name_to_tensor_idx,
            layer_0_gate_st, &ref_layer_0_gate_ptr);

        retrieveDataPtr<std::bfloat16_t>(
            "layer_0_gate_clamped",
            q4nx_reference_st, q4nx_reference_ptr,
            q4nx_reference_name_to_tensor_idx,
            layer_0_gate_after_clamp_st, &ref_layer_0_gate_after_clamp_ptr);

        retrieveDataPtr<std::bfloat16_t>(
            "layer_0_up",
            q4nx_reference_st, q4nx_reference_ptr,
            q4nx_reference_name_to_tensor_idx,
            layer_0_up_st, &ref_layer_0_up_ptr);

        retrieveDataPtr<std::bfloat16_t>(
            "layer_0_up_clamped",
            q4nx_reference_st, q4nx_reference_ptr,
            q4nx_reference_name_to_tensor_idx,
            layer_0_up_after_clamp_st, &ref_layer_0_up_after_clamp_ptr);

        layer_0_gate.resize(layer_0_gate_st.shape[0] * layer_0_gate_st.shape[1] * layer_0_gate_st.shape[2]);
        layer_0_down.resize(layer_0_up_st.shape[0] * layer_0_up_st.shape[1] * layer_0_up_st.shape[2]);

        memcpy(layer_0_gate.data(), ref_layer_0_gate_ptr, sizeof(std::bfloat16_t) * layer_0_gate.size());
        memcpy(layer_0_down.data(), ref_layer_0_up_ptr, sizeof(std::bfloat16_t) * layer_0_down.size());
    }

    moeMLP::clamp_bfloat16<-std::numeric_limits<float>::infinity(), CLAMP_VAL>(
        layer_0_gate.data(), layer_0_gate.size());
    print_error_metrics<std::bfloat16_t, std::bfloat16_t>(
        ref_layer_0_gate_after_clamp_ptr, layer_0_gate.data(),
        1,
        1, layer_0_gate.size(), 1, layer_0_gate.size());

    moeMLP::clamp_bfloat16<-CLAMP_VAL, CLAMP_VAL>(
        layer_0_down.data(), layer_0_down.size());
    print_error_metrics<std::bfloat16_t, std::bfloat16_t>(
        ref_layer_0_up_after_clamp_ptr, layer_0_down.data(),
        1,
        1, layer_0_down.size(), 1, layer_0_down.size());


    
        
    const auto bf = [](float v) { return float_to_bfloat16(v); };
    std::vector<std::bfloat16_t> test_vec = {
        bf(-1.0f), bf(1.0f), bf(-10.0f), bf(10.0f), bf(-7.0f), bf(7.1f)
    };
    moeMLP::clamp_bfloat16<-CLAMP_VAL, CLAMP_VAL>(test_vec.data(), test_vec.size());
    for (auto v : test_vec)
    {
        std::cout << static_cast<float>(v) << ", ";
    }
    std::cout << std::endl;




    std::cout << "nonLinear custom op test" << std::endl;

    constexpr float ALPHA = 1.702f;
    std::bfloat16_t* ref_custom_silu_ptr;
    {
        safetensors::tensor_t custom_silu_st;
        retrieveDataPtr<std::bfloat16_t>(
            "layer_0_before_down",
            q4nx_reference_st, q4nx_reference_ptr,
            q4nx_reference_name_to_tensor_idx,
            custom_silu_st, &ref_custom_silu_ptr);
    }

    std::vector<std::bfloat16_t> custom_silu(layer_0_down.size());
    moeMLP::custom_op_avx512(
        custom_silu.data(),
        layer_0_down.data(),
        layer_0_gate.data(),
        ALPHA,
        layer_0_down.size());

    std::vector<std::bfloat16_t> custom_silu_ref(layer_0_down.size());
    moeMLP::custom_op_scalar(
        custom_silu_ref.data(),
        layer_0_down.data(),
        layer_0_gate.data(),
        ALPHA,
        layer_0_down.size());

    double max_abs_err = 0.0;
    double max_rel_err = 0.0;
    for (size_t idx = 0; idx < custom_silu.size(); ++idx)
    {
        const double ref = static_cast<double>(custom_silu_ref[idx]);
        const double val = static_cast<double>(custom_silu[idx]);
        const double diff = std::abs(val - ref);
        max_abs_err = std::max(max_abs_err, diff);

        const double denom = std::max(std::abs(ref), 1e-6);
        max_rel_err = std::max(max_rel_err, diff / denom);
    }
    std::cout << "AVX512 custom op vs scalar -> max_abs_err = "
              << max_abs_err << ", max_rel_err = " << max_rel_err << std::endl;


    print_error_metrics<std::bfloat16_t, std::bfloat16_t>(
        ref_custom_silu_ptr, custom_silu.data(),
        1, 1, layer_0_down.size(), 1, layer_0_down.size()
    );
    return 0;
}
