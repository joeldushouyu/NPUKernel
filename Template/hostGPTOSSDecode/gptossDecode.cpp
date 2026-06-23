#include "gptossDecode.hpp"
#include "decodeRuntimeSequence.hpp"
#include <iomanip>

void mvm(
    const std::bfloat16_t* matrix,
    const std::bfloat16_t* vector,
    int rows,
    int cols,
    std::bfloat16_t* output
) {
    for (int i = 0; i < rows; ++i) {
        float sum = 0.0f;
        for (int j = 0; j < cols; ++j) {
            sum += static_cast<float>(matrix[i * cols + j]) * static_cast<float>(vector[j]);
        }
        output[i] = static_cast<std::bfloat16_t>(sum);
    }
}


// Apply Rotary Positional Embedding (RoPE)
// Shapes: [seq_len, num_heads, head_dim]
void apply_rotary_pos_emb(
    std::vector<std::bfloat16_t>& query,  // query_states in flattened format [batch_size * seq_len * (num_heads * head_dim)]
    std::vector<std::bfloat16_t>& key,    // key_states in flattened format [batch_size * seq_len * (num_kv_heads * head_dim)]
    const std::vector<std::bfloat16_t>& cos, // cos values [head_dim/2] for single position
    const std::vector<std::bfloat16_t>& sin, // sin values [head_dim/2] for single position
    int batch_size,
    int seq_len,
    int num_q_heads,
    int num_k_heads,
    int head_dim
) {
    int head_dim_half = head_dim / 2;
    int q_hidden_size = num_q_heads * head_dim;
    int k_hidden_size = num_k_heads * head_dim;

    // --- Apply RoPE to query: [batch_size, seq_len, num_heads * head_dim] ---
    for (int b = 0; b < batch_size; b++) {
        for (int s = 0; s < seq_len; s++) {
            for (int h = 0; h < num_q_heads; h++) {
                for (int i = 0; i < head_dim_half; i++) {
                    int base_idx = (b * seq_len + s) * q_hidden_size + h * head_dim;
                    int idx1 = base_idx + i;
                    int idx2 = base_idx + i + head_dim_half;

                    float q1 = static_cast<float>(query[idx1]);
                    float q2 = static_cast<float>(query[idx2]);

                    float c = static_cast<float>(cos[i]);
                    float s_ = static_cast<float>(sin[i]);

                    query[idx1] = std::bfloat16_t(q1 * c - q2 * s_);
                    query[idx2] = std::bfloat16_t(q1 * s_ + q2 * c);
                }
            }
        }
    }

    // --- Apply RoPE to key: [batch_size, seq_len, num_kv_heads * head_dim] ---
    for (int b = 0; b < batch_size; b++) {
        for (int s = 0; s < seq_len; s++) {
            for (int h = 0; h < num_k_heads; h++) {
                for (int i = 0; i < head_dim_half; i++) {
                    int base_idx = (b * seq_len + s) * k_hidden_size + h * head_dim;
                    int idx1 = base_idx + i;
                    int idx2 = base_idx + i + head_dim_half;

                    float k1 = static_cast<float>(key[idx1]);
                    float k2 = static_cast<float>(key[idx2]);

                    float c = static_cast<float>(cos[i]);
                    float s_ = static_cast<float>(sin[i]);

                    key[idx1] = std::bfloat16_t(k1 * c - k2 * s_);
                    key[idx2] = std::bfloat16_t(k1 * s_ + k2 * c);
                }
            }
        }
    }
}

void rotary_forward_single_position(
    const float* inv_freq,
    int position_id,
    float attention_scaling,
    std::bfloat16_t* cos_out,
    std::bfloat16_t* sin_out, //each rope is head_dim //2
    int headdim_div_2)  // = d/2
{
    float pos = static_cast<float>(position_id);

    for (std::size_t i = 0; i < headdim_div_2; i++) {
        float freq = pos * inv_freq[i];     // multiply
        cos_out[i] = std::cos(freq) * attention_scaling;
        sin_out[i] = std::sin(freq) * attention_scaling;
    }
}

void decode_token(GPTOSSTensorData & gptoss_data, int64_t input_token, int position_id){

    // NOTE: for now assume the embedding is already done

    safetensors::tensor_t input_embedding;
    std::bfloat16_t* input_embedding_ptr;
    retrieveDataPtr<std::bfloat16_t>(
        "after_input_embedding", gptoss_data.prefill_data_st, gptoss_data.prefill_data_ptr, 
        gptoss_data.prefill_data_to_tensor_idx,
        input_embedding, &input_embedding_ptr
    );

    safetensors::tensor_t rope_invert_freq;
    float* rope_invert_freq_ptr;
    retrieveDataPtr<float>(
        "rope_invert_freq", gptoss_data.prefill_data_st, gptoss_data.prefill_data_ptr, 
        gptoss_data.prefill_data_to_tensor_idx,
        rope_invert_freq, &rope_invert_freq_ptr
    );




    std::vector<std::bfloat16_t> hidden_state(gptoss_data.hidden_size);
    int input_embedding_offset = position_id*gptoss_data.hidden_size;
    memcpy( hidden_state.data(), input_embedding_ptr+input_embedding_offset, sizeof(std::bfloat16_t)*gptoss_data.hidden_size);



    // now, first calculate the rope cache for this position_id
    std::vector<std::bfloat16_t> cos_sine_rope(gptoss_data.head_dim);
    
    rotary_forward_single_position(
        rope_invert_freq_ptr, 
        position_id, gptoss_data.rope_scaling,
        cos_sine_rope.data(), cos_sine_rope.data() + gptoss_data.head_dim/2,gptoss_data.head_dim/2 
    );

    /*
    {
        // load the cos sine rope value for reference comparsion
        safetensors::tensor_t position_embedding_cos;
        safetensors::tensor_t position_embedding_sin;
        std::bfloat16_t* pos_emb_cos_ptr;
        std::bfloat16_t* pos_emb_sin_ptr;
        
        retrieveDataPtr<std::bfloat16_t>(
            "position_embeddings_cos", gptoss_data.prefill_data_st, gptoss_data.prefill_data_ptr,
            gptoss_data.prefill_data_to_tensor_idx,
            position_embedding_cos, &pos_emb_cos_ptr 
        );

        
        retrieveDataPtr<std::bfloat16_t>(
            "position_embeddings_sin", gptoss_data.prefill_data_st, gptoss_data.prefill_data_ptr,
            gptoss_data.prefill_data_to_tensor_idx,
            position_embedding_sin, &pos_emb_sin_ptr 
        );

        std::cout << "rope cosine/sine error" << std::endl;
        print_error_metrics<std::bfloat16_t, std::bfloat16_t>(
            cos_sine_rope.data(), 
            pos_emb_cos_ptr + (gptoss_data.head_dim/2) * position_id,
            1, gptoss_data.head_dim/2, 1,
              gptoss_data.head_dim/2, 1
        );
        print_error_metrics<std::bfloat16_t, std::bfloat16_t>(
            cos_sine_rope.data()+gptoss_data.head_dim/2, 
            pos_emb_sin_ptr + (gptoss_data.head_dim/2) * position_id,
            1, gptoss_data.head_dim/2, 1,
              gptoss_data.head_dim/2, 1
        );


    }*/

    // 128 for sliding window
    for(int i = 0; i < 24; i++){

        std::cout << "layer idx : "<< i <<std::endl;
        process_layer(gptoss_data, cos_sine_rope, hidden_state, input_token, i, 128);

    }
    
}



void process_layer(GPTOSSTensorData & gptoss_data, std::vector<std::bfloat16_t>cos_sine_rope, std::vector<std::bfloat16_t> &hidden_state, int token_id, int layer_idx, int max_seq_len  ){

    // first test, verify the correctness of rms_norm, residual unit
    std::bfloat16_t* ref_hidden_state_before_input_norm_ptr;
    std::bfloat16_t* ref_hidden_state_after_input_norm_ptr;
    std::bfloat16_t* ref_hidden_state_after_res1_ptr;
    std::bfloat16_t* ref_hidden_state_after_attention_ptr;
    std::bfloat16_t* ref_hidden_state_after_post_norm_ptr;
    std::bfloat16_t* ref_hidden_state_after_mlp_ptr;
    std::bfloat16_t* ref_hidden_state_after_res2_ptr;
    
    std::bfloat16_t* ref_k_weight;

    std::bfloat16_t* ref_q_proj_no_bias_ptr;
    std::bfloat16_t* ref_k_proj_no_bias_ptr;
    std::bfloat16_t* ref_v_proj_no_bias_ptr;
    std::bfloat16_t* ref_o_proj_no_bias_ptr;
    std::bfloat16_t* ref_q_proj_ptr;
    std::bfloat16_t* ref_k_proj_ptr;
    std::bfloat16_t* ref_v_proj_ptr;
    std::bfloat16_t* ref_o_proj_ptr;

    std::bfloat16_t* ref_q_rope_ptr;
    std::bfloat16_t* ref_k_rope_ptr;
    std::bfloat16_t* ref_layer_cos_ptr;
    std::bfloat16_t* ref_layer_sin_ptr;
    std::bfloat16_t* ref_top_k_value_after_softmax_ptr;
    int64_t* ref_top_k_value_indices_ptr;
    std::bfloat16_t* ref_layer_gate_ptr;
    std::bfloat16_t* ref_layer_up_ptr;
    std::bfloat16_t* ref_before_down_ptr;
    std::bfloat16_t* ref_after_down_ptr;
    std::bfloat16_t* ref_atten_hidden_out_ptr;
    std::bfloat16_t* ref_after_mlp_ptr;
    {
        safetensors::tensor_t ref_before_input_norm_t;
        safetensors::tensor_t ref_after_input_norm_t;
        safetensors::tensor_t ref_hidden_state_after_res1_t;
        safetensors::tensor_t ref_hidden_state_after_attention_t;
        safetensors::tensor_t ref_hidden_state_after_post_norm_t;
        safetensors::tensor_t ref_hidden_state_after_mlp_t;
        safetensors::tensor_t ref_hidden_state_after_res2_t;

        safetensors::tensor_t ref_k_weight_t;

        safetensors::tensor_t ref_q_proj_no_bias_t;
        safetensors::tensor_t ref_k_proj_no_bias_t;
        safetensors::tensor_t ref_v_proj_no_bias_t;
        safetensors::tensor_t ref_o_proj_no_bias_t;
        safetensors::tensor_t ref_q_proj_t;
        safetensors::tensor_t ref_k_proj_t;
        safetensors::tensor_t ref_v_proj_t;
        safetensors::tensor_t ref_o_proj_t;
        safetensors::tensor_t ref_q_rope_t;
        safetensors::tensor_t ref_k_rope_t;
        safetensors::tensor_t ref_layer_cos_t;
        safetensors::tensor_t ref_layer_sin_t;
        
        safetensors::tensor_t ref_atten_hidden_out_t;
        safetensors::tensor_t ref_top_k_value_after_softmax_t;
        safetensors::tensor_t ref_top_k_value_indices_t;
        safetensors::tensor_t ref_layer_gate_t;
        safetensors::tensor_t ref_layer_up_t;
        safetensors::tensor_t ref_before_down_t;
        safetensors::tensor_t ref_after_down_t;
        safetensors::tensor_t ref_after_mlp_t;
        retrieveDataPtr<std::bfloat16_t>(
            "layer_"+ std::to_string(layer_idx) + "_before_input_layernorm", 
            gptoss_data.prefill_data_st, gptoss_data.prefill_data_ptr,
            gptoss_data.prefill_data_to_tensor_idx,
            ref_before_input_norm_t, &ref_hidden_state_before_input_norm_ptr
        );
        
        retrieveDataPtr<std::bfloat16_t>(
            "layer_"+std::to_string(layer_idx)+ "_after_input_layernorm",
            gptoss_data.prefill_data_st, gptoss_data.prefill_data_ptr,
            gptoss_data.prefill_data_to_tensor_idx, 
            ref_after_input_norm_t, &ref_hidden_state_after_input_norm_ptr       
        );
        retrieveDataPtr<std::bfloat16_t>(
            "layer_" +std::to_string(layer_idx) + "_after_attention",
            gptoss_data.prefill_data_st, gptoss_data.prefill_data_ptr,
            gptoss_data.prefill_data_to_tensor_idx,
            ref_hidden_state_after_res1_t, &ref_hidden_state_after_attention_ptr
        );
        retrieveDataPtr<std::bfloat16_t>(
            "layer_"+std::to_string(layer_idx) + "_after_residual_1",
            gptoss_data.prefill_data_st, gptoss_data.prefill_data_ptr,
            gptoss_data.prefill_data_to_tensor_idx,
            ref_hidden_state_after_attention_t, &ref_hidden_state_after_res1_ptr
        );
        retrieveDataPtr<std::bfloat16_t>(
            "layer_" +std::to_string(layer_idx) + "_after_post_layernorm",
            gptoss_data.prefill_data_st, gptoss_data.prefill_data_ptr,
            gptoss_data.prefill_data_to_tensor_idx, 
            ref_hidden_state_after_post_norm_t, &ref_hidden_state_after_post_norm_ptr
        );
        retrieveDataPtr<std::bfloat16_t>(
            "layer_" +std::to_string(layer_idx) + "_after_mlp",
            gptoss_data.prefill_data_st, gptoss_data.prefill_data_ptr,
            gptoss_data.prefill_data_to_tensor_idx,
            ref_hidden_state_after_mlp_t, &ref_hidden_state_after_mlp_ptr
        );
        retrieveDataPtr<std::bfloat16_t>(
            "layer_" +std::to_string(layer_idx) + "_after_residual_2",
            gptoss_data.prefill_data_st, gptoss_data.prefill_data_ptr,
            gptoss_data.prefill_data_to_tensor_idx,
            ref_hidden_state_after_res2_t, &ref_hidden_state_after_res2_ptr
        );

        retrieveDataPtr<std::bfloat16_t>(
            "layer_" + std::to_string(layer_idx) +  "_k_weight",
            gptoss_data.prefill_data_st, gptoss_data.prefill_data_ptr,
            gptoss_data.prefill_data_to_tensor_idx,
            ref_k_weight_t, &ref_k_weight
        );

        retrieveDataPtr<std::bfloat16_t>(
            "layer_" + std::to_string(layer_idx)+ "_q_proj_no_bias",
            gptoss_data.prefill_data_st, gptoss_data.prefill_data_ptr,
            gptoss_data.prefill_data_to_tensor_idx,
            ref_q_proj_no_bias_t, &ref_q_proj_no_bias_ptr
        );
        retrieveDataPtr<std::bfloat16_t>(
            "layer_" +std::to_string(layer_idx) + "_k_proj_no_bias",
            gptoss_data.prefill_data_st, gptoss_data.prefill_data_ptr,
            gptoss_data.prefill_data_to_tensor_idx,
            ref_k_proj_no_bias_t, &ref_k_proj_no_bias_ptr
        );
        retrieveDataPtr<std::bfloat16_t>(
            "layer_" + std::to_string(layer_idx) + "_v_proj_no_bias",
            gptoss_data.prefill_data_st, gptoss_data.prefill_data_ptr,
            gptoss_data.prefill_data_to_tensor_idx,
            ref_v_proj_no_bias_t, &ref_v_proj_no_bias_ptr
        );
        retrieveDataPtr<std::bfloat16_t>(
            "layer_" + std::to_string(layer_idx) + "_attn_out_no_bias",
            gptoss_data.prefill_data_st, gptoss_data.prefill_data_ptr,
            gptoss_data.prefill_data_to_tensor_idx,
            ref_o_proj_no_bias_t, &ref_o_proj_no_bias_ptr
        );

        retrieveDataPtr<std::bfloat16_t>(
            "layer_" +std::to_string(layer_idx) + "_q_proj",
            gptoss_data.prefill_data_st, gptoss_data.prefill_data_ptr,
            gptoss_data.prefill_data_to_tensor_idx,
            ref_q_proj_t, &ref_q_proj_ptr
        );
        retrieveDataPtr<std::bfloat16_t>(
            "layer_"+ std::to_string(layer_idx) +"_k_proj",
            gptoss_data.prefill_data_st, gptoss_data.prefill_data_ptr,
            gptoss_data.prefill_data_to_tensor_idx,
            ref_k_proj_t, &ref_k_proj_ptr
        );
        retrieveDataPtr<std::bfloat16_t>(
            "layer_"  +std::to_string(layer_idx) +"_v_proj",
            gptoss_data.prefill_data_st, gptoss_data.prefill_data_ptr,
            gptoss_data.prefill_data_to_tensor_idx,
            ref_v_proj_t, &ref_v_proj_ptr
        );
        retrieveDataPtr<std::bfloat16_t>(
            "layer_" +std::to_string(layer_idx) + "_attn_out",
            gptoss_data.prefill_data_st, gptoss_data.prefill_data_ptr,
            gptoss_data.prefill_data_to_tensor_idx,
            ref_o_proj_t, &ref_o_proj_ptr
        );

        retrieveDataPtr<std::bfloat16_t>(
            "layer_" +std::to_string(layer_idx) + "_q_rope",
            gptoss_data.prefill_data_st, gptoss_data.prefill_data_ptr,
            gptoss_data.prefill_data_to_tensor_idx,
            ref_q_rope_t, &ref_q_rope_ptr
        );
        retrieveDataPtr<std::bfloat16_t>(
            "layer_" +std::to_string(layer_idx) + "_k_rope",
            gptoss_data.prefill_data_st, gptoss_data.prefill_data_ptr,
            gptoss_data.prefill_data_to_tensor_idx,    
            ref_k_rope_t, &ref_k_rope_ptr        
        );
        retrieveDataPtr<std::bfloat16_t>(
            "layer_"+std::to_string(layer_idx)+"_cos",
            gptoss_data.prefill_data_st, gptoss_data.prefill_data_ptr,
            gptoss_data.prefill_data_to_tensor_idx,   
            ref_layer_cos_t, &ref_layer_cos_ptr
        );
        retrieveDataPtr<std::bfloat16_t>(
            "layer_" +std::to_string(layer_idx)+ "_sin",
            gptoss_data.prefill_data_st, gptoss_data.prefill_data_ptr,
            gptoss_data.prefill_data_to_tensor_idx,
            ref_layer_sin_t, &ref_layer_sin_ptr
        );
        retrieveDataPtr<std::bfloat16_t>(
            "layer_" +std::to_string(layer_idx) + "_att_hidden_out",
            gptoss_data.prefill_data_st, gptoss_data.prefill_data_ptr,
            gptoss_data.prefill_data_to_tensor_idx,
            ref_atten_hidden_out_t, &ref_atten_hidden_out_ptr
        );
        retrieveDataPtr<std::bfloat16_t>(
            "layer_" +std::to_string(layer_idx) +"_top_k_value_after_softmax",
            gptoss_data.prefill_data_st, gptoss_data.prefill_data_ptr,
            gptoss_data.prefill_data_to_tensor_idx,
            ref_top_k_value_after_softmax_t, &ref_top_k_value_after_softmax_ptr
        );
        retrieveDataPtr<int64_t>(
            "layer_" +std::to_string(layer_idx) +"_top_k_value_indices",
            gptoss_data.prefill_data_st, gptoss_data.prefill_data_ptr,
            gptoss_data.prefill_data_to_tensor_idx,
            ref_top_k_value_indices_t, &ref_top_k_value_indices_ptr
        );

        retrieveDataPtr<std::bfloat16_t>(
            "layer_" +std::to_string(layer_idx) +"_gate",
            gptoss_data.prefill_data_st, gptoss_data.prefill_data_ptr,
            gptoss_data.prefill_data_to_tensor_idx,
            ref_layer_gate_t, &ref_layer_gate_ptr
        );
        retrieveDataPtr<std::bfloat16_t>(
            "layer_" +std::to_string(layer_idx) +"_up",
            gptoss_data.prefill_data_st, gptoss_data.prefill_data_ptr,
            gptoss_data.prefill_data_to_tensor_idx,
            ref_layer_up_t, &ref_layer_up_ptr
        );

        retrieveDataPtr<std::bfloat16_t>(
            "layer_" +std::to_string(layer_idx) +"_before_down",
            gptoss_data.prefill_data_st, gptoss_data.prefill_data_ptr,
            gptoss_data.prefill_data_to_tensor_idx,
            ref_before_down_t, &ref_before_down_ptr
        );

        retrieveDataPtr<std::bfloat16_t>(
            "layer_"+ std::to_string(layer_idx)+"_down",
            gptoss_data.prefill_data_st, gptoss_data.prefill_data_ptr,
            gptoss_data.prefill_data_to_tensor_idx,
            ref_after_down_t, &ref_after_down_ptr
        );
        retrieveDataPtr<std::bfloat16_t>(
            "layer_"+std::to_string(layer_idx)+"_after_mlp",
            gptoss_data.prefill_data_st, gptoss_data.prefill_data_ptr,
            gptoss_data.prefill_data_to_tensor_idx,
            ref_after_mlp_t, &ref_after_mlp_ptr
        );
    }
    
    // {
    //     // sanity check
    //     std::cout << "Error of input hidden_state with ref"<<std::endl;
    //     print_error_metrics<std::bfloat16_t, std::bfloat16_t>(
    //         hidden_state.data(), ref_hidden_state_before_input_norm_ptr,
    //         1, GPTOSS_HIDDEN_SIZE, 1, GPTOSS_HIDDEN_SIZE, 1
    //     );
    // }
    

    // weights for this layer 

 
    std::bfloat16_t* layer_input_weight_ptr;
    std::bfloat16_t* layer_output_weight_ptr;

  
    std::bfloat16_t* layer_q_proj_weight_ptr;
    std::bfloat16_t* layer_k_proj_weight_ptr;
    std::bfloat16_t* layer_v_proj_weight_ptr;
    std::bfloat16_t* layer_o_proj_weight_ptr;
    std::bfloat16_t* layer_q_bias_ptr;
    std::bfloat16_t* layer_k_bias_ptr;
    std::bfloat16_t* layer_v_bias_ptr;
    std::bfloat16_t* layer_o_bias_ptr;
    std::bfloat16_t* pos_emb_cos_ptr;
    std::bfloat16_t* pos_emb_sin_ptr;
    std::bfloat16_t* router_weight_ptr;
    std::bfloat16_t* router_bias_ptr;
    uint8_t* gate_up_down_weight_ptr;

    {
        safetensors::tensor_t layer_input_weight_t;
        safetensors::tensor_t layer_output_weight_t;


        retrieveDataPtr<std::bfloat16_t>(
            "model.layers." +std::to_string(layer_idx) + ".input_layernorm.weight",
            gptoss_data.gpt_oss_st, gptoss_data.gpt_oss_weight_ptr,
            gptoss_data.gpt_oss_weight_name_to_tensor_idx,
            layer_input_weight_t, &layer_input_weight_ptr
        );
        retrieveDataPtr<std::bfloat16_t>(
            "model.layers." +std::to_string(layer_idx)+ ".post_attention_layernorm.weight",
            gptoss_data.gpt_oss_st, gptoss_data.gpt_oss_weight_ptr,
            gptoss_data.gpt_oss_weight_name_to_tensor_idx,
            layer_output_weight_t, &layer_output_weight_ptr
        );

        safetensors::tensor_t q_proj_weight_t;
        safetensors::tensor_t k_proj_weight_t;
        safetensors::tensor_t v_proj_weight_t;
        safetensors::tensor_t o_proj_weight_t;
        safetensors::tensor_t q_bias_ptr_t;
        safetensors::tensor_t k_bias_ptr_t;
        safetensors::tensor_t v_bias_ptr_t;
        safetensors::tensor_t o_bias_ptr_t;
        safetensors::tensor_t pos_emb_cos_t;
        safetensors::tensor_t pos_emb_sin_t;
        safetensors::tensor_t router_bias_t;
        safetensors::tensor_t router_weight_t;


        safetensors::tensor_t gate_up_down_weight_t;

        retrieveDataPtr<std::bfloat16_t>(
            "model.layers." +std::to_string(layer_idx) +".self_attn.q_proj.weight",
            gptoss_data.gpt_oss_st, gptoss_data.gpt_oss_weight_ptr,
            gptoss_data.gpt_oss_weight_name_to_tensor_idx,
            q_proj_weight_t,  &layer_q_proj_weight_ptr
        );
        retrieveDataPtr<std::bfloat16_t>(
            "model.layers." + std::to_string(layer_idx)+ ".self_attn.k_proj.weight",
            gptoss_data.gpt_oss_st, gptoss_data.gpt_oss_weight_ptr,
            gptoss_data.gpt_oss_weight_name_to_tensor_idx,
            k_proj_weight_t, &layer_k_proj_weight_ptr
        );
        retrieveDataPtr<std::bfloat16_t>(
            "model.layers." + std::to_string(layer_idx)+ ".self_attn.v_proj.weight",
            gptoss_data.gpt_oss_st, gptoss_data.gpt_oss_weight_ptr,
            gptoss_data.gpt_oss_weight_name_to_tensor_idx,
            v_proj_weight_t, &layer_v_proj_weight_ptr
        );
        retrieveDataPtr<std::bfloat16_t>(
            "model.layers." +std::to_string(layer_idx) +".self_attn.o_proj.weight",
            gptoss_data.gpt_oss_st, gptoss_data.gpt_oss_weight_ptr,
            gptoss_data.gpt_oss_weight_name_to_tensor_idx,            
            o_proj_weight_t, &layer_o_proj_weight_ptr
        );

        retrieveDataPtr<std::bfloat16_t>(
            "model.layers." + std::to_string(layer_idx)+ ".self_attn.q_proj.bias",
            gptoss_data.gpt_oss_st, gptoss_data.gpt_oss_weight_ptr,
            gptoss_data.gpt_oss_weight_name_to_tensor_idx,
            q_bias_ptr_t, &layer_q_bias_ptr
        );
        retrieveDataPtr<std::bfloat16_t>(
            "model.layers." + std::to_string(layer_idx)+ ".self_attn.k_proj.bias",
            gptoss_data.gpt_oss_st, gptoss_data.gpt_oss_weight_ptr,
            gptoss_data.gpt_oss_weight_name_to_tensor_idx,
            k_bias_ptr_t,  &layer_k_bias_ptr
        );
        retrieveDataPtr<std::bfloat16_t>(
            "model.layers." + std::to_string(layer_idx)+".self_attn.v_proj.bias",
            gptoss_data.gpt_oss_st, gptoss_data.gpt_oss_weight_ptr,
            gptoss_data.gpt_oss_weight_name_to_tensor_idx,
            v_bias_ptr_t, &layer_v_bias_ptr
        );
        retrieveDataPtr<std::bfloat16_t>(
            "model.layers." + std::to_string(layer_idx)+".self_attn.o_proj.bias",
            gptoss_data.gpt_oss_st, gptoss_data.gpt_oss_weight_ptr,
            gptoss_data.gpt_oss_weight_name_to_tensor_idx, 
            o_bias_ptr_t, &layer_o_bias_ptr
        );
        int q_weight_w = 1;
        for(auto v : q_proj_weight_t.shape){
            q_weight_w *= v;
        }

        if(q_weight_w != (Q_WEIGHT_BYTE)){
            std::cout << "q_size is different" << std::endl;
        }

        int k_weight_w = 1;
        for(auto v: k_proj_weight_t.shape){
            k_weight_w*= v;
        }
        assert(k_weight_w == K_WEIGHT_BYTE/sizeof(std::bfloat16_t));
        assert(K_WEIGHT_BYTE == V_WEIGHT_BYTE);

        retrieveDataPtr<std::bfloat16_t>(
            "position_embeddings_cos",
            gptoss_data.gpt_oss_st, gptoss_data.gpt_oss_weight_ptr,
            gptoss_data.gpt_oss_weight_name_to_tensor_idx,
            pos_emb_cos_t, &pos_emb_cos_ptr
        );
        retrieveDataPtr<std::bfloat16_t>(
            "position_embeddings_sin",
            gptoss_data.gpt_oss_st, gptoss_data.gpt_oss_weight_ptr,
            gptoss_data.gpt_oss_weight_name_to_tensor_idx,
            pos_emb_sin_t, &pos_emb_sin_ptr
        );
        retrieveDataPtr<std::bfloat16_t>(
            "model.layers." +std::to_string(layer_idx) +".mlp.router.weight",
            gptoss_data.gpt_oss_st, gptoss_data.gpt_oss_weight_ptr,
            gptoss_data.gpt_oss_weight_name_to_tensor_idx,
            router_weight_t, &router_weight_ptr
        );
        retrieveDataPtr<std::bfloat16_t>(
            "model.layers." +std::to_string(layer_idx) +".mlp.router.bias",
            gptoss_data.gpt_oss_st, gptoss_data.gpt_oss_weight_ptr,
            gptoss_data.gpt_oss_weight_name_to_tensor_idx,
            router_bias_t, &router_bias_ptr
        );
 

        retrieveDataPtr<uint8_t>(
            "model.layers."+std::to_string(layer_idx)+".ffn_gate_up_down_exps.weight",
            gptoss_data.gpt_oss_st, gptoss_data.gpt_oss_weight_ptr,
            gptoss_data.gpt_oss_weight_name_to_tensor_idx,
            gate_up_down_weight_t,&gate_up_down_weight_ptr
        );
    }
    // prepare the buffer for testing
    buffer<std::bfloat16_t> x = gptoss_data.app0.create_bo_buffer<std::bfloat16_t>(GPTOSS_HIDDEN_SIZE + X_UP_GATE_REPEAT *INTERMEDIATE_PADDED_FOUR_Q4NX_ROW, 3);
    // only q, k, v weight for now, not even the bias yet
    buffer<std::bfloat16_t> proj_weight= gptoss_data.app0.create_bo_buffer<std::bfloat16_t>(
        (Q_WEIGHT_BYTE+K_WEIGHT_BYTE + V_WEIGHT_BYTE + O_WEIGHT_BYTE + GATE_UP_DOWN_WEIGHT_BYTE)/2, 
        4);

    buffer<std::bfloat16_t> rms_o_bias_weight = gptoss_data.app0.create_bo_buffer<std::bfloat16_t>(3*GPTOSS_HIDDEN_SIZE, 5);
    buffer<std::bfloat16_t> rope_expert_weight = gptoss_data.app0.create_bo_buffer<std::bfloat16_t>( 
        GPTOSS_HEAD_DIM + GPTOSS_DQ + GPTOSS_DK + GPTOSS_DV+
        (NUM_OF_EXPERT*GPTOSS_HIDDEN_SIZE) + (EXPERT_BIAS_BLOCK*EXPERT_BLOCK_SIZE), // NOTE did not use padded_HIDDEN_SIZE
        6);
    buffer<std::bfloat16_t> k_v_cache = gptoss_data.app0.create_bo_buffer<std::bfloat16_t>(  max_seq_len*GPTOSS_DV * 2, 7); // for now


    memcpy(x.data(), hidden_state.data(), sizeof(std::bfloat16_t) * GPTOSS_HIDDEN_SIZE);
    memcpy(rms_o_bias_weight.data(), layer_input_weight_ptr, sizeof(std::bfloat16_t)*GPTOSS_HIDDEN_SIZE ); // input norm
    memcpy(rms_o_bias_weight.data() + GPTOSS_HIDDEN_SIZE,layer_o_bias_ptr, sizeof(std::bfloat16_t)*GPTOSS_HIDDEN_SIZE );// o bias
    memcpy(rms_o_bias_weight.data() + 2*GPTOSS_HIDDEN_SIZE, layer_output_weight_ptr, sizeof(std::bfloat16_t)*GPTOSS_HIDDEN_SIZE ); //output norm


    memcpy(rope_expert_weight.data(), layer_q_bias_ptr, sizeof(std::bfloat16_t)*GPTOSS_DQ );
    memcpy(rope_expert_weight.data() + GPTOSS_DQ, layer_k_bias_ptr, sizeof(std::bfloat16_t)*GPTOSS_DK);
    memcpy(rope_expert_weight.data() + GPTOSS_DQ + GPTOSS_DK, layer_v_bias_ptr, sizeof(std::bfloat16_t)*GPTOSS_DV);
    memcpy( rope_expert_weight.data() +GPTOSS_DQ + GPTOSS_DK+GPTOSS_DV, cos_sine_rope.data(),  (GPTOSS_HEAD_DIM) * sizeof(std::bfloat16_t));
    memcpy(rope_expert_weight.data()+GPTOSS_HEAD_DIM + GPTOSS_DQ + GPTOSS_DK + GPTOSS_DV,
        router_bias_ptr, sizeof(std::bfloat16_t) * NUM_OF_EXPERT
    );
    memcpy(
        rope_expert_weight.data() + GPTOSS_HEAD_DIM + GPTOSS_DQ + GPTOSS_DK + GPTOSS_DV + EXPERT_BIAS_BLOCK*EXPERT_BLOCK_SIZE,
        router_weight_ptr, sizeof(std::bfloat16_t)* (NUM_OF_EXPERT*GPTOSS_HIDDEN_SIZE) 
    );

    memcpy(proj_weight.data(), layer_q_proj_weight_ptr,   Q_WEIGHT_BYTE);
    memcpy(proj_weight.data() + (Q_WEIGHT_BYTE/2),  layer_k_proj_weight_ptr,  K_WEIGHT_BYTE);
    memcpy(proj_weight.data() + (Q_WEIGHT_BYTE+K_WEIGHT_BYTE)/2,  layer_v_proj_weight_ptr,  V_WEIGHT_BYTE);
    memcpy(proj_weight.data() +  (Q_WEIGHT_BYTE+K_WEIGHT_BYTE + V_WEIGHT_BYTE)/2, layer_o_proj_weight_ptr, O_WEIGHT_BYTE);
    memcpy(proj_weight.data() + (Q_WEIGHT_BYTE+K_WEIGHT_BYTE + V_WEIGHT_BYTE + O_WEIGHT_BYTE )/2,
        gate_up_down_weight_ptr, GATE_UP_DOWN_WEIGHT_BYTE
    );




    std::bfloat16_t* w_ptr = proj_weight.data();
    uint64_t ptr_address = reinterpret_cast<uintptr_t>(w_ptr);
    std::cout << "Address before "<< std::hex << std::showbase <<  ptr_address << std::endl;
    ptr_address = (ptr_address>>2) & (0xFFFFFFFF);
    uint32_t proj_weight_lower32_bit= ptr_address;
    std::cout << "lower 32 bits of proj_weight address: "
              << std::hex << std::showbase << proj_weight_lower32_bit
              << std::dec << std::endl;    
    //FOR DEBUG:
    //THIS is PURE simulation of attention result
    memcpy(x.data() + GPTOSS_HIDDEN_SIZE, ref_atten_hidden_out_ptr,  sizeof(std::bfloat16_t) * GPTOSS_DQ ); 

    generate_decode_sequence(*gptoss_data.app0.instr_seq, max_seq_len, token_id, proj_weight_lower32_bit);

    x.sync_to_device();
    proj_weight.sync_to_device();
    rms_o_bias_weight.sync_to_device();
    rope_expert_weight.sync_to_device();
    k_v_cache.sync_to_device();
    auto start = std::chrono::high_resolution_clock::now();
    gptoss_data.app0( x, proj_weight, rms_o_bias_weight, rope_expert_weight, k_v_cache );
    auto end = std::chrono::high_resolution_clock::now();    
    x.sync_from_device();
    k_v_cache.sync_from_device();
    auto time = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count();
     
    MSG_BOX_LINE(60, "NPU time with runlist: "
                        << std::scientific << std::setprecision(6)
                        << static_cast<double>(time) << " us");
               
    
    bool contain_nan = false;
    for(int i = 0; i < D; i++){
        if( std::isnan(x[i])){
            contain_nan = true;
            break;
        }
    }
    std::cout << "X contain nan: " << contain_nan << std::endl;
    // if is nan, write to the ptr_address to a new line in nan_address.txt, else write to normal_address.txt
    std::ofstream address_file;
    if(contain_nan){

        address_file.open("nan_address.txt", std::ios_base::app);
       

    }else{
        address_file.open("normal_address.txt", std::ios_base::app);
    }
    // write the whole 64 bit address
    address_file << std::hex << std::showbase << reinterpret_cast<uintptr_t>(w_ptr) << std::dec << std::endl;
    address_file.close();
    // std::cout << "After first run, compare with ref"<<std::endl;
    


    // now, reallocate project_weight buffer to see if it will fail or not

    // if proj_weight.data() ptr contains 0x60000000 or 0x70000000
    // 1. write this address to file /tmp/gptoss_debug_addr.txt
    // 2. reallocate x with new buffer
    bool reallocated = false;

    // check proj_weight, not x
    uint64_t proj_w_ptr_address = reinterpret_cast<uintptr_t>(proj_weight.data());
    if ( ((proj_w_ptr_address & 0xF0000000) == 0x60000000) ||
        ((proj_w_ptr_address & 0xF0000000) == 0x70000000) ) {
        std::cout <<"*****************************"<<std::endl;
        std::cout << "proj_weight buffer address: " 
                << std::hex << std::showbase << proj_w_ptr_address << std::dec << std::endl;
        std::cout << "proj_weight buffer contains 0x60000000 or 0x70000000, reallocate x buffer" 
                << std::endl;

        std::ofstream addr_file("/tmp/gptoss_debug_addr.txt");
        addr_file << std::hex << std::showbase << proj_w_ptr_address << std::dec << std::endl;

        // reallocate x
        proj_weight = gptoss_data.app0.create_bo_buffer<std::bfloat16_t>(
            (Q_WEIGHT_BYTE+K_WEIGHT_BYTE + V_WEIGHT_BYTE + O_WEIGHT_BYTE + GATE_UP_DOWN_WEIGHT_BYTE)/2, 
            4
        );
        uint64_t proj_w_ptr_address_new = reinterpret_cast<uintptr_t>(proj_weight.data());
        std::cout << "New proj_weight buffer address: " 
                << std::hex << std::showbase << proj_w_ptr_address_new << std::dec << std::endl;
        if ( ((proj_w_ptr_address_new & 0xF0000000) == 0x60000000) ||
            ((proj_w_ptr_address_new & 0xF0000000) == 0x70000000) ) {
            std::cerr << "Reallocation failed, still contains 0x60000000 or 0x70000000" << std::endl;
            exit(1);
        }
        reallocated = true;

        // run the app0 again
            memcpy(x.data(), hidden_state.data(), sizeof(std::bfloat16_t) * GPTOSS_HIDDEN_SIZE);
            memcpy(proj_weight.data(), layer_q_proj_weight_ptr,   Q_WEIGHT_BYTE);
            memcpy(proj_weight.data() + (Q_WEIGHT_BYTE/2),  layer_k_proj_weight_ptr,  K_WEIGHT_BYTE);
            memcpy(proj_weight.data() + (Q_WEIGHT_BYTE+K_WEIGHT_BYTE)/2,  layer_v_proj_weight_ptr,  V_WEIGHT_BYTE);
            memcpy(proj_weight.data() +  (Q_WEIGHT_BYTE+K_WEIGHT_BYTE + V_WEIGHT_BYTE)/2, layer_o_proj_weight_ptr, O_WEIGHT_BYTE);
            memcpy(proj_weight.data() + (Q_WEIGHT_BYTE+K_WEIGHT_BYTE + V_WEIGHT_BYTE + O_WEIGHT_BYTE )/2,
                gate_up_down_weight_ptr, GATE_UP_DOWN_WEIGHT_BYTE
            );
        x.sync_to_device();
        proj_weight.sync_to_device();
        rms_o_bias_weight.sync_to_device();
        rope_expert_weight.sync_to_device();
        k_v_cache.sync_to_device();
        start = std::chrono::high_resolution_clock::now();    
        gptoss_data.app0( x, proj_weight, rms_o_bias_weight, rope_expert_weight, k_v_cache );
        end = std::chrono::high_resolution_clock::now();    
        x.sync_from_device();
        k_v_cache.sync_from_device();
        time = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count();        
    }

    // // print first 1o value of k_Cache
    // for(int i = 0; i < 10; i++){
    //     std::cout << static_cast<float>(k_v_cache[i]) << " ";
    // }
    // // print last 10 value of k_Cache
    // for(int i = GPTOSS_DK - 10; i < GPTOSS_DK; i++){
    //     std::cout << static_cast<float>(k_v_cache[i]) << " ";
    // }
    // std::cout << std::endl;
    // std::cout << "k cache with ref" << std::endl;
    // print_error_metrics<std::bfloat16_t, std::bfloat16_t>(
    //     k_v_cache.data(), ref_k_rope_ptr,
    //     1, GPTOSS_DK, 1, GPTOSS_DK, 1
    // );
    // std::cout << "v cache with ref" << std::endl;
    // print_error_metrics<std::bfloat16_t, std::bfloat16_t>(
    //     k_v_cache.data()  + GPTOSS_DK, ref_v_proj_ptr,
    //     1, GPTOSS_DV, 1, GPTOSS_DV, 1
    // );
    // // print first 10 value of x
    // std::cout << "X first 10 values: "; 
    // for(int i = 0; i < 10; i++){
    //     std::cout << static_cast<float>(x[i]) << " ";
    // }
    // std::cout << std::endl;
    // std::cout << "X with ref" << std::endl;
    print_error_metrics<std::bfloat16_t, std::bfloat16_t>(
        x.data(), ref_hidden_state_after_res2_ptr,
        1, D, 1, D, 1
    );      
    

    memcpy(hidden_state.data(), x.data(), sizeof(std::bfloat16_t)*GPTOSS_HIDDEN_SIZE);
    std::cout << "ALL done" << std::endl;

}