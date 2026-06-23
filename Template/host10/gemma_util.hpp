#ifndef __gemma_util__
#define __gemma_util__
#include "safe_tensors_util.hpp"
#include "conv2d_cpu.hpp"
#include "embedding_cpu.hpp"
#include "norm_cpu.hpp"
#include "attention_cpu.hpp"
#include "error_measure.hpp"
#include "mlp_cpu.hpp"
#include "average_pooling.hpp"
#include "mm_input_project.hpp"
#include "npu_utils.hpp"
#include "utils.hpp"





struct GemmaTensorData{
    // prefill data from python
    const uint8_t *prefill_databuffer_ptr;
    safetensors::safetensors_t  prefill_data_st;
    std::map<std::string, int> prefill_name_to_tensor_idx;

    // model weight
    const uint8_t *weight_databuffer_ptr; 
    safetensors::safetensors_t model_weight_st;
    std::map<std::string, int> weight_name_to_tensor_idx ;



    // The bistreams for it
    npu_app fc1_mm;
    npu_app fc2_mm;    

    npu_app fc1_mm_no_emulation;
    npu_app fc2_mm_no_emulation;

    npu_app q_project_mm;
    npu_app k_project_mm;
    npu_app v_project_mm;
    npu_app output_project_mm;

    npu_app q_project_mm_no_emulation;
    npu_app k_project_mm_no_emulation;
    npu_app v_project_mm_no_emulation;
    npu_app output_project_mm_no_emulation;

    npu_app flash_attention;
    npu_app flash_attention_no_emulation;

    // conv@D data
    safetensors::tensor_t conv2d_kernels_tensor;
    safetensors::tensor_t conv2d_bias_tensor;
    float* conv2d_kernel_ptr;
    float *conv2d_bias_ptr;

    //embedding
    safetensors::tensor_t embedding_weight_tensor;
    float *embedding_weight_ptr;

    //encoder layer
    
    // layer norm 1 and 2
    safetensors::tensor_t encoder_layer_norm_1_weight_tensors[27];
    safetensors::tensor_t encoder_layer_norm_1_bias_tensors[27];
    const float *encoder_layer_norm_1_weight_ptr[27];
    const float *encoder_layer_norm_1_bias_ptr[27];
    safetensors::tensor_t encoder_layer_norm_2_weight_tensors[27];
    safetensors::tensor_t encoder_layer_norm_2_bias_tensors[27];
    const float *encoder_layer_norm_2_weight_ptr[27];
    const float *encoder_layer_norm_2_bias_ptr[27];
    // now do the attention part
    safetensors::tensor_t attn_q_weight_tensors[27]; 
    safetensors::tensor_t attn_k_weight_tensors[27];
    safetensors::tensor_t attn_v_weight_tensors[27];
    safetensors::tensor_t output_weight_tensors[27];

    safetensors::tensor_t attn_q_bias_tensors[27];
    safetensors::tensor_t attn_k_bias_tensors[27];
    safetensors::tensor_t attn_v_bias_tensors[27];
    safetensors::tensor_t output_bias_tensors[27];

    const std::bfloat16_t *attn_q_weight_ptr[27];
    const std::bfloat16_t *attn_k_weight_ptr[27];
    const std::bfloat16_t *attn_v_weight_ptr[27];
    const std::bfloat16_t *output_weight_ptr[27]; 

    const float* attn_q_bias_ptr[27];
    const float* attn_k_bias_ptr[27];
    const float* attn_v_bias_ptr[27];
    const float* output_bias_ptr[27];


    // MLP part of the code
    safetensors::tensor_t mlp_fc1_weight_tensors[27];
    safetensors::tensor_t mlp_fc1_bias_tensors[27];
    safetensors::tensor_t mlp_fc2_weight_tensors[27];
    safetensors::tensor_t mlp_fc2_bias_tensors[27];

    const std::bfloat16_t*mlp_fc1_weight_ptr[27];
    const std::bfloat16_t*mlp_fc2_weight_ptr[27];
    const float*mlp_fc1_bias_ptr[27];
    const float*mlp_fc2_bias_ptr[27];



    // post layer norm
    safetensors::tensor_t post_layer_norm_weight_tensor;
    safetensors::tensor_t post_layer_norm_bias_tensor;
    const float *post_layer_norm_weight_ptr;
    const float *post_layer_norm_bias_ptr;


    // gemma rms norm
    safetensors::tensor_t gemma_rms_norm_weight_tensor;
    float *gemma_rms_norm_weight_ptr;

    // MM projection
    safetensors::tensor_t mm_input_projection_weight_tensor;
    float *mm_input_projection_weight_ptr;

};


void processMMDownProjection(
    std::bfloat16_t * __restrict data, //[batch_size, seq_len,hidden_size]
    std::bfloat16_t *output, 

    const int batch_size,
    const int sequence_length,
    const int hidden_size,
    const int sequence_length_padded, // this is the padded sequence length
    const int hidden_size_padded, // this is the padded hidden size

    const int down_projection_size, // this is the down projection size
    std::vector<float> &l1_error,
    std::vector<float> &l2_error,
    std::vector<float> &rms_error,
    std::vector<float> & cosine_simiarity,
    std::vector<float> &rms_value,

    GemmaTensorData& gemm_data,
    bool verify_value,
    bool print_time_details
    
){

 
    auto start_matmul = std::chrono::high_resolution_clock::now();
    matmul_bfloat16_avx512(data, gemm_data.mm_input_projection_weight_ptr, output,

        batch_size, sequence_length_padded,  hidden_size, hidden_size_padded,  down_projection_size
    
    );
    auto end_matmul = std::chrono::high_resolution_clock::now();
    if(print_time_details){
        std::cout << "Time taken for MM_DOWN_PROJECTION: "
                << std::chrono::duration_cast<std::chrono::milliseconds>(end_matmul - start_matmul).count()
                << " ms" << std::endl;
    }


    if(verify_value){   
        safetensors::tensor_t norm_result;
        gemm_data.prefill_data_st.tensors.at(gemm_data.prefill_name_to_tensor_idx["after_mm_input_projection"], &norm_result);
        assert(safetensors::get_dtype_str(norm_result.dtype) == "F32");
        float *norm_res_ptr = reinterpret_cast<float *>(get_tensor_data_ptr(gemm_data.prefill_databuffer_ptr, norm_result));
        std::cout << "Error matrix after MM_PROJECTION" << std::endl;
        //NOTE: sequence_length is not padded, but down_projection_size is the output dimension
        print_error_metrics(output, norm_res_ptr,  batch_size, sequence_length, down_projection_size, 
            sequence_length_padded, down_projection_size);


        // store the result
        float rmse = get_rmse(output, norm_res_ptr, batch_size, sequence_length, down_projection_size, sequence_length_padded, down_projection_size);
        float relativeL1 = get_relativeL1(output, norm_res_ptr, batch_size, sequence_length, down_projection_size, sequence_length_padded, down_projection_size);
        float relativeL2 = get_relativeL2(output, norm_res_ptr, batch_size, sequence_length, down_projection_size, sequence_length_padded, down_projection_size);
        float cos_sim = get_cosine_similarity(output, norm_res_ptr, batch_size, sequence_length, down_projection_size, sequence_length_padded, down_projection_size);
        float rms_v = cal_rms_value(output, batch_size * sequence_length_padded * down_projection_size);  
        l1_error.push_back(relativeL1);
        l2_error.push_back(relativeL2);
        rms_error.push_back(rmse);
        cosine_simiarity.push_back(cos_sim);
        rms_value.push_back(rms_v);
    }
    


}
void processGemmaRMSNorm(
    std::bfloat16_t * __restrict data, //[batch_size, seq_len, hidden_size_padded_to_512]

    const int batch_size,
    const int sequence_length,
    const int hidden_size,
    const int sequence_length_padded, // this is the padded sequence length
    const int hidden_size_padded, // this is the padded hidden size
    
    std::vector<float> &l1_error,
    std::vector<float> &l2_error,
    std::vector<float> &rms_error,
    std::vector<float> & cosine_simiarity,
    std::vector<float> &rms_value,
    GemmaTensorData& gemm_data,
    bool verify_value,
    bool print_time_details,
    float eps
)
{



    //NOTEL Gemma RMS norm requires adding 1.0 to weights
    // This is Done beforehand
    auto start = std::chrono::high_resolution_clock::now();
    rmsnorm_avx512_bf16_single_core(
        data, gemm_data.gemma_rms_norm_weight_ptr, batch_size, sequence_length, sequence_length_padded, hidden_size, hidden_size_padded, eps
    );
    auto end = std::chrono::high_resolution_clock::now();
    if(print_time_details){
        std::cout << "Time taken for GemmaRMSNorm: "
                  << std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count()
                  << " ms" << std::endl;
    }
    if(verify_value){

        // showe the errors
        safetensors::tensor_t norm_result;
        gemm_data.prefill_data_st.tensors.at(gemm_data.prefill_name_to_tensor_idx["after_mm_soft_emb_norm"], &norm_result);
        assert(safetensors::get_dtype_str(norm_result.dtype) == "F32");
        float *norm_res_ptr = reinterpret_cast<float *>(get_tensor_data_ptr(gemm_data.prefill_databuffer_ptr, norm_result));
        std::cout << "Error matrix after GemmaRMSNorm" << std::endl;
        //NOTE: sequence_length is not padded, but hidden size is padded for this version
        print_error_metrics(data, norm_res_ptr,  batch_size,sequence_length, hidden_size,  sequence_length_padded, hidden_size_padded);
        



       // store the result
        float rmse = get_rmse(data, norm_res_ptr, batch_size, sequence_length, hidden_size, sequence_length_padded, hidden_size_padded);
        float relativeL1 = get_relativeL1(data, norm_res_ptr, batch_size, sequence_length, hidden_size, sequence_length_padded, hidden_size_padded);
        float relativeL2 = get_relativeL2(data, norm_res_ptr, batch_size, sequence_length, hidden_size, sequence_length_padded, hidden_size_padded);
        float cos_sim = get_cosine_similarity(data, norm_res_ptr, batch_size, sequence_length, hidden_size, sequence_length_padded, hidden_size_padded);
        float rms_v = cal_rms_value(data, batch_size* sequence_length_padded* hidden_size_padded);  
        l1_error.push_back(relativeL1);
        l2_error.push_back(relativeL2);
        rms_error.push_back(rmse);
        cosine_simiarity.push_back(cos_sim);
        rms_value.push_back(rms_v);        
    }

};

void processConv2D_with_Bias(
    buffer<std::bfloat16_t> &conv2dOutput,
    
    const std::bfloat16_t *image_ptr, int num_of_image, int C_in, int H_in, int W_in, 
    int conv2d_stride,

    GemmaTensorData& gemm_data,
    bool verify_value,
    bool print_time_details
)
{


    int C_out = gemm_data.conv2d_bias_tensor.shape[0];
    assert(C_in == gemm_data.conv2d_kernels_tensor.shape[1]);
    int K_H = gemm_data.conv2d_kernels_tensor.shape[2];
    int K_W = gemm_data.conv2d_kernels_tensor.shape[3]; // Assume kernel width is available
    int K = K_H;                       // Use square kernel size

    // Correctly calculate both output height and width
    int H_out = (H_in - K) / conv2d_stride + 1;
    int W_out = (W_in - K) / conv2d_stride + 1;

    // Use H_out * W_out for size and offset calculations
    int single_output_feature_map_size = C_out * H_out * W_out;
    int conv2d_output_size = num_of_image * single_output_feature_map_size;
   
    auto start_conv2d = std::chrono::high_resolution_clock::now();
    // first, do the convolution2D with bias
    for (int i = 0; i < num_of_image; i++)
    {
        assert(conv2dOutput.size() >= num_of_image * C_out * H_out * W_out);
        //NOTE: The data output becomes [num_image, H_out*W_out, C_out]
        // For perfomrance reasnos
        conv2d_avx512_bf16_ptr_bias_hwc_out(
            image_ptr + i * (C_in * H_in * W_in),
            gemm_data.conv2d_kernel_ptr, gemm_data.conv2d_bias_ptr,
            conv2dOutput.data() + i * (C_out * H_out * W_out), C_in, H_in, W_in, C_out, K, conv2d_stride);
    }
    auto end_conv2d = std::chrono::high_resolution_clock::now();
    if(print_time_details)
    {
        // Print the time taken for the convolution operation
        std::cout << "Time taken for Conv2D: "
                << std::chrono::duration_cast<std::chrono::milliseconds>(end_conv2d - start_conv2d).count()
                << " ms" << std::endl;
    }
    if(verify_value){

        // showe the errors
        safetensors::tensor_t conv2d_result_tensors;
        gemm_data.prefill_data_st.tensors.at(gemm_data.prefill_name_to_tensor_idx["after_conv2d_with_reordered"], &conv2d_result_tensors);
        assert(safetensors::get_dtype_str(conv2d_result_tensors.dtype) == "F32");
        float *conv2d_ptr = reinterpret_cast<float *>(get_tensor_data_ptr(gemm_data.prefill_databuffer_ptr, conv2d_result_tensors));
        std::cout << "Error matrix after conv2d" << std::endl;
        //NOTe: at this point, nothing is being padded yet
        print_error_metrics(conv2d_ptr, conv2dOutput.data(), num_of_image, H_out*W_out, C_out, H_out*W_out, C_out);

    }

}





void processEmbedding(
    std::bfloat16_t * __restrict data, //[batch_size, seq_len, hidden_size_padded_to_512]

    const int batch_size,
    const int sequence_length,
    const int hidden_size,
    const int hidden_size_padded,

    GemmaTensorData& gemm_data,
    bool verify_value,
    bool print_time_details
)
{


    auto add_embedding_start = std::chrono::high_resolution_clock::now();
    add_embedding(
        data, (const float *)gemm_data.embedding_weight_ptr, batch_size, sequence_length, hidden_size, hidden_size_padded
    );
    auto end_add_embedding = std::chrono::high_resolution_clock::now();
    if(print_time_details){
        std::cout << "Time taken for add_embedding: "
                << std::chrono::duration_cast<std::chrono::milliseconds>(end_add_embedding - add_embedding_start).count()
                << " ms" << std::endl;
    }

    if(verify_value){

        // showe the errors
        safetensors::tensor_t embedding_result;
        gemm_data.prefill_data_st.tensors.at(gemm_data.prefill_name_to_tensor_idx["after_embeddings"], &embedding_result);
        assert(safetensors::get_dtype_str(embedding_result.dtype) == "F32");
        float *embedd_res_ptr = reinterpret_cast<float *>(get_tensor_data_ptr(gemm_data.prefill_databuffer_ptr, embedding_result));
        std::cout << "Error matrix after embedding" << std::endl;
        //NOTE: sequence_length is not padded, but hidden size is padded for this version
        print_error_metrics(data, embedd_res_ptr,  batch_size,sequence_length, hidden_size,  sequence_length, hidden_size_padded);

    }

}


int process_average_pooling(
    std::bfloat16_t * __restrict data, //[batch_size, seq_len_padded, hidden_size_padded]
    const int batch_size, const int sequence_length, const int hidden_size,
    const int sequence_length_padded, // this is the padded sequence length
    const int hidden_size_padded, // this is the padded hidden size
    const int kernel_size, // this is the kernel size
    const int stride, // this is the stride size    

    std::vector<float> &l1_error,
    std::vector<float> &l2_error,
    std::vector<float> &rms_error,
    std::vector<float> & cosine_simiarity,
    std::vector<float> &rms_value,
    GemmaTensorData& gemm_data,
    bool verify_value,
    bool print_time_details
){

    auto start_average_pooling = std::chrono::high_resolution_clock::now();
    int output_seq_length = average_pooling_avx512(
        data, batch_size, sequence_length, sequence_length_padded,
        hidden_size, hidden_size_padded, kernel_size, stride, 0// padding = 0
    );
    auto end_average_pooling = std::chrono::high_resolution_clock::now();

    if(print_time_details){
        std::cout << "Time taken for average pooling: "
            << std::chrono::duration_cast<std::chrono::milliseconds>(end_average_pooling - start_average_pooling).count()
            << " ms" << std::endl;
    }


    if(verify_value){

        safetensors::tensor_t avg_pooling_result;
        gemm_data.prefill_data_st.tensors.at(gemm_data.prefill_name_to_tensor_idx["after_average_pooling"], &avg_pooling_result);
        assert(safetensors::get_dtype_str(avg_pooling_result.dtype) == "F32");
        float *avg_pooling_res_ptr = reinterpret_cast<float *>(get_tensor_data_ptr(gemm_data.prefill_databuffer_ptr, avg_pooling_result));

        print_error_metrics(data, avg_pooling_res_ptr, batch_size, output_seq_length, hidden_size, output_seq_length, hidden_size_padded);


        // store the result
        float rmse = get_rmse(data, avg_pooling_res_ptr, batch_size, output_seq_length, hidden_size, output_seq_length, hidden_size_padded);
        float relativeL1 = get_relativeL1(data, avg_pooling_res_ptr, batch_size, output_seq_length, hidden_size, output_seq_length, hidden_size_padded);
        float relativeL2 = get_relativeL2(data, avg_pooling_res_ptr, batch_size, output_seq_length, hidden_size, output_seq_length, hidden_size_padded);
        float cos_sim = get_cosine_similarity(data, avg_pooling_res_ptr, batch_size, output_seq_length, hidden_size, output_seq_length, hidden_size_padded);
        float rms_v = cal_rms_value(data, batch_size* output_seq_length* hidden_size_padded);  
        l1_error.push_back(relativeL1);
        l2_error.push_back(relativeL2);
        rms_error.push_back(rmse);
        cosine_simiarity.push_back(cos_sim);
        rms_value.push_back(rms_v);
    }
    return output_seq_length;

}   


void process_post_layer_norm(
    std::bfloat16_t * __restrict data, //[batch_size, seq_len_padded, hidden_size_padded]
    const int batch_size, const int sequence_length, const int hidden_size,
    const int sequence_length_padded, // this is the padded sequence length
    const int hidden_size_padded, // this is the padded hidden size

    const float post_layernorm_eps,


    std::vector<float> &l1_error,
    std::vector<float> &l2_error,
    std::vector<float> &rms_error,
    std::vector<float> & cosine_simiarity,
    std::vector<float> &rms_value,

    GemmaTensorData& gemm_data,
    bool verify_value,
    bool print_time_details

){



    auto start_post_layernorm = std::chrono::high_resolution_clock::now();
    layernorm_avx512_bf16_single_core(
        data, gemm_data.post_layer_norm_weight_ptr, gemm_data.post_layer_norm_bias_ptr, batch_size, sequence_length, sequence_length_padded, hidden_size, hidden_size_padded, post_layernorm_eps
    );
    auto end_post_layernorm = std::chrono::high_resolution_clock::now();
    if(print_time_details){
        std::cout << "Time taken for post layer norm: "
                  << std::chrono::duration_cast<std::chrono::milliseconds>(end_post_layernorm - start_post_layernorm).count()
                  << " ms" << std::endl;
    }

    if(verify_value){
        safetensors::tensor_t layer_final_res;
        gemm_data.prefill_data_st.tensors.at(gemm_data.prefill_name_to_tensor_idx["after_post_layernorm"], &layer_final_res);
        assert(safetensors::get_dtype_str(layer_final_res.dtype) == "F32");
        float *layer_final_res_ptr = reinterpret_cast<float *>(get_tensor_data_ptr(gemm_data.prefill_databuffer_ptr, layer_final_res));
        std::cout << "Error matrix after post layer norm" << std::endl;

        print_error_metrics(data, layer_final_res_ptr, batch_size, sequence_length, hidden_size, sequence_length_padded, hidden_size_padded );

        // store the result
        

        float rmse = get_rmse(data, layer_final_res_ptr, batch_size, sequence_length, hidden_size, sequence_length_padded, hidden_size_padded);
        float relativeL1 = get_relativeL1(data, layer_final_res_ptr, batch_size, sequence_length, hidden_size, sequence_length_padded, hidden_size_padded);
        float relativeL2 = get_relativeL2(data, layer_final_res_ptr, batch_size, sequence_length, hidden_size, sequence_length_padded, hidden_size_padded);
        float cos_sim = get_cosine_similarity(data, layer_final_res_ptr, batch_size, sequence_length, hidden_size, sequence_length_padded, hidden_size_padded);

        float rms_v = cal_rms_value(data, batch_size* sequence_length_padded* hidden_size_padded);
        l1_error.push_back(relativeL1);
        l2_error.push_back(relativeL2);
        rms_error.push_back(rmse);
        cosine_simiarity.push_back(cos_sim);
        rms_value.push_back(rms_v);
    }
}

void processEncoderLayer(
    std::bfloat16_t * __restrict data, //[batch_size, seq_len_padded, hidden_size_padded]
    const int batch_size, const int sequence_length, const int hidden_size,
    const int sequence_length_padded, // this is the padded sequence length
    const int hidden_size_padded, // this is the padded hidden size
    const int layer_id,     
    const size_t num_heads,
    const size_t head_dim, const size_t intermediate_size,
    const size_t padded_intermediate_size,

    std::vector<float> &l1_error,
    std::vector<float> &l2_error,
    std::vector<float> &rms_error,
    std::vector<float> & cosine_simiarity,
    std::vector<float> &rms_value,
    const float layernorm_eps,    
    GemmaTensorData& gemm_data,
    bool verify_value,
    bool print_time_details
){

    std::vector<std::bfloat16_t> residual_1(data, data + batch_size*sequence_length_padded*hidden_size_padded);
    // norm 1

    auto start_norm1 = std::chrono::high_resolution_clock::now();
    layernorm_avx512_bf16_single_core(
        data, gemm_data.encoder_layer_norm_1_weight_ptr[layer_id], gemm_data.encoder_layer_norm_1_bias_ptr[layer_id], batch_size, sequence_length, sequence_length_padded, hidden_size, hidden_size_padded, layernorm_eps
    );
    auto end_norm1 = std::chrono::high_resolution_clock::now();
    if(print_time_details){
        std::cout << "Time taken for norm1: "
                  << std::chrono::duration_cast<std::chrono::milliseconds>(end_norm1 - start_norm1).count()
                  << " ms" << std::endl;
    }

    if(verify_value){
        safetensors::tensor_t norm1_res;
        gemm_data.prefill_data_st.tensors.at(gemm_data.prefill_name_to_tensor_idx["layer_" + std::to_string(layer_id)+"_after_norm1"], &norm1_res);
        assert(safetensors::get_dtype_str(norm1_res.dtype) == "F32");
        float *norm1_res_ptr = reinterpret_cast<float *>(get_tensor_data_ptr(gemm_data.prefill_databuffer_ptr, norm1_res));
        std::cout << "Error matrix after norm1 at layer:" << std::to_string(layer_id) << std::endl;

        print_error_metrics(data,norm1_res_ptr, batch_size, sequence_length, hidden_size, sequence_length_padded, hidden_size_padded);
    }



    // now do the attention part

    // Below is done preprocess
    // The matrix are first padded, then store in column major format
    /*
    
    // // for now, we use cpu to 
    // //1. transpose  the q, k, v weight
    // // 2. store in column major
    // std::vector<std::bfloat16_t> q_weight_T(hidden_size_padded * hidden_size_padded);
    // std::vector<std::bfloat16_t> k_weight_T(hidden_size_padded * hidden_size_padded);
    // std::vector<std::bfloat16_t> v_weight_T(hidden_size_padded * hidden_size_padded);
    // std::vector<std::bfloat16_t> output_weight_T(hidden_size_padded * hidden_size_padded);

    // for (int i = 0; i < hidden_size; i++) {
    //     for (int j = 0; j < hidden_size; j++) {
    //         // Transpose and store in column-major layout
    //         q_weight_T[i * hidden_size_padded + j]       = q_weight_ptr[j * hidden_size + i];
    //         k_weight_T[i * hidden_size_padded + j]       = k_weight_ptr[j * hidden_size + i];
    //         v_weight_T[i * hidden_size_padded + j]       = v_weight_ptr[j * hidden_size + i];
    //         output_weight_T[i * hidden_size_padded + j]  = output_weight_ptr[j * hidden_size + i];
    //     }
    // }

    //NOTE: it seem the safetensor weight matrix has already pre-transpose the matrixes??
    // std::vector<std::bfloat16_t> q_weight_col_major(hidden_size_padded * hidden_size_padded);
    // std::vector<std::bfloat16_t> k_weight_col_major(hidden_size_padded * hidden_size_padded);
    // std::vector<std::bfloat16_t> v_weight_col_major(hidden_size_padded * hidden_size_padded);
    // std::vector<std::bfloat16_t> output_weight_col_major(hidden_size_padded * hidden_size_padded);

    // for (int col = 0; col < hidden_size; ++col) {
    //     for (int row = 0; row < hidden_size; ++row) {
    //         // Store in column-major layout: dst[row + col * ld]
    //         q_weight_col_major[row + col * hidden_size_padded]       = q_weight_ptr[row + col * hidden_size];
    //         k_weight_col_major[row + col * hidden_size_padded]       = k_weight_ptr[row + col * hidden_size];
    //         v_weight_col_major[row + col * hidden_size_padded]       = v_weight_ptr[row + col * hidden_size];
    //         output_weight_col_major[row + col * hidden_size_padded]  = output_weight_ptr[row + col * hidden_size];
    //     }
    // }   
    */
   
    auto attnetion_start = std::chrono::high_resolution_clock::now();
    multi_head_attention(
        data,
        // q_weight_col_major.data(),
        // k_weight_col_major.data(), 
        // v_weight_col_major.data(),
        
        
        // output_weight_col_major.data(),
        gemm_data.attn_q_weight_ptr[layer_id], gemm_data.attn_k_weight_ptr[layer_id], gemm_data.attn_v_weight_ptr[layer_id], gemm_data.output_weight_ptr[layer_id],


        gemm_data.attn_q_bias_ptr[layer_id], gemm_data.attn_k_bias_ptr[layer_id], gemm_data.attn_v_bias_ptr[layer_id], gemm_data.output_bias_ptr[layer_id],
        num_heads, head_dim, batch_size, sequence_length, sequence_length_padded, hidden_size_padded,

        gemm_data.q_project_mm_no_emulation,
        gemm_data.k_project_mm_no_emulation,
        gemm_data.v_project_mm_no_emulation,
        gemm_data.output_project_mm_no_emulation,        
        // (layer_id>15 && layer_id!=26)  ?   gemm_data.q_project_mm : gemm_data.q_project_mm_no_emulation,
        // (layer_id>15 && layer_id!=26)  ?   gemm_data.k_project_mm : gemm_data.k_project_mm_no_emulation,
        // (layer_id>15 && layer_id!=26)  ?   gemm_data.v_project_mm : gemm_data.v_project_mm_no_emulation,
        // (layer_id>15 && layer_id!=26)  ?   gemm_data.output_project_mm : gemm_data.output_project_mm_no_emulation
        gemm_data.flash_attention,
        print_time_details
    );
    auto attention_end = std::chrono::high_resolution_clock::now();
    if(print_time_details){
        std::cout << "Time taken for attention: "
                  << std::chrono::duration_cast<std::chrono::milliseconds>(attention_end - attnetion_start).count()
                  << " ms" << std::endl;
    }
    if(verify_value){
        safetensors::tensor_t attn_res;
       gemm_data.prefill_data_st.tensors.at(gemm_data.prefill_name_to_tensor_idx["layer_" + std::to_string(layer_id)+"_after_attention"], &attn_res);
        assert(safetensors::get_dtype_str(attn_res.dtype) == "F32");
        float *attn_res_ptr = reinterpret_cast<float *>(get_tensor_data_ptr(gemm_data.prefill_databuffer_ptr, attn_res));
        std::cout << "Error matrix after attention at layer:" << std::to_string(layer_id) << std::endl;

        print_error_metrics(data, attn_res_ptr,
            batch_size, sequence_length, hidden_size, sequence_length_padded, hidden_size_padded
        );
    }


    // now apply the residual back to the data
    vector_add_bfloat16(data, residual_1.data(),batch_size*sequence_length_padded*hidden_size_padded);

    std::vector<std::bfloat16_t> residual_2(data, data + batch_size*sequence_length_padded*hidden_size_padded);

    // now apply layernorm 2

    auto start_norm2 = std::chrono::high_resolution_clock::now();
    layernorm_avx512_bf16_single_core(
        data, gemm_data.encoder_layer_norm_2_weight_ptr[layer_id], gemm_data.encoder_layer_norm_2_bias_ptr[layer_id], batch_size, sequence_length, sequence_length_padded,  hidden_size, hidden_size_padded, layernorm_eps
    );
    auto end_norm2 = std::chrono::high_resolution_clock::now();

    if(print_time_details){
        std::cout << "Time taken for norm2: "
                  << std::chrono::duration_cast<std::chrono::milliseconds>(end_norm2 - start_norm2).count()
                  << " ms" << std::endl;
    }

    if(verify_value){
        safetensors::tensor_t norm2_res;
        gemm_data.prefill_data_st.tensors.at(gemm_data.prefill_name_to_tensor_idx["layer_" + std::to_string(layer_id)+"_after_norm2"], &norm2_res);
        assert(safetensors::get_dtype_str(norm2_res.dtype) == "F32");
        float *norm2_res_ptr = reinterpret_cast<float *>(get_tensor_data_ptr(gemm_data.prefill_databuffer_ptr, norm2_res));
        std::cout << "Error matrix after norm2 at layer:" << std::to_string(layer_id) << std::endl;

        print_error_metrics(data, norm2_res_ptr,  batch_size, sequence_length, hidden_size, sequence_length_padded, hidden_size_padded);
    }


    // it then does the MLP


    //Below is down before hand
    // It first doa  transpose of the matrix, then padded it, and then store the data in column major format
    /*
    // // Buffers to hold transposed and padded weight matrices in column-major layout.
    // // These are used to enable efficient GEMM operations (e.g., with cuBLAS or similar).
    // // Initialized to zero to handle padding implicitly.
    // std::vector<std::bfloat16_t> f1c_weight_T(hidden_size_padded * padded_intermediate_size, std::bfloat16_t(0));
    // std::vector<std::bfloat16_t> f2c_weight_T(padded_intermediate_size * hidden_size_padded, std::bfloat16_t(0));

    // if (need_fc1_transpose) {
    //     std::cout << "Transposing FC1 and applying padding (storing in column-major format)" << std::endl;
    //     // Original weight shape: [intermediate_size, hidden_size] (row-major in safetensors)
    //     // We compute its transpose: FC1^T -> [hidden_size, intermediate_size]
    //     // Then pad to [hidden_size_padded, padded_intermediate_size]
    //     // and store the result in **column-major** layout.
    //     //
    //     // The index mapping:
    //     //   f1c_weight_T[i * hidden_size_padded + h] = fc1_weight_ptr[i * hidden_size + h]
    //     // places element (i,h) from the original into column `i`, row `h` of a column-major matrix,
    //     // which corresponds to position [h][i] — i.e., the transpose.
    //     for (int h = 0; h < hidden_size; ++h) {
    //         for (int i = 0; i < intermediate_size; ++i) {
    //             f1c_weight_T[i * hidden_size_padded + h] = fc1_weight_ptr[i * hidden_size + h];
    //         }
    //     }
    //     // After this loop:
    //     //   f1c_weight_T contains FC1^T (padded), stored in column-major order.
    //     //   When read as a column-major matrix of shape [hidden_size_padded, padded_intermediate_size],
    //     //   it represents the correctly transposed and padded weight.
    // }

    // if (need_fc2_transpose) {
    //     std::cout << "Transposing FC2 and applying padding (storing in column-major format)" << std::endl;
    //     // Original weight shape: [hidden_size, intermediate_size] (row-major)
    //     // We compute its transpose: FC2^T -> [intermediate_size, hidden_size]
    //     // Then pad to [padded_intermediate_size, hidden_size_padded]
    //     // and store in **column-major** layout.
    //     //
    //     // The index:
    //     //   f2c_weight_T[h * padded_intermediate_size + i]
    //     // corresponds to column `h`, row `i` in a column-major matrix,
    //     // so we are placing fc2_weight[h][i] at [i][h] → transpose.
    //     for (int i = 0; i < intermediate_size; ++i) {
    //         for (int h = 0; h < hidden_size; ++h) {
    //             f2c_weight_T[h * padded_intermediate_size + i] = fc2_weight_ptr[h * intermediate_size + i];
    //         }
    //     }
    //     // After this loop:
    //     //   f2c_weight_T contains FC2^T (padded), stored in column-major order.
    //     //   When used in GEMM, it will act as the transposed weight matrix.
    // }
    */

    auto mlp_start = std::chrono::high_resolution_clock::now();
    // if(layer_id>15 && layer_id!= 26 ){
    if(false ){
            // Now call the function with the appropriate weights
        mlp_layer_avx512(
            data,
            gemm_data.mlp_fc1_weight_ptr[layer_id],
            gemm_data.mlp_fc1_bias_ptr[layer_id],
            gemm_data.mlp_fc2_weight_ptr[layer_id],
            gemm_data.mlp_fc2_bias_ptr[layer_id],
            batch_size, 
            sequence_length, hidden_size, intermediate_size,
            hidden_size_padded, padded_intermediate_size,
            gemm_data.fc1_mm, gemm_data.fc2_mm,
            print_time_details
        );
    }else{
            // Now call the function with the appropriate weights
        mlp_layer_avx512(
            data, 
            gemm_data.mlp_fc1_weight_ptr[layer_id],
            gemm_data.mlp_fc1_bias_ptr[layer_id],
            gemm_data.mlp_fc2_weight_ptr[layer_id],
            gemm_data.mlp_fc2_bias_ptr[layer_id],
            batch_size, 
            sequence_length, hidden_size, intermediate_size,
            hidden_size_padded, padded_intermediate_size,
            gemm_data.fc1_mm_no_emulation, gemm_data.fc2_mm_no_emulation,
            print_time_details            
        );  
    }

    auto mlp_end = std::chrono::high_resolution_clock::now();
    if(print_time_details){
        std::cout << "Time taken for MLP: "
                  << std::chrono::duration_cast<std::chrono::milliseconds>(mlp_end - mlp_start).count()
                  << " ms" << std::endl;
    }




    // Add residual connection back
    auto add_residual_start = std::chrono::high_resolution_clock::now();
    vector_add_bfloat16(data, residual_2.data(),batch_size*sequence_length_padded*hidden_size_padded);
    auto end_add_residual = std::chrono::high_resolution_clock::now();
    if(print_time_details)
    {
        std::cout << "Time taken for add residual: "
                << std::chrono::duration_cast<std::chrono::microseconds>(end_add_residual - add_residual_start).count()
                << " us" << std::endl;
    }
    if(verify_value){
        safetensors::tensor_t layer_final_res;
        gemm_data.prefill_data_st.tensors.at(gemm_data.prefill_name_to_tensor_idx["layer_" + std::to_string(layer_id)+"_final"], &layer_final_res);
        assert(safetensors::get_dtype_str(layer_final_res.dtype) == "F32");
        float *layer_final_res_ptr = reinterpret_cast<float *>(get_tensor_data_ptr(gemm_data.prefill_databuffer_ptr, layer_final_res));
        std::cout << "Error matrix this layer:" << std::to_string(layer_id) << std::endl;



        print_error_metrics(data, layer_final_res_ptr, batch_size, sequence_length, hidden_size, sequence_length_padded, hidden_size_padded);

        float rmse = get_rmse(data, layer_final_res_ptr, batch_size, sequence_length, hidden_size, sequence_length_padded, hidden_size_padded);
        float relativeL1 = get_relativeL1(data, layer_final_res_ptr, batch_size, sequence_length, hidden_size, sequence_length_padded, hidden_size_padded);
        float relativeL2 = get_relativeL2(data, layer_final_res_ptr, batch_size, sequence_length, hidden_size, sequence_length_padded, hidden_size_padded);
        float cos_sim = get_cosine_similarity(data, layer_final_res_ptr, batch_size, sequence_length, hidden_size, sequence_length_padded, hidden_size_padded);

        float rms_v = cal_rms_value(data, batch_size* sequence_length_padded* hidden_size_padded);
        l1_error.push_back(relativeL1);
        l2_error.push_back(relativeL2);
        rms_error.push_back(rmse);
        cosine_simiarity.push_back(cos_sim);
        rms_value.push_back(rms_v);

    }

}




#endif
