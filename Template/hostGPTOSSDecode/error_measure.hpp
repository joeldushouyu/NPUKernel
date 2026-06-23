#ifndef __error_measure_cpu__
#define __error_measure_cpu__

#include <type_traits> // Required for std::is_same_v
#include <stdfloat>
#include <algorithm> // For std::min
template<typename Ta,typename Tb >
float get_relativeL2(Ta* y, Tb* y_ref, int batch_size, int seq_len, int hidden_size, int seq_len_padded, int hidden_size_padded){
    static_assert(std::is_same_v<Ta, float> || std::is_same_v<Ta, std::bfloat16_t>, 
                    "Error: T must be either float or std::bfloat16_t.");
    float rmse = 0;
    float ref_sum = 0;
    for (int b = 0; b < batch_size; ++b) {
        for (int s = 0; s < seq_len; ++s) {
            for (int h = 0; h < hidden_size; ++h) {
                long long y_idx = (long long)b * seq_len_padded * hidden_size_padded + (long long)s * hidden_size_padded + h;
                long long y_ref_idx = (long long)b * seq_len * hidden_size + (long long)s * hidden_size + h;
                ref_sum += (float)y_ref[y_ref_idx] * (float)y_ref[y_ref_idx];
                rmse += ((float)y[y_idx] - (float)y_ref[y_ref_idx]) * ((float)y[y_idx] - (float)y_ref[y_ref_idx]);
            }
        }
    }
    int y_size = batch_size * seq_len * hidden_size;
    return sqrt(rmse / y_size) / sqrt(ref_sum / y_size);
}

// y is [batch_size, seq_len_padded, hidden_size_padded]
// y_ref is [batch_size, seq_len, hidden_size]
template<typename Ta,typename Tb >
float get_relativeL1(Ta* y, Tb *y_ref, int batch_size, int seq_len, int hidden_size, int seq_len_padded, int hidden_size_padded)
{
    float l1 = 0;
    float ref_sum = 0;
    for (int b = 0; b < batch_size; ++b) {
        for (int s = 0; s < seq_len; ++s) {
            for (int h = 0; h < hidden_size; ++h) {
                long long y_idx = (long long)b * seq_len_padded * hidden_size_padded + (long long)s * hidden_size_padded + h;
                long long y_ref_idx = (long long)b * seq_len * hidden_size + (long long)s * hidden_size + h;
                ref_sum += abs((float)y_ref[y_ref_idx]);
                l1 += abs((float)y[y_idx] - (float)y_ref[y_ref_idx]);
            }
        }
    }
    return l1 / ref_sum;
}


template<typename Ta,typename Tb >
float get_rmse(Ta *y, Tb *y_ref, int batch_size, int seq_len, int hidden_size, int seq_len_padded, int hidden_size_padded)
{
    float rmse = 0;
    for (int b = 0; b < batch_size; ++b) {
        for (int s = 0; s < seq_len; ++s) {
            for (int h = 0; h < hidden_size; ++h) {
                long long y_idx = (long long)b * seq_len_padded * hidden_size_padded + (long long)s * hidden_size_padded + h;
                long long y_ref_idx = (long long)b * seq_len * hidden_size + (long long)s * hidden_size + h;
                rmse += ((float)y[y_idx] - (float)y_ref[y_ref_idx]) * ((float)y[y_idx] - (float)y_ref[y_ref_idx]);
            }
        }
    }
    int y_size = batch_size * seq_len * hidden_size;
    return sqrt(rmse / y_size);
}

template<typename T>
float cal_rms_value(T* a, int a_size) {
    float sum_sq = 0.0f;
    for (int i = 0; i < a_size; ++i) {
        sum_sq += static_cast<float>(a[i]) * static_cast<float>(a[i]);
    }
    return std::sqrt(sum_sq / a_size);
}
template<typename Ta,typename Tb >
float get_cosine_similarity(Ta *y, Tb *y_ref, int batch_size, int seq_len, int hidden_size, int seq_len_padded, int hidden_size_padded)
{
    float dot_product = 0;
    float norm_y = 0;
    float norm_y_ref = 0;
    for (int b = 0; b < batch_size; ++b) {
        for (int s = 0; s < seq_len; ++s) {
            for (int h = 0; h < hidden_size; ++h) {
                long long y_idx = (long long)b * seq_len_padded * hidden_size_padded + (long long)s * hidden_size_padded + h;
                long long y_ref_idx = (long long)b * seq_len * hidden_size + (long long)s * hidden_size + h;
                dot_product += (float)y[y_idx] * (float)y_ref[y_ref_idx];
                norm_y += (float)y[y_idx] * (float)y[y_idx];
                norm_y_ref += (float)y_ref[y_ref_idx] * (float)y_ref[y_ref_idx];
            }
        }
    }
    return dot_product / (sqrt(norm_y) * sqrt(norm_y_ref));
}



template<typename T_a, typename T_b>
void print_error_metrics(T_a*a, T_b*b, int batch_size, int seq_len, int hidden_size, int seq_len_padded, int hidden_size_padded){

  
    float rmse = get_rmse(a, b, batch_size, seq_len, hidden_size, seq_len_padded, hidden_size_padded);
    float relativeL1 = get_relativeL1(a, b, batch_size, seq_len, hidden_size, seq_len_padded, hidden_size_padded);
    float relativeL2 = get_relativeL2(a, b, batch_size, seq_len, hidden_size, seq_len_padded, hidden_size_padded);
    float cosine_similarity = get_cosine_similarity(a, b, batch_size, seq_len, hidden_size, seq_len_padded, hidden_size_padded);


    // // raise error and exit abnorma if any of the error is nan value in float32
    // if (std::isnan(rmse) || std::isnan(relativeL1) || std::isnan(relativeL2) || std::isnan(cosine_similarity)){
    //     std::cerr << "error: NaN value detected in error metrics!" << std::endl;
    //     exit(1);
    // }
    // header_print("info", "Relative L1: " << relativeL1);
    // header_print("info", "Relative L2: " << relativeL2);
    // header_print("info", "Cosine similarity: " << cosine_similarity);
    // header_print("info", "RMSE: " << rmse);
    std::cout << "info: Relative L1: "<<relativeL1 << std::endl;
    std::cout << "info: Relative L2: "<<relativeL2 << std::endl;
    std::cout << "info: Cosine similarity: "<<cosine_similarity << std::endl;
    std::cout << "info: RMSE: "<<rmse << std::endl;

}
#endif