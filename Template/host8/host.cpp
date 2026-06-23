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
#include "experimental/xrt_kernel.h"
#include "experimental/xrt_queue.h"
#include "conv2d_cpu.hpp"
#include <iomanip>
namespace po = boost::program_options;

int round_up_to_multiple(int x, int multiple)
{
    return ((x + multiple - 1) / multiple) * multiple;
}

float get_relativeL2(buffer<dtype_out> &y, buffer<dtype_out> &y_ref)
{
    float rmse = 0;
    float ref_sum = 0;
    for (int i = 0; i < y.size(); i++)
    {
        ref_sum += y_ref[i] * y_ref[i];
        rmse += (y[i] - y_ref[i]) * (y[i] - y_ref[i]);
    }
    return sqrt(rmse / y.size()) / sqrt(ref_sum / y.size());
}

float get_relativeL1(buffer<dtype_out> &y, buffer<dtype_out> &y_ref)
{
    float l1 = 0;
    float ref_sum = 0;
    for (int i = 0; i < y.size(); i++)
    {
        ref_sum += abs(y_ref[i]);
        l1 += abs(y[i] - y_ref[i]);
    }
    return l1 / ref_sum;
}

float get_rmse(buffer<dtype_out> &y, buffer<dtype_out> &y_ref)
{
    float rmse = 0;
    for (int i = 0; i < y.size(); i++)
    {
        rmse += (y[i] - y_ref[i]) * (y[i] - y_ref[i]);
    }
    return sqrt(rmse / y.size());
}

float get_cosine_similarity(buffer<dtype_out> &y, buffer<dtype_out> &y_ref)
{
    float dot_product = 0;
    float norm_y = 0;
    float norm_y_ref = 0;
    for (int i = 0; i < y.size(); i++)
    {
        dot_product += y[i] * y_ref[i];
        norm_y += y[i] * y[i];
        norm_y_ref += y_ref[i] * y_ref[i];
    }
    return dot_product / (sqrt(norm_y) * sqrt(norm_y_ref));
}

int main(int argc, const char *argv[])
{
    // Fix the seed to ensure reproducibility in CI.
    srand(0);
    int max_rand = 3;
    int min_rand = -3;
    bool pass = true;
    // NPU instance
    npu_manager npu_instance(npu_device::device_npu2);
    if (VERBOSE >= 1)
    {
        npu_instance.get_npu_power(true);
        npu_instance.print_npu_info();
    }

    std::string xclbin_name = "build/xclbins/conv2d.xclbin";
    npu_app_desc accel_desc_0, accel_desc_1;
    accel_desc_0.xclbin_name = xclbin_name;
    accel_desc_0.app_name = "mvm_i8_compiled";

    npu_app app_0 = npu_instance.create_app(accel_desc_0);
    app_0.instr_seq->from_file("build/insts/conv2d.txt");
    buffer<float> seq_0 = app_0.instr_seq->dump().cast_to<float>();

    int Row_in = 14;
    int Column_in = 56;
    int C_in = 3;
    int stride = 14;
    int padding = 0;

    int K_Row = 14;
    int K_Column = 14;
    int C_out = 16; // TODO:divisble by r for now
    int r = 4;
    int s = 8;

    int Row_out = (Row_in + 2 * padding - K_Row) / stride + 1;
    int Column_out = (Column_in + 2 * padding - K_Column) / stride + 1;

    int individual_kernel_size_theory = (K_Row * K_Column * C_in);
    int kernel_in_size_theory = individual_kernel_size_theory * C_out;
    int matrix_in_size_theory = Row_in * Column_in * C_in;

    int matrix_out_size = Row_out * Column_out * C_out;

    //  now the size/value with padding
    int input_individual_kernel_size_padded = round_up_to_multiple(K_Row * K_Column, s) * C_in;
    int input_C_out_padded = round_up_to_multiple(C_out, r);
    int kernel_in_size_padded = input_C_out_padded * input_individual_kernel_size_padded;

    // print some debug info forme

    // TODO: for now is float
    static_assert(sizeof(dtype_in) == 4);

    // reference datat
    std::vector<std::vector<dtype_in>> kernels_cpu;

    // organized as
    /*
        [C_out, C_in, K_ROW*K_COL] in row major order
    */

    std::vector<dtype_in> matrix_in_cpu;
    /*
        // organized as
        [C_in, Row_in*Column_in ] in row major order
    */

    std::vector<std::vector<dtype_out>> cpu_res;
    /*
        // organized as
        [C_out, Row_out* Column_out] in row majort order
    */
    for (int k = 0; k < C_out; k++)
    {
        std::vector<dtype_in> ker;
        for (int i = 0; i < individual_kernel_size_theory; i++)
        {
            // ker.push_back(min_rand + std::rand() % (max_rand- min_rand + 1));
            ker.push_back((i + 1+k )%5);

        }
        kernels_cpu.push_back(ker);
    }

    for (int i = 0; i < matrix_in_size_theory; i++)
    {
        matrix_in_cpu.push_back(i%20);
    }

    header_print("info", "calculating referenced values");

    cpu_res = conv2d_multi_kernel(
        matrix_in_cpu, C_in, Row_in, Column_in,
        kernels_cpu, K_Row, padding, stride

    );

    print_convolution_details(
        matrix_in_cpu, C_in, Row_in, Column_in,
        kernels_cpu, K_Row,
        cpu_res, Row_out, Column_out);

    // create a flattened version of kernels
    std::vector<dtype_in> kernels_flatten;
    flatten_2d_row_major(kernels_cpu, kernels_flatten);

    // allocate bo buffer
    buffer<dtype_in> kernel_0 = app_0.create_bo_buffer<dtype_in>(kernel_in_size_padded, 3);
    buffer<dtype_in> matrix_in_0 = app_0.create_bo_buffer<dtype_in>(matrix_in_size_theory, 4);
    buffer<dtype_out> matrix_out_0 = app_0.create_bo_buffer<dtype_out>(matrix_out_size, 5);

    /// allocating the buffers
    // note: Data reordering is needed before sending data to shimtile
    // reorder the kernel data that is [C_out, C_in, K_ROW* K_COL] into [C_in, C_out, K_ROW* K_COL]

    // // Then reorder the data from [C_in, C_out, K_ROW* K_COL]   to [C_in, C_out/r, (K_ROW*K_COL) /s] blocks
    // // note: C_out is not necessarily divisblbe by r, similar K_ROW*K_COL is not necessarily dibisible by s
    dataTransformOnKernelData(K_Row, K_Column, C_out, C_in, r, s,
                              kernel_in_size_theory, kernel_in_size_padded,
                              kernels_flatten, kernel_0, false);

    convert_vector_to_bo_buffer( matrix_in_0, matrix_in_cpu);




    // now sending data to npu
    kernel_0.sync_to_device();
    matrix_in_0.sync_to_device();
    app_0(kernel_0, matrix_in_0, matrix_out_0);
    matrix_out_0.sync_from_device();

    buffer<dtype_out> y_ref(matrix_out_size);
    for(int row_idx = 0; row_idx <cpu_res.size(); row_idx++ ){
        int col_len = cpu_res.at(row_idx).size();
        for(int col_idx = 0; col_idx< col_len; col_idx++ ){

            y_ref[ row_idx*col_len + col_idx ] = cpu_res.at(row_idx).at(col_idx);
        }
    }
    // header_print("INFO", "y res");
    // utils::print_matrix(matrix_out_0, 64);
    // header_print("INFO", "y ref");
    // utils::print_matrix(y_ref, 64);
    // std::cout << "matrix_in_data"<< std::endl;
    // for(int i = 0; i < matrix_in_size; i++){
    //     std::cout << matrix_in_0[i] << " ";
    // }
    // std::cout << std::endl;

    std::cout << "matrix_out_data" << std::endl;
    std::cout << "matrix_out_data" << std::endl;
    for (int i = 0; i < matrix_out_size; i++)
    {
        std::cout << std::fixed << std::setprecision(2) << matrix_out_0[i] << " ";
        if ((i + 1) % Column_out == 0) {
            std::cout << std::endl;
        }
    }
    std::cout << std::endl;

    std::cout << std::endl;

    float rmse = get_rmse(matrix_out_0, y_ref);
    float relativeL1 = get_relativeL1(matrix_out_0, y_ref);
    float relativeL2 = get_relativeL2(matrix_out_0, y_ref);
    float cosine_similarity = get_cosine_similarity(matrix_out_0, y_ref);

    header_print("info", "Relative L1: " << relativeL1);
    header_print("info", "Relative L2: " << relativeL2);
    header_print("info", "Cosine similarity: " << cosine_similarity);
    header_print("info", "RMSE: " << rmse);
    header_print("info", "Finished running kernel");
    header_print("info", "Running kernel with bare call (run based).");
    return 0;
}
