#include "conv2d_cpu.hpp"
#include "typedef.hpp"

std::vector<std::vector<float>> conv2d_multi_kernel(
    const std::vector<float> &input,
    int C_in, int H_in, int W_in,
    const std::vector<std::vector<float>> &kernels,
    int K, int padding, int stride)
{
    int C_out = kernels.size();
    int H_out = (H_in + 2 * padding - K) / stride + 1;
    int W_out = (W_in + 2 * padding - K) / stride + 1;

    std::vector<std::vector<float>> outputs(C_out, std::vector<float>(H_out * W_out));

    // Create a padded version of the input using cv::Mat for convenience
    cv::Mat input_mat(H_in * C_in, W_in, CV_32F, const_cast<float *>(input.data()));
    cv::Mat padded_input;
    cv::copyMakeBorder(input_mat, padded_input,
                       padding * C_in, padding * C_in, // Pad C_in groups of rows
                       padding, padding,
                       cv::BORDER_CONSTANT, 0);

    for (int co = 0; co < C_out; ++co)
    {
        // Create a cv::Mat header for the kernel for easy 2D access
        cv::Mat kernel_mat(K * C_in, K, CV_32F, const_cast<float *>(kernels[co].data()));

        for (int ho = 0; ho < H_out; ++ho)
        {
            for (int wo = 0; wo < W_out; ++wo)
            {
                float acc = 0.0f;
                // Get a region of interest (ROI) from the padded input
                // This ROI is the patch the kernel will multiply
                cv::Rect roi(wo * stride, ho * stride * C_in, K, K * C_in);
                cv::Mat input_patch = padded_input(roi);

                // Element-wise multiplication and summation (dot product)
                acc = input_patch.dot(kernel_mat);

                outputs[co][ho * W_out + wo] = acc;
            }
        }
    }
    return outputs;
}



void dataTransformOnKernelData(
    int K_Row, int K_Column, int C_out, int C_in,
    int r, int s,
    int kernel_in_size_theory, int kernel_in_size_padded,

    std::vector<dtype_in> kernels_cpu_flatten, // input [C_out, C_in, K_ROW*K_COL]

    buffer<dtype_in> &kernel_0_reorded, bool print_debug_info)
    
{

    assert(kernel_in_size_padded >= kernel_in_size_theory);
    assert(kernel_in_size_theory == C_out * (C_in * K_Row * K_Column));
    // first, flattern kernels_cpu into oneD array

    // print out kernel_0 data in memroy
    if (print_debug_info)
    {
        std::cout << "\n--- Kernel State [Before] Layout: [C_out, C_in, K_ROW*K_COL] ---\n";
        int K_sq = K_Row * K_Column;

        for (int co = 0; co < C_out; ++co)
        {
            std::cout << "Output Channel (co) = " << co << "\n";
            for (int ci = 0; ci < C_in; ++ci)
            {
                std::cout << "  Input Channel (ci) = " << ci << ": [ ";
                for (int k_idx = 0; k_idx < K_sq; ++k_idx)
                {
                    int src_idx = k_idx + ci * K_sq + co * (C_in * K_sq);
                    std::cout << std::setw(4) << kernels_cpu_flatten[src_idx] << " ";
                }
                std::cout << "]\n";
            }
            std::cout << "\n";
        }
        std::cout << "--------------------------------------------------------\n";
    }

    // note: Data reordering is needed before sending data to shimtile
    // reorder the kernel data that is [C_out, C_in, K_ROW* K_COL] into [C_in, C_out, K_ROW* K_COL]
    std::vector<dtype_in> kernel_temp(kernel_in_size_theory);
    for (int C_out_idx = 0; C_out_idx < C_out; ++C_out_idx)
    {
        for (int C_in_idx = 0; C_in_idx < C_in; ++C_in_idx)
        {
            for (int i_j = 0; i_j < K_Row * K_Column; ++i_j)
            {
                int src_idx = i_j + C_in_idx * K_Row * K_Column + C_out_idx * C_in * K_Row * K_Column;
                int dst_idx = i_j + C_out_idx * K_Row * K_Column + C_in_idx * C_out * K_Row * K_Column;
                kernel_temp[dst_idx] = kernels_cpu_flatten[src_idx];
            }
        }
    }

    if (print_debug_info)
    {
        std::cout << "data after stage1 transition" << std::endl;
        int kernel_block_size = K_Row * K_Column;
        for (size_t i = 0; i < kernel_temp.size(); ++i)
        {
            std::cout << kernel_temp[i] << "\t";
            if ((i + 1) % kernel_block_size == 0)
                std::cout << "\n";
        }
    }

    // Then reorder the data from [C_in, C_out, K_ROW* K_COL]   to [C_in, C_out/r, (K_ROW*K_COL) /s] blocks
    // note: C_out is not necessarily divisblbe by r, similar K_ROW*K_COL is not necessarily dibisible by s
    // Thus we need to padd both C_out to be multiple of r and (K_ROW*K_COL)/s to be multiple of S with 0

    // Stage 2: Corrected Tiling Logic
    int K_row_mult_K_col = K_Row * K_Column;
    // This is the slice size in the *source* buffer
    int src_slice_size = C_out * K_row_mult_K_col;

    int dst_idx = 0;

    // Calculate the number of blocks needed to cover the padded dimensions
    int C_OUT_div_r_ceil = (C_out + r - 1) / r;
    int ker_size_div_s_ceil = (K_row_mult_K_col + s - 1) / s;

    // Loop over each input channel
    for (int ci = 0; ci < C_in; ++ci)
    {

        // Calculate the starting offset for the current slice in the source buffer
        int src_slice_offset = ci * src_slice_size;

        // Iterate over the grid of blocks
        for (int block_row_idx = 0; block_row_idx < C_OUT_div_r_ceil; ++block_row_idx)
        {
            for (int block_col_idx = 0; block_col_idx < ker_size_div_s_ceil; ++block_col_idx)
            {

                // Iterate through a full r x s block
                for (int r_idx = 0; r_idx < r; ++r_idx)
                {
                    for (int s_idx = 0; s_idx < s; ++s_idx)
                    {

                        // Calculate global coordinates in the conceptual padded matrix
                        int global_row = (block_row_idx * r) + r_idx;
                        int global_col = (block_col_idx * s) + s_idx;

                        // Check if the coordinates are within the original data bounds
                        if (global_row < C_out && global_col < K_row_mult_K_col)
                        {
                            // If valid, copy the data from the source tensor
                            int src_idx = src_slice_offset + (global_row * K_row_mult_K_col) + global_col;
                            kernel_0_reorded[dst_idx] = kernel_temp[src_idx];
                        }
                        else
                        {
                            // If outside bounds, this is padding; write zero
                            kernel_0_reorded[dst_idx] = 0;
                        }
                        dst_idx++;
                    }
                }
            }
        }
    }
    // Calculate the total size of the padded buffer
    size_t kernel_0_padded_size = (size_t)C_in * C_OUT_div_r_ceil * ker_size_div_s_ceil * r * s;
    assert(kernel_in_size_padded ==kernel_0_padded_size );
    // print out the data for comparison
    if (print_debug_info)
    {
        // Updated description to reflect padding
        std::cout << "Reordered kernel_0 in Padded Block format: [C_in][num_row_blocks][num_col_blocks][r][s]\n";

        int K_sq = K_Row * K_Column;
        int ker_size_div_s_ceil = (K_sq + s - 1) / s;
        int C_OUT_div_r_ceil = (C_out + r - 1) / r;


        
        int current_idx = 0; // Tracks position in the flattened buffer

        for (int ci = 0; ci < C_in; ++ci)
        {
            std::cout << "Input Channel (ci) = " << ci << "\n";
            for (int block_row = 0; block_row < C_OUT_div_r_ceil; ++block_row)
            {
                for (int block_col = 0; block_col < ker_size_div_s_ceil; ++block_col)
                {
                    std::cout << "  Block (" << block_row << ", " << block_col << "): [ ";

                    // MODIFICATION: Removed std::min logic.
                    // Every block is now a full r * s in size in the buffer,
                    // including any padding zeros.
                    for (int i = 0; i < r * s; ++i)
                    {
                        // Check against the buffer's actual size to prevent out-of-bounds access
                        if (current_idx < kernel_0_padded_size)
                        {
                            std::cout << std::setw(1) << kernel_0_reorded[current_idx++] << " ";
                        }
                    }
                    std::cout << "]\n";
                }
            }
            std::cout << "\n";
        }

        // MODIFICATION: Update the raw data dump to print the entire padded buffer.
        std::cout << "\n--- Kernel State [After] Layout: Raw Data Dump (Padded) ---\n";
        std::cout << "[ ";
        // Use the calculated padded size, not the original input size.
        for (size_t i = 0; i < kernel_0_padded_size; ++i)
        {
            std::cout << kernel_0_reorded[i] << " ";
            // Add a newline every 16 elements for better readability
            if ((i > 0) && ((i + 1) % 16 == 0))
            {
                std::cout << "\n  ";
            }
        }
        std::cout << "]\n";
        std::cout << "-----------------------------------------------------\n";
    }
}