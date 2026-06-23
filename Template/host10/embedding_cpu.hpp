#ifndef __embedding_cpu__
#define __embedding_cpu__




#include <immintrin.h> // For AVX512 intrinsics
#include <stdfloat>    // For std::bfloat16_t (requires C++23)


/**
 * @brief Performs an in-place mixed-precision addition of positional embeddings.
 *
 * Adds a float embedding matrix to a bfloat16 data tensor.
 * This function requires a CPU with AVX512_BF16 instruction set support.
 *
 * @param data Pointer to the bfloat16 input/output tensor of shape [batch_size, sequence_length, padded_hidden_size].
 * @param positional_embedding Pointer to the float embedding matrix of shape [sequence_length, hidden_size].
 * @param batch_size The number of sequences in the batch.
 * @param sequence_length The number of tokens in each sequence (4096).
 * @param hidden_size The size of the embedding vector for each token (1152).
 * @param padded_hidden_size: The size of embedding vector being padded to 1536
 */
void add_embedding(
    std::bfloat16_t* __restrict data,
    const float* __restrict positional_embedding,
    const int batch_size,
    const int sequence_length,
    const int hidden_size,
    const int padded_hidden_size) {

    const long long sequence_mem_size = (long long)sequence_length * padded_hidden_size;

    for (int i = 0; i < batch_size; ++i) {
        std::bfloat16_t* data_sequence = data + i * sequence_mem_size;

        for (int j = 0; j < sequence_length; ++j) {
            const long long data_token_offset = (long long)j * padded_hidden_size;
            const long long embedding_token_offset = (long long)j * hidden_size;
            std::bfloat16_t* data_token_vec = data_sequence + data_token_offset;
            const float* embedding_vec = positional_embedding + embedding_token_offset;

            for (int k = 0; k < hidden_size; k += 16) {

                // 1. Load 16 bfloat16 values into a generic 256-bit integer vector.
                __m256i data_bf16_raw = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(data_token_vec + k)
                );
                // 2. Reinterpret the bits as a bfloat16 vector, then convert to float32.
                __m512 data_fp32 = _mm512_cvtpbh_ps(
                    reinterpret_cast<__m256bh>(data_bf16_raw)
                );

                // Load 16 float values from the embedding matrix.
                __m512 embedding_fp32 = _mm512_loadu_ps(embedding_vec + k);

                // Add the two float32 vectors.
                __m512 result_fp32 = _mm512_add_ps(data_fp32, embedding_fp32);

                // Convert the float32 result back to a bfloat16 vector.
                __m256bh result_bf16 = _mm512_cvtneps_pbh(result_fp32);

                // Store the 16 bfloat16 results back into the data tensor.
                _mm256_storeu_si256(
                    reinterpret_cast<__m256i*>(data_token_vec + k),
                    reinterpret_cast<__m256i>(result_bf16)
                );
            }
        }
    }
}

#endif