
#include <cmath>
#include <stdexcept>
#include <iostream>
#include <algorithm>
#include <vector>
#include <cstdint>
#include <stdfloat>
#pragma once



constexpr unsigned int QWEN3_PATCH_SIZE = 16;
constexpr unsigned int QWEN3_IMAGE_MERGE_SIZE=2;
constexpr unsigned int QWEN3_SPATIAL_MERGE_SIZE=2;
constexpr unsigned int QWEN3_SHORTEST_EDGE = 65536;
constexpr unsigned int QWEN3_LONGEST_EDGE = 16777216;
constexpr float QWEN3_VISION_RESCALE_FACTOR = 0.00392156862745098;
constexpr float QWEN3_VISION_RESCALE_IMAGE_MEAN = 0.5f;
constexpr float QWEN3_VISION_RESCALE_IMAGE_STD = 0.5f;
constexpr unsigned int QWEN3_TEMPORAL_PATCH_SIZE = 2;
constexpr unsigned int QWEN3_MERGE_SIZE = 2;

constexpr unsigned int QWEN3_VISION_EMBED_DIM = 1024;
constexpr unsigned int QWEN3_VISION_NUM_HEADS = 16;
constexpr unsigned int QWEN3_VISION_HEAD_DIM = QWEN3_VISION_EMBED_DIM / QWEN3_VISION_NUM_HEADS;
constexpr unsigned int QWEN3_VISION_HIDDEN_SIZE = QWEN3_VISION_EMBED_DIM;
constexpr unsigned int QWEN3_VISION_MLP_INTERMEDIATE_SIZE = 4096;
constexpr unsigned int QWEN3_VISION_NUM_POSITION_EMBEDDINGS = 2304;
constexpr unsigned int QWEN3_VISION_NUM_LAYERS = 24;
constexpr float QWEN3_VISION_LAYER_NORM_EPSILON = 1e-6f;
constexpr unsigned int QWEN3_DEEPSTACK_OUTPUT_SIZE = 2560;

void smart_resize(
    int height,
    int width,
    int& h_bar,
    int& w_bar,
    int factor,
    int min_pixels,
    int max_pixels
);



void image_preprocess(

    uint8_t* cur_image_ptr,
    std::vector<std::bfloat16_t> & pixel_values, std::vector<std::vector<int32_t>> & image_grid_thw,
    int width, int height, int channels
);


void simd_add(
    std::bfloat16_t* input1,
    std::bfloat16_t* input2,
    std::bfloat16_t* output,
    size_t size
);


void simd_fc1_bias_with_gelu(
    std::bfloat16_t* input, 
    std::bfloat16_t* bias, 
    std::bfloat16_t* output, 
    size_t size
);
void fc1_bias_with_gelu_scalar_ref(
    const std::bfloat16_t* input,
    const std::bfloat16_t* bias,
    std::bfloat16_t* output,
    size_t size
);

void gelu_bfloat16_ref(
    const std::bfloat16_t* input,
    std::bfloat16_t* output,
    size_t size
);

void gelu_bfloat16_ref(
    const float* input,
    std::bfloat16_t* output,
    size_t size
);
// GELU activation function with tanh approximation (same as PytorchGELUTanh)
inline float gelu_tanh(float x) {
    return 0.5f * x * (1 + std::tanh(std::sqrt(2.0f / M_PI) * (x + 0.044715f * x * x * x)));
}