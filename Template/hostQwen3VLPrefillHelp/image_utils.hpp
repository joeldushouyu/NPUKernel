#pragma once

#include <vector>
#include <string>
#include <fstream>
#include <iostream>
#include <cstdint>

namespace image_utils {

    // Save planar RGB data as PPM format (simple, no compression)
    inline bool save_planar_rgb_as_ppm(
        const uint8_t* planar_data,
        int width, int height,
        const std::string& filename)
    {
        std::ofstream file(filename, std::ios::binary);
        if (!file.is_open()) {
            std::cerr << "Failed to open file: " << filename << std::endl;
            return false;
        }

        // PPM header
        file << "P6\n" << width << " " << height << "\n255\n";
        
        // Convert from planar RGB to interleaved RGB
        std::vector<uint8_t> interleaved(width * height * 3);
        size_t plane_size = width * height;
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                size_t pixel_idx = y * width + x;
                size_t interleaved_idx = pixel_idx * 3;
                interleaved[interleaved_idx + 0] = planar_data[pixel_idx];                    // R
                interleaved[interleaved_idx + 1] = planar_data[plane_size + pixel_idx];      // G
                interleaved[interleaved_idx + 2] = planar_data[2 * plane_size + pixel_idx]; // B
            }
        }
        
        file.write(reinterpret_cast<const char*>(interleaved.data()), interleaved.size());
        file.close();
        
        std::cout << "Saved image to: " << filename << std::endl;
        return true;
    }

    // Save interleaved RGB data as PPM format
    inline bool save_interleaved_rgb_as_ppm(
        const uint8_t* interleaved_data,
        int width, int height,
        const std::string& filename)
    {
        std::ofstream file(filename, std::ios::binary);
        if (!file.is_open()) {
            std::cerr << "Failed to open file: " << filename << std::endl;
            return false;
        }

        // PPM header
        file << "P6\n" << width << " " << height << "\n255\n";
        
        // Write interleaved RGB data directly
        size_t data_size = width * height * 3;
        file.write(reinterpret_cast<const char*>(interleaved_data), data_size);
        file.close();
        
        std::cout << "Saved image to: " << filename << std::endl;
        return true;
    }

    // Convert planar RGB to interleaved RGB
    inline std::vector<uint8_t> planar_to_interleaved(
        const uint8_t* planar_data,
        int width, int height)
    {
        std::vector<uint8_t> interleaved(width * height * 3);
        size_t plane_size = width * height;
        
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                size_t pixel_idx = y * width + x;
                size_t interleaved_idx = pixel_idx * 3;
                interleaved[interleaved_idx + 0] = planar_data[pixel_idx];                    // R
                interleaved[interleaved_idx + 1] = planar_data[plane_size + pixel_idx];      // G
                interleaved[interleaved_idx + 2] = planar_data[2 * plane_size + pixel_idx]; // B
            }
        }
        
        return interleaved;
    }

    // TODO: Add PNG support when library is available
    // Example: bool save_planar_rgb_as_png(const uint8_t* planar_data, int width, int height, const std::string& filename)
    // {
    //     // Implement using stb_image_write, lodepng, or similar library
    //     return false;
    // }

} // namespace image_utils