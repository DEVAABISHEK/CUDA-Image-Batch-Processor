// Image Batch Processor using NVIDIA CUDA NPP Library
#include <iostream>
#include <vector>
#include <string>
#include <filesystem>
#include <chrono>
#include <npp.h>
#include <nppi.h>

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

namespace fs = std::filesystem;

void checkNppStatus(NppStatus status, const std::string& message) {
    if (status != NPP_SUCCESS) {
        std::cerr << "NPP Error: " << message << " (Code: " << status << ")" << std::endl;
        exit(EXIT_FAILURE);
    }
}

void processImageNPP(const std::string& inputPath, const std::string& outputPath) {
    int width, height, channels;
    unsigned char* h_img = stbi_load(inputPath.c_str(), &width, &height, &channels, 1);
    if (!h_img) {
        std::cerr << "Failed to load image: " << inputPath << std::endl;
        return;
    }

    size_t imgSize = width * height * sizeof(Npp8u);
    Npp8u *d_src = nullptr, *d_dst = nullptr;

    cudaMalloc(reinterpret_cast<void**>(&d_src), imgSize);
    cudaMalloc(reinterpret_cast<void**>(&d_dst), imgSize);

    cudaMemcpy(d_src, h_img, imgSize, cudaMemcpyHostToDevice);

    NppiSize oSizeROI = {width, height};
    NppStatus status = nppiFilterBox_8u_C1R(
        d_src, width * sizeof(Npp8u),
        d_dst, width * sizeof(Npp8u),
        oSizeROI,
        {5, 5},
        {2, 2}
    );
    checkNppStatus(status, "Box Filter execution failed");

    std::vector<Npp8u> h_dst(width * height);
    cudaMemcpy(h_dst.data(), d_dst, imgSize, cudaMemcpyDeviceToHost);

    stbi_write_jpg(outputPath.c_str(), width, height, 1, h_dst.data(), 100);

    stbi_image_free(h_img);
    cudaFree(d_src);
    cudaFree(d_dst);
}

int main(int argc, char* argv[]) {
    std::string inputDir = "./data/input";
    std::string outputDir = "./data/output";

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--input" && i + 1 < argc) {
            inputDir = argv[++i];
        } else if (arg == "--output" && i + 1 < argc) {
            outputDir = argv[++i];
        }
    }

    if (!fs::exists(outputDir)) {
        fs::create_directories(outputDir);
    }

    std::cout << "Processing image batch from " << inputDir << " to " << outputDir << std::endl;

    auto start = std::chrono::high_resolution_clock::now();
    int count = 0;

    for (const auto& entry : fs::directory_iterator(inputDir)) {
        if (entry.is_regular_file()) {
            std::string inputPath = entry.path().string();
            std::string outputPath = outputDir + "/" + entry.path().filename().string();
            processImageNPP(inputPath, outputPath);
            count++;
        }
    }

    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> duration = end - start;

    std::cout << "Successfully processed " << count << " images in " << duration.count() << " ms." << std::endl;

    return 0;
}
