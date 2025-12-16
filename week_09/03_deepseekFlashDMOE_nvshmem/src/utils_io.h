#pragma once
#include <fstream>
#include <vector>
#include <string>
#include <iostream>
#include <cuda_runtime.h>
#include "common.h"

template <typename T>
void load_bin(const std::string& path, std::vector<T>& host_buffer) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f.is_open()) {
        std::cerr << "Error: Could not open " << path << std::endl;
        exit(1);
    }
    std::streamsize size = f.tellg();
    f.seekg(0, std::ios::beg);

    if (size % sizeof(T) != 0) {
        std::cerr << "Error: File size not aligned for type " << path << std::endl;
        exit(1);
    }

    host_buffer.resize(size / sizeof(T));
    if (!f.read(reinterpret_cast<char*>(host_buffer.data()), size)) {
        std::cerr << "Error: Failed to read " << path << std::endl;
        exit(1);
    }
    // std::cout << "Loaded " << path << " (" << host_buffer.size() << " elements)" << std::endl;
}

// Helper to push to GPU
template <typename T>
T* to_device(const std::vector<T>& host_vec, size_t start = 0, size_t count = 0) {
    if (count == 0) {
        count = host_vec.size() - start;
    }

    T* d_ptr;
    CHECK_CUDA(cudaMalloc(&d_ptr, count * sizeof(T)));
    CHECK_CUDA(cudaMemcpy(d_ptr, host_vec.data() + start, count * sizeof(T), cudaMemcpyHostToDevice));
    return d_ptr;
}