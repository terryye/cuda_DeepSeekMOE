#pragma once

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h> 
#include "config.h"

// --- Configuration ---
struct DeepSeekConfig {
    int hidden_size = HIDDEN_SIZE; //hidden size must be constant for kernel optimization
    int intermediate_size;      // Shared Interm (Total)
    int moe_intermediate_size;  // Routed Interm (Per Expert)
    int n_routed_experts = ROUTED_EXPERTS;
    int n_shared_experts = SHARED_EXPERTS;
    // int n_group;
    // int topk_group;
    int top_k = TOP_K;
};

// --- Macros ---
#define CHECK_CUDA(call) { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        printf("CUDA Error: %s at line %d\n", cudaGetErrorString(err), __LINE__); \
        exit(1); \
    } \
}

#ifndef MAX
#define MAX(a,b) ((a) > (b) ? (a) : (b))
#endif

// --- Math Helpers (ADD THESE) ---
#ifdef __CUDACC__
__device__ __forceinline__ float silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}
#endif