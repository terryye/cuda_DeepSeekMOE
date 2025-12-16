#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include "../common.h"

// -------------------------------------------------------------------------
// Shared Expert Kernel (Dense MLP)
// -------------------------------------------------------------------------
__global__ void compute_shared_expert_kernel(
    const float* __restrict__ input_tokens,
    float* __restrict__ output_accum,
    const float* __restrict__ shared_gate,
    const float* __restrict__ shared_up,
    const float* __restrict__ shared_down,
    int n_tokens,
    int hidden,
    int interm // Shared Intermediate Size (Total)
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_tokens) return;

    // Pointers for this token
    const float* my_input = input_tokens + tid * hidden;
    float* my_output = output_accum + tid * hidden;

    // 1. Gate & Up (GEMV)
    for (int i = 0; i < interm; ++i) {
        float g_val = 0.0f;
        float u_val = 0.0f;

        for (int h = 0; h < hidden; ++h) {
            g_val += my_input[h] * shared_gate[i * hidden + h];
            u_val += my_input[h] * shared_up[i * hidden + h];
        }

        float act = silu(g_val) * u_val;

        // 2. Down (Accumulate directly to Output)
        for (int h = 0; h < hidden; ++h) {
            // Shared expert is the FIRST to write, but to be safe vs residual,
            // we use atomicAdd or standard add if we zeroed buffer.
            // Since we cleared buffer in main, this is safe.
            atomicAdd(&my_output[h], act * shared_down[h * interm + i]);
        }
    }
}