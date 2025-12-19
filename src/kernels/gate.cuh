#pragma once
#include "../common.h"
#include <cuda_runtime.h>
#include <math.h>

#define MAX_EXPERTS 64

// --------------------------------------------------------------------------
// Kernel: Standard Top-K Router (Softmax Variant)
// --------------------------------------------------------------------------
__global__ void deepseek_gate_kernel(
    const float *__restrict__ tokens,         // [n_tokens, hidden_size]
    const float *__restrict__ router_weights, // [n_experts, hidden_size]
    int *__restrict__ dest_indices,           // [n_tokens, top_k]
    float *__restrict__ dest_weights,         // [n_tokens, top_k]
    DeepSeekConfig config,
    int n_tokens)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_tokens)
        return;

    const float *my_token = tokens + tid * config.hidden_size;
    int *my_dest_ids = dest_indices + tid * config.top_k;
    float *my_dest_weights = dest_weights + tid * config.top_k;

    // ---------------------------------------------------------
    // 1. Compute Raw Logits (No Sigmoid)
    // ---------------------------------------------------------
    struct Candidate
    {
        int id;
        float logit;
    };
    Candidate candidates[MAX_EXPERTS];

    for (int expertId = 0; expertId < config.n_routed_experts; ++expertId)
    {
        float dot = 0.0f;
        // Dot Product is used to measure similarity or relevance between the input token and a specific expert.
        for (int h = 0; h < config.hidden_size; ++h)
        {
            dot += my_token[h] * router_weights[expertId * config.hidden_size + h];
        }
        candidates[expertId].id = expertId;
        candidates[expertId].logit = dot; // Keep raw logit for Softmax
    }

    // ---------------------------------------------------------
    // 2. Select Top-K based on Logits， Bubble Sort(for simplicity)
    // ---------------------------------------------------------
    for (int i = 0; i < config.top_k; ++i)
    {
        for (int j = i + 1; j < config.n_routed_experts; ++j)
        {
            if (candidates[j].logit > candidates[i].logit)
            {
                Candidate tmp = candidates[i];
                candidates[i] = candidates[j];
                candidates[j] = tmp;
            }
        }
    }

    // ---------------------------------------------------------
    // 3. Compute Softmax on Top-K:  Safe Softmax = exp(x - max) / sum(exp(x - max))
    // ---------------------------------------------------------
    float max_val = candidates[0].logit; // already sorted.

    float sum_exp = 1e-9f; // small epsilon to avoid division by zero
    for (int i = 0; i < config.top_k; ++i)
    {
        float ex = expf(candidates[i].logit - max_val);
        candidates[i].logit = ex; // Reuse .logit to store exp value
        sum_exp += ex;
    }

    // ---------------------------------------------------------
    // 4. Normalize & Write Output
    // ---------------------------------------------------------
    for (int i = 0; i < config.top_k; ++i)
    {
        my_dest_ids[i] = candidates[i].id;
        my_dest_weights[i] = candidates[i].logit / sum_exp; // Portional Weight
    }
}

// Host Wrapper
void launch_gating(
    const float *tokens,
    const float *weights,
    int *dest_ids,
    float *dest_weights,
    DeepSeekConfig config,
    int n_tokens,
    cudaStream_t stream = 0)
{
    int threads = 128;
    int blocks = (n_tokens + threads - 1) / threads;

    deepseek_gate_kernel<<<blocks, threads, 0, stream>>>(
        tokens, weights, dest_ids, dest_weights, config, n_tokens);
    CHECK_CUDA(cudaGetLastError());
}