#pragma once
#include "../common.h"
#include <cuda_runtime.h>
#include <math.h>

// --- Verification Kernel ---
__global__ void verification_compute_kernel(
    const float *inputs,
    const float *shared_gate, const float *shared_up, const float *shared_down,
    const float *routed_gate, const float *routed_up, const float *routed_down,
    const int *dest_ids, const float *dest_weights,
    float *final_output,
    DeepSeekConfig cfg,
    int n_tokens)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_tokens)
        return;

    // 1. Shared Expert Pass
    //act = silu(gate_val) * up_val. 
    // The SiLU activation ensures the gate values are in (0, ∞), allowing selective amplification or suppression of features before the down projection. This improves expressiveness and performance compared to ungated FFNs, 
    float shared_out[64]={0.0f}; // max hidden

    // Total shared width is moe_intermediate_size * n_shared_experts
    // (e.g., 6 * 4 = 12).
    int total_shared_interm = cfg.moe_intermediate_size * cfg.n_shared_experts;
    //total_shared_interm =[ .*.... , ...... , ......, ...... ] (size = 24)

    // Inputs: [Batch, Hidden] Batch = n_tokens (i)
    // Shared Up/Gate: [Hidden, Total_Interm]
    // Shared Down: [Total_Interm, Hidden]
    for (int inter = 0; inter < total_shared_interm; ++inter)
    {
        float gate_val = 0.0f;
        float up_val = 0.0f;
        for (int h = 0; h < cfg.hidden_size; ++h)
        {
            //gate_val += inputs[...] * shared_gate[...];
            //up_val += inputs[...] * shared_up[...];
            gate_val += inputs[i * cfg.hidden_size + h] * shared_gate[inter * cfg.hidden_size + h];
            up_val += inputs[i * cfg.hidden_size + h] * shared_up[inter * cfg.hidden_size + h];
        }
        //
        float act = silu(gate_val) * up_val;

        // Down proj: [Hidden, Total_Interm]
        for (int h = 0; h < cfg.hidden_size; ++h)
        {
            shared_out[h] += act * shared_down[h * total_shared_interm + inter];
        }
    }

    // 2. Routed Experts Pass
    float routed_accum[64] = {0.0f}; // max hidden
    for (int k = 0; k < cfg.top_k; ++k)
    {
        int expert_id = dest_ids[i * cfg.top_k + k];
        float weight = dest_weights[i * cfg.top_k + k];

        int w_stride = cfg.moe_intermediate_size * cfg.hidden_size;
        const float *my_gate = routed_gate + expert_id * w_stride;
        const float *my_up = routed_up + expert_id * w_stride;
        const float *my_down = routed_down + expert_id * (cfg.hidden_size * cfg.moe_intermediate_size);

        for (int inter = 0; inter < cfg.moe_intermediate_size; ++inter)
        {
            float g_val = 0.0f;
            float u_val = 0.0f;
            for (int h = 0; h < cfg.hidden_size; ++h)
            {
                g_val += inputs[i * cfg.hidden_size + h] * my_gate[inter * cfg.hidden_size + h];
                u_val += inputs[i * cfg.hidden_size + h] * my_up[inter * cfg.hidden_size + h];
            }
            float act = silu(g_val) * u_val;

            for (int h = 0; h < cfg.hidden_size; ++h)
            {
                routed_accum[h] += act * my_down[h * cfg.moe_intermediate_size + inter] * weight;
            }
        }
    }

    // 3. Final Sum
    for (int h = 0; h < cfg.hidden_size; ++h)
    {
        final_output[i * cfg.hidden_size + h] = shared_out[h] + routed_accum[h];
    }
}
