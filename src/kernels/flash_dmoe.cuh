#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include "../config.h"

#include <nvshmem.h>
#include <nvshmemx.h>

// -------------------------------------------------------------------------
// 1. Define the Packet
// -------------------------------------------------------------------------
// We need to send the hidden state AND the routing weight.
// a templeate for HIDDEN_SIZE would be better, but for simplicity, we just use HIDDEN_SIZE here.
struct __align__(16) TokenPacket {
    float data[HIDDEN_SIZE];       // Hardcoded for hidden_size=4
    float weight;        // The Softmax probability for this expert
    int src_token_idx;   // Original index (to write result back to correct place)
    int rank_in_topk;    // Was this the 1st or 2nd expert selected? (0..k-1)
    int expert_id;       // <--- REPLACED PADDING with expert_id
    // int padding[1];   // Removed to keep size at 32 bytes
};

struct __align__(16) ReturnPacket {
    float data[HIDDEN_SIZE];       // The computed result
};

// -------------------------------------------------------------------------
// 2. Device Helper: MLP Computation
// -------------------------------------------------------------------------
__device__ __forceinline__ void compute_mlp(
    const float* input_data,
    float routing_weight,
    float* output_accum,
    const float* w_gate,
    const float* w_up,
    const float* w_down,
    int hidden,
    int interm
) {
    // A. Up Projection & Gate Projection (Fused Loop)
    // In production, use Tensor Cores (wmma). Here, simple loop.
    for (int i = 0; i < interm; ++i) {
        float g_val = 0.0f;
        float u_val = 0.0f;

        // Dot Product
        for (int h = 0; h < hidden; ++h) {
            // Layout: [Interm, Hidden]
            g_val += input_data[h] * w_gate[i * hidden + h];
            u_val += input_data[h] * w_up[i * hidden + h];
        }

        // Activation: SiLU(Gate) * Up
        float act = silu(g_val) * u_val;

        // B. Down Projection & Accumulate
        // Layout: [Hidden, Interm]
        for (int h = 0; h < hidden; ++h) {
            float down_weight = w_down[h * interm + i];

            // Result = Activation * DownWeight * RoutingWeight
            // AtomicAdd is needed because multiple experts might write to same token?
            // Actually, in this specific kernel, we are the only one processing *this* specific routed task.
            // BUT: We need to write back to 'output_accum' which is in Global Memory.
            output_accum[h] += act * down_weight * routing_weight;
        }
    }
}

// -------------------------------------------------------------------------
// 3. The Fused Kernel
// -------------------------------------------------------------------------
__global__ void flash_dmoe_kernel(
    const float* __restrict__ local_tokens,
    const int* __restrict__ dest_expert_ids,
    const float* __restrict__ dest_weights,     // <--- Input: Routing Weights

    // Expert Weights (Specific to this Rank)
    const float* __restrict__ all_gate_weights,
    const float* __restrict__ all_up_weights,
    const float* __restrict__ all_down_weights,

    TokenPacket* symmetric_exchange_buf,        // <--- Typed as Packet*
    ReturnPacket* symmetric_return_buf,    // Backward Buffer (Output)
    uint64_t* symmetric_flags,

    DeepSeekConfig config,
    int n_local_tokens,
    int my_pe,
    int n_pes
) {
    // Calculate how many experts are handled per rank
    int experts_per_rank = config.n_routed_experts / n_pes;
    size_t layer_stride = config.moe_intermediate_size * config.hidden_size;

    // we have 4 warps per block (128 threads)
    // 
    int tid = threadIdx.x;
    int lane = tid % 32;
    int warp_id = tid / 32;

    // Capacity: Max packets we can store per peer in the buffer
    size_t slot_cap = n_local_tokens * config.top_k;

    for (int step = 0; step < n_pes; ++step) {
        int tx_target = (my_pe + step) % n_pes;
        int rx_source = (my_pe - step + n_pes) % n_pes;

        // --- PRODUCER WARP (Dispatch) ---
        if (warp_id == 0) {
            // 1. Initialize a shared counter for this warp
            __shared__ int warp_write_count;
            if (lane == 0) warp_write_count = 0;
            __syncwarp(); // Ensure init is visible

            // 2. Parallel Loop (Stride by 32)
            for (int i = lane; i < n_local_tokens * config.top_k; i += 32) {
                int expert_id = dest_expert_ids[i];

                // CHANGE: Block Distribution Mapping
                // Expert 0,1 -> Rank 0; Expert 2,3 -> Rank 1
                int target_rank = expert_id / experts_per_rank;

                if (target_rank == tx_target) {
                    int token_idx = i / config.top_k;
                    int k_idx = i % config.top_k; // 0 or 1

                    TokenPacket pkt;
                    *((float4*)pkt.data) = *((float4*)(local_tokens + token_idx * config.hidden_size));
                    pkt.weight = dest_weights[i];
                    pkt.src_token_idx = token_idx;
                    pkt.rank_in_topk = k_idx; // Track which slot to return to
                    pkt.expert_id = expert_id; // <--- Store ID for the consumer

                    // 4. Atomic Add to get a unique slot in the buffer
                    // This is the key collaboration step!
                    int my_offset = atomicAdd(&warp_write_count, 1);

                    size_t remote_offset = (my_pe * slot_cap) + my_offset;

                    // 5. Put Packet (Each thread writes to a unique offset)
                    nvshmem_putmem_nbi(
                        symmetric_exchange_buf + remote_offset,
                        &pkt,
                        sizeof(TokenPacket),
                        tx_target
                    );
                }
            }

            // 6. Wait for all memory ops to finish locally
            nvshmem_quiet();
            __syncwarp();

            // 7. Only one thread sends the signal
            if (lane == 0) {
                nvshmem_uint64_p(symmetric_flags + my_pe, (uint64_t)(warp_write_count + 1), tx_target);
            }
        }

        // --- CONSUMER WARP (Compute) ---
        if (warp_id > 0) {
            // Wait for signal
            if (lane == 0) {
                nvshmem_uint64_wait_until(
                    symmetric_flags + rx_source,
                    NVSHMEM_CMP_GT, // Greater than 0
                    0
                );
            }
            __syncwarp();

            // Read count
            uint64_t signal_val = ((volatile uint64_t*)symmetric_flags)[rx_source];
            int count = (int)signal_val - 1;

            // Process Packets
            TokenPacket* input_ptr = symmetric_exchange_buf + (rx_source * slot_cap);

            // Grid-Stride Loop over received packets
            for (int i = tid - 32; i < count; i += (blockDim.x - 32)) {
                // Each thread processes one packet? Or cooperative?
                // For this tiny hidden_size=4, one thread per packet is fine.
                // But `compute_mlp` loops internally. Let's do 1 thread = 1 packet.
                // 1. Read Input
                TokenPacket my_pkt = input_ptr[i]; // Load to register

                // Where to write result?
                // We need to write back to the rank that sent it? 
                // WAIT. In "Flash" style, we usually compute and then send back.
                // OR: If we assume "Final Output" is local, we can't write to it yet.
                // We need to accumulate locally?

                // CRITICAL ARCHITECTURE DECISION:
                // Is 'final_output_accum' on the Source GPU or the Expert GPU?
                // Standard MoE: Source sends to Expert -> Expert Computes -> Expert sends result back.

                // SIMPLIFICATION FOR THIS TEST:
                // We will just Compute and Print. Implementing the "Return Trip" (Combine)
                // requires a second NVSHMEM barrier and reverse loop.

                // Let's just run the math to prove we can.
                // 2. Compute
                float result[HIDDEN_SIZE] = { 0 };

                // CHANGE: Select weights based on the specific expert_id in the packet
                // CHANGE: Map Global Expert ID to Local Buffer Index
                int ex_id = my_pkt.expert_id;

                int experts_per_rank = config.n_routed_experts / n_pes;
                int my_start_expert = my_pe * experts_per_rank;

                // If I own experts 2 and 3, and I get a packet for 2:
                // local_index = 2 - 2 = 0.
                int local_expert_idx = ex_id - my_start_expert;

                // Calculate pointer using LOCAL index
                const float* w_gate = all_gate_weights + (local_expert_idx * layer_stride);
                const float* w_up = all_up_weights + (local_expert_idx * layer_stride);
                const float* w_down = all_down_weights + (local_expert_idx * layer_stride);

                compute_mlp(my_pkt.data, my_pkt.weight, result,
                    w_gate, w_up, w_down, config.hidden_size, config.moe_intermediate_size);

                // 3. Write-Back (Reverse Dispatch)
                // We write DIRECTLY to the Source GPU's return buffer.
                // Address: return_buf[ token_idx * top_k + k_idx ]
                ReturnPacket ret_pkt;
                // CHANGE: Use an unrolled loop to handle any HIDDEN_SIZE
                // The compiler will auto-vectorize this into float4 moves if possible.
#pragma unroll
                for (int k = 0; k < HIDDEN_SIZE; ++k) {
                    ret_pkt.data[k] = result[k];
                }
                size_t return_idx = (my_pkt.src_token_idx * config.top_k) + my_pkt.rank_in_topk;

                // One-sided Put back to 'rx_source'
                nvshmem_putmem_nbi(
                    symmetric_return_buf + return_idx,
                    &ret_pkt,
                    sizeof(ReturnPacket),
                    rx_source
                );
            }
        }
        __syncthreads();
    }
}