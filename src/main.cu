#include <iostream>
#include <vector>
#include <cmath>
#include <cuda_runtime.h>
#include <mpi.h>

#include "common.h"
#include "utils_io.h"
#include "kernels/gate.cuh"
#include "kernels/verification.cuh"
#include "kernels/shared_expert.cuh"
#include "kernels/flash_dmoe.cuh"
#include "kernels/sum_result.cuh"
#include <nvshmem.h>
#include <nvshmemx.h>
#include <nccl.h> // Added NCCL header


bool compare_output(const std::vector<float>& output, const std::vector<float>& reference, bool verbose = true) {
    if (output.size() != reference.size()) {
        std::cerr << "Output and reference sizes do not match!" << std::endl;
        return false;
    }

    int mismatches = 0;
    int total = output.size();

    float tolerance = 1e-4;

    float max_err = 0.0f;
    for (size_t i = 0; i < output.size(); ++i) {
        float error = std::abs(output[i] - reference[i]);
        if (error > max_err) {
            max_err = error;
        }
        if (error > tolerance && verbose) {
            mismatches++;
            if (mismatches <= 10)
                printf("Mismatch at index %zu: Output = %f, Reference = %f, Error = %f\n", i, output[i], reference[i], error);
        }
        if (i < 5 && verbose)
            printf("Ref: %f | Mine: %f\n", reference[i], output[i]);


    }

    if (max_err < tolerance) {
        std::cout << "SUCCESS! Max Error: " << max_err << "; Mismatched: " << mismatches << "; Total:" << total << std::endl;
    }
    else {
        std::cout << "FAILURE. Max Error: " << max_err << "; Mismatched: " << mismatches << "; Total:" << total << std::endl;
    }
    return max_err < tolerance; // Tolerance
}

//N_DEVICES 4
int main(int argc, char** argv) {
    // 1. MPI Init
    MPI_Init(&argc, &argv);
    int rank, size, ndevices; // MPI Rank and Size; rank = PE in NVSHMEM terms; size = n_pes
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    CHECK_CUDA(cudaGetDeviceCount(&ndevices));

    //printf("rank = %d ;size =  %d\n", rank, size);
    // 2. Select Device (Crucial before NVSHMEM init)
    // Map Rank -> GPU. On Modal with H100s, usually visible devices match rank or are masked.
    // If you have 4 GPUs visible to all processes:
    int local_rank = rank % ndevices;
    CHECK_CUDA(cudaSetDevice(local_rank));

    // 3. Standard NVSHMEM Init with MPI
    nvshmemx_init_attr_t attr;

    // Pass the MPI Communicator explicitly
    // This tells NVSHMEM to use MPI for bootstrapping the connection
    MPI_Comm comm = MPI_COMM_WORLD;
    attr.mpi_comm = &comm;

    // specific init call for MPI support
    nvshmemx_init_attr(NVSHMEMX_INIT_WITH_MPI_COMM, &attr);

    // --- NCCL INITIALIZATION ---
    ncclUniqueId id;
    ncclComm_t nccl_comm;
    if (rank == 0) ncclGetUniqueId(&id);
    MPI_Bcast(&id, sizeof(id), MPI_BYTE, 0, MPI_COMM_WORLD);
    ncclCommInitRank(&nccl_comm, size, id, rank);

    int my_pe = nvshmem_my_pe();
    int n_pes = nvshmem_n_pes();

    if (rank == 0) {
        printf("NVSHMEM Initialized successfully.\n");
        printf("My PE: %d / %d\n", my_pe, n_pes);
    }
    // 4. Load Configuration & Data
    DeepSeekConfig config;
    config.hidden_size = HIDDEN_SIZE;
    // config.intermediate_size = 8; using auto-detect below
    // config.moe_intermediate_size = 6; using auto-detect below
    // config.n_routed_experts = 4;
    // config.n_shared_experts = 2;

    // Not implemented group routing this version
    // config.n_group = 1;
    // config.topk_group = 1;
    // config.top_k = 2; // number of experts selected per token

    std::string d = "./data_bin/";
    std::vector<float> h_input, h_output_ref, h_router_w;
    load_bin(d + "test_3_input.bin", h_input);
    load_bin(d + "test_3_output.bin", h_output_ref);
    load_bin(d + "router_weight.bin", h_router_w);

    std::vector<float> h_s_gate, h_s_up, h_s_down;
    load_bin(d + "shared_gate.bin", h_s_gate);
    load_bin(d + "shared_up.bin", h_s_up);
    load_bin(d + "shared_down.bin", h_s_down);

    config.intermediate_size = h_s_gate.size() / config.hidden_size; // 8 from config file, buts it seems not always correct
    config.moe_intermediate_size = h_s_gate.size() / (config.hidden_size * config.n_shared_experts);
    if (rank == 0) {
        printf("Auto-detected Shared/Routed Intermediate Size: %d; %d\n", config.intermediate_size, config.moe_intermediate_size);
    }

    std::vector<float> h_r_gate, h_r_up, h_r_down;
    load_bin(d + "routed_gate_stacked.bin", h_r_gate);
    load_bin(d + "routed_up_stacked.bin", h_r_up);
    load_bin(d + "routed_down_stacked.bin", h_r_down);

    if (rank == 0) {
        std::cout << "Loaded Weights Sizes:" << std::endl;
        std::cout << "Shared Gate: " << h_s_gate.size() << std::endl;
        std::cout << "Shared Up: " << h_s_up.size() << std::endl;
        std::cout << "Shared Down: " << h_s_down.size() << std::endl;
        std::cout << "Routed Gate: " << h_r_gate.size() << std::endl;
    }

    // 1. Calculate Local Slice
    int total_tokens = h_input.size() / config.hidden_size;
    int tokens_per_rank = total_tokens / n_pes; // Assuming perfect divisibility
    if (rank == 0) printf("Total Tokens: %d | Tokens per Rank: %d\n", total_tokens, tokens_per_rank);

    if (total_tokens % n_pes != 0) {
        if (rank == 0) printf("Error: Total tokens (%d) not divisible by number of ranks (%d).\n", total_tokens, n_pes);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    int start_token = rank * tokens_per_rank;
    size_t start_idx = start_token * config.hidden_size;

    // 3. Send ONLY local slice to GPU
    float* d_input = to_device(h_input, start_idx, tokens_per_rank * config.hidden_size);

    // 4. Update n_tokens for the kernel
    int n_tokens = tokens_per_rank;

    // 5. GPU Memory Allocation (Local)
    float* d_router_w = to_device(h_router_w);
    float* d_final_out;
    size_t output_size = n_tokens * config.hidden_size; // equal to input size

    CHECK_CUDA(cudaMalloc(&d_final_out, output_size * sizeof(float)));

    int* d_dest_ids;
    CHECK_CUDA(cudaMalloc(&d_dest_ids, n_tokens * config.top_k * sizeof(int)));
    float* d_dest_w;
    CHECK_CUDA(cudaMalloc(&d_dest_w, n_tokens * config.top_k * sizeof(float)));

    // Launch Gating

    if (rank == 0) printf("Launching Gating Kernel...\n");
    launch_gating(d_input, d_router_w, d_dest_ids, d_dest_w, config, n_tokens);
    CHECK_CUDA(cudaDeviceSynchronize());

    // 6. Allocate Shared Expert Weights (Local) - Shared is usually replicated
    float* d_sg = to_device(h_s_gate);
    float* d_su = to_device(h_s_up);
    float* d_sd = to_device(h_s_down);


    // Calculate which experts this Rank owns
    int experts_per_rank = config.n_routed_experts / n_pes;
    int my_start_expert = rank * experts_per_rank;

    // Calculate offsets in the flattened weight array
    // Stride = Hidden * Interm
    size_t layer_stride = config.hidden_size * config.moe_intermediate_size;

    size_t weight_start_idx = my_start_expert * layer_stride;
    size_t weight_count = experts_per_rank * layer_stride;

    // Only copy the slice of experts this rank owns
    float* d_rg = to_device(h_r_gate, weight_start_idx, weight_count);
    float* d_ru = to_device(h_r_up, weight_start_idx, weight_count);
    float* d_rd = to_device(h_r_down, weight_start_idx, weight_count);

    // if (rank == 0) printf("Starting running verification kernel...\n");
    // CHECK_CUDA(cudaMalloc(&d_veri_out, output_size * sizeof(float)));
    // CHECK_CUDA(cudaMemset(d_veri_out, 0, output_size * sizeof(float)));
    // verification_compute_kernel << <1, 128 >> > (
    //     d_input,
    //     d_sg, d_su, d_sd,
    //     d_rg, d_ru, d_rd,
    //     d_dest_ids,
    //     d_dest_w,
    //     d_veri_out,
    //     config,
    //     n_tokens
    //     );
    // CHECK_CUDA(cudaDeviceSynchronize());
    // std::vector<float> h_veri_out(output_size);
    // CHECK_CUDA(cudaMemcpy(h_veri_out.data(), d_veri_out, output_size * sizeof(float), cudaMemcpyDeviceToHost));
    // if (rank == 0) compare_output(h_veri_out, h_output_ref);


    if (rank == 0) printf("Starting Compute Pipeline...\n");
    // A. Clear Output Buffer
    // We start fresh. The Shared Expert will write the first values.
    CHECK_CUDA(cudaMemset(d_final_out, 0, output_size * sizeof(float)));


    // B. Compute Shared Experts (Local)
    // Shared weights are already loaded in d_s_gate, d_s_up, d_s_down
    int shared_interm = config.intermediate_size; // 12 in toy case

    // CHANGE: Calculate Grid Size to cover all tokens
    int block_size = 128;
    int grid_size = (n_tokens + block_size - 1) / block_size;

    compute_shared_expert_kernel << <grid_size, block_size >> > (
        d_input,
        d_final_out,
        d_sg, d_su, d_sd,
        n_tokens,
        config.hidden_size,
        shared_interm
        );
    CHECK_CUDA(cudaDeviceSynchronize());
    if (rank == 0) printf("Shared Experts Computed.\n");

    // 6. Allocate Routed Expert Weights (Local)
    // 4. Allocate Distributed Buffers (Symmetric Heap)
    // We allocate space for Packets, not floats.
    // Packet Size = 32 bytes.
    size_t max_packets = n_tokens * config.top_k;
    size_t total_buf_bytes = n_pes * max_packets * sizeof(TokenPacket); // <--- Note the type!

    // We cast to float* just to hold the pointer, but we must allocate BYTES correctly.
    float* d_sym_buf = (float*)nvshmem_malloc(total_buf_bytes);

    // C. Allocate the Sync Flags (Visible to all GPUs)
    // We need 1 flag slot per Rank (so Rank i can signal us at index i)
    uint64_t* d_sym_flags = (uint64_t*)nvshmem_malloc(n_pes * sizeof(uint64_t));

    // D. Error Check
    if (d_sym_buf == nullptr || d_sym_flags == nullptr) {
        printf("[Rank %d] NVSHMEM allocation failed!\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    // E. Initialize (Crucial!)
    // Zero out flags so we don't accidentally trigger "Wait" conditions early.
    CHECK_CUDA(cudaMemset(d_sym_buf, 0, total_buf_bytes));
    CHECK_CUDA(cudaMemset(d_sym_flags, 0, n_pes * sizeof(uint64_t)));

    // F. Barrier (CRITICAL)
    // We MUST wait here to ensure ALL Ranks have allocated their memory 
    // before any kernel tries to write to them.
    nvshmem_barrier_all();

    if (rank == 0) printf("Symmetric Buffers Allocated: %lu bytes\n", total_buf_bytes);
    // Calculate Pointers for MY Rank's Expert
    // Weights are stacked [N_Experts, ...]. 

    // if N_Experts=4 and N_Ranks=4, Rank 0 gets Expert 0, Rank 1 gets Expert 1.

    // Stride for Gate/Up: [Interm, Hidden] = 6 * 4 = 24 floats
    // Stride for Down:    [Hidden, Interm] = 4 * 6 = 24 floats

    // size_t layer_stride = config.moe_intermediate_size * config.hidden_size;
    // float* my_w_gate = d_rg + (my_pe * layer_stride);
    // float* my_w_up = d_ru + (my_pe * layer_stride);
    // float* my_w_down = d_rd + (my_pe * layer_stride);

    size_t return_elems = n_tokens * config.top_k;
    size_t return_bytes = n_pes * return_elems * sizeof(ReturnPacket); // Technically just local needs 'return_elems', but symmetric heap is easiest.
    ReturnPacket* d_return_buf = (ReturnPacket*)nvshmem_malloc(return_bytes); // Oversized safe
    cudaMemset(d_return_buf, 0, return_bytes);
    nvshmem_barrier_all();



    if (rank == 0) printf("Launching FlashDMoE Kernel...\n");
    // 1. Calculate Distribution
    // Ensure divisibility for simplicity (or handle remainder logic)
    if (config.n_routed_experts % n_pes != 0) {
        if (rank == 0) printf("Error: Experts must be divisible by Ranks for this simple implementation.\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    // We don't need to calculate "my_w_gate" offset here anymore, 
    // because the kernel will calculate it dynamically based on expert_id.
    // Just pass the base pointers to the device memory holding all weights.
    // (Assuming d_rg contains ALL routed weights, which is true in this test harness)

    if (rank == 0) printf("Launching FlashDMoE Kernel...\n");
    flash_dmoe_kernel << <1, 128 >> > (
        d_input,
        d_dest_ids,
        d_dest_w,

        d_rg,
        d_ru,
        d_rd,

        (TokenPacket*)d_sym_buf,
        d_return_buf,
        d_sym_flags,
        config,
        n_tokens,
        my_pe,
        n_pes
        );

    CHECK_CUDA(cudaDeviceSynchronize());
    nvshmem_barrier_all();
    if (rank == 0) printf("FlashDMoE Finished.\n");


    // Final Summation Locally
    // CHANGE: Use the same grid_size here
    sum_results << <grid_size, block_size >> > (d_final_out, d_return_buf, n_tokens, config.top_k, config.hidden_size);// filepath: /Users/tengfeiye/Documents/GitHub/neu-hpc-for-ai/week_09/03_test/src/main.cu
    CHECK_CUDA(cudaDeviceSynchronize());

    // --- NCCL AGGREGATION ---
    // Allocate global buffer to hold results from ALL ranks
    float* d_global_out;
    size_t global_output_size = total_tokens * config.hidden_size;
    CHECK_CUDA(cudaMalloc(&d_global_out, global_output_size * sizeof(float)));

    // Gather all local results into the global buffer
    // d_final_out (local) -> d_global_out (global)
    // Note: ncclAllGather receives count is the count *per rank*
    ncclAllGather(d_final_out, d_global_out, output_size, ncclFloat, nccl_comm, 0);
    CHECK_CUDA(cudaDeviceSynchronize());

    // Compare on Rank 0
    if (rank == 0) {
        std::vector<float> h_global_out(global_output_size);
        CHECK_CUDA(cudaMemcpy(h_global_out.data(), d_global_out, global_output_size * sizeof(float), cudaMemcpyDeviceToHost));
        printf("Verifying Aggregated Results...\n");
        compare_output(h_global_out, h_output_ref);
    }

    // Cleanup
    nvshmem_finalize();
    MPI_Finalize();
    return 0;
}