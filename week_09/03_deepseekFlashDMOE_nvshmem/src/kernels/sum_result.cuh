#include "flash_dmoe.cuh"
// Tiny kernel to sum the return buffer into final output
__global__ void sum_results(
    float* final_out,
    ReturnPacket* return_buf,
    int n_tokens,
    int top_k,
    int hidden
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_tokens) return;

    for (int h = 0; h < hidden; ++h) {
        float sum = 0.0f;
        // Sum up the K partial results returned by experts
        for (int k = 0; k < top_k; ++k) {
            sum += return_buf[idx * top_k + k].data[h];
        }
        // Add to existing shared expert result
        final_out[idx * hidden + h] += sum;
    }
}