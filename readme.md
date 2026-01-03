# DeepSeek Flash-D MoE Kernel

This repository contains a CUDA implementation of the Flash-D Mixture-of-Experts (MoE) kernel inspired by the DeepSeek MOE and FlashD-MOE papers. It focuses on pairing DeepSeek-style grouped top-k routing with an NVSHMEM-enabled dispatch + GEMM fusion so that communication and compute overlap efficiently across multiple GPUs.

## Highlights

-   Shared and routed experts with DeepSeek-style routing and expert parallelism.
-   NVSHMEM powered dispatch fused with expert GEMMs to hide communication latency.
-   Ready-to-run Modal container image that provisions CUDA 12.9, NVSHMEM, NCCL, OpenMPI, and the required toolchain.
-   JSON-to-binary data converter that exports configs, weights, and token batches directly into device-friendly `.bin` files.

## Repository Layout

```
root/
├── data_bin/             # Generated inputs, weights, and config
│   ├── config.json
│   ├── deepseek_v3_moe_testcases.json
│   └── *.bin
├── src/
│   ├── common.h          # Config structs, macros, CUDA error helpers
│   ├── config.h          # User-facing constants and tuning knobs
│   ├── utils_io.h        # Host/device loaders for binary blobs
│   ├── main.cu           # MPI + NVSHMEM bootstrap and kernel launch
│   └── kernels/
│       ├── gate.cuh      # DeepSeek grouped top-k router
│       ├── flash_dmoe.cuh# Fused NVSHMEM dispatch + GEMM implementation
│       ├── shared_expert.cuh
│       ├── sum_result.cuh
│       └── verification.cuh
├── convert_data.py       # JSON → binary exporter used before every run
├── run.sh                # Convenience script: export data + launch Modal
├── runner.py             # Modal app definition (image build + mpirun)
└── README.md             # This file
```

## Requirements

-   Python 3.10+ with `pip`.
-   Modal account plus the Modal CLI (`pip install modal` and `python3 -m modal setup`).
-   Access to H100 GPUs via Modal (the provided app requests four GPUs). Running locally requires the same CUDA/NVSHMEM stack that `runner.py` provisions.

## Quick Start

1. Install Modal:
    ```bash
    pip install modal
    python3 -m modal setup
    ```
2. Review or replace `data_bin/deepseek_v3_moe_testcases.json` with your configuration, weights, and test cases (see below).
3. Launch the full flow:
    ```bash
    ./run.sh
    ```
    The script performs data export via `convert_data.py`, then calls `modal run runner.py --code-path ./src/main.cu` to build and run the CUDA binary inside the Modal environment.

## Data Preparation

-   `convert_data.py` expects a JSON blob with `config`, `weights`, and `tests` entries. The default sample lives at `data_bin/deepseek_v3_moe_testcases.json`.
-   The script writes:
    -   `data_bin/config.json` for runtime parameters (adds default `n_group` and `topk_group` if missing).
    -   Shared and routed expert weights (flattened and stacked) as `.bin` files.
    -   Per-test input/output tensors reshaped to `(tokens, hidden_size)`.
-   Make sure your JSON uses float-compatible lists; everything is converted to `float32` before landing on disk.

## Modal Execution Flow

1. `run.sh` triggers the data export and invokes `modal run`.
2. `runner.py` builds a container image by:
    - Starting from `nvidia/cuda:12.9.0-devel-ubuntu24.04` with Python 3.11.
    - Installing OpenMPI, NCCL, HWLOC, and NVSHMEM 3.4.5 (compiled with GPU direct disabled for container simplicity).
    - Copying this repository into `/root` inside the container.
3. At runtime Modal provisions `H100:4`. The function compiles `src/main.cu` with NVCC + MPI, links NVSHMEM/NCCL, and finally runs `mpirun -np 4 ./output`.

### Customizing the Run

-   To change how many GPUs are requested, update `NDEVICES` in `runner.py` and adjust any topology assumptions in `src/config.h`.
-   Additional host headers or utility code can be mounted by editing the `image.add_local_dir` call.
-   If you need to pass extra compile definitions, extend `compile_cmd` in `runner.py` (for example, to toggle verification or timing modes).

## References

-   DeepSeek MOE: https://arxiv.org/abs/2401.06066
-   FlashD-MOE: https://arxiv.org/abs/2506.04667v3

Feel free to open an issue or PR if you extend the kernels, add new routing schemes, or port the workflow to a different orchestration backend.
