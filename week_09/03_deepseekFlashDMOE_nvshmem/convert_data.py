import json
import numpy as np
import os

with open("data_bin/deepseek_v3_moe_testcases.json", "r") as f:
    data = json.load(f)

config = data['config']
# Add missing group params if they aren't in your JSON (Assuming standard DeepSeek V3 defaults for small scale)
if 'n_group' not in config:
    config['n_group'] = 1  # Fallback for the toy case
if 'topk_group' not in config:
    config['topk_group'] = 1

print(f"Exporting Config: {config}")

# 1. Save Config as a simple header-like text or binary
# For C++ simplicity, let's just hardcode these or read a simple struct. 
# We will save a config.txt for manual verification.
with open("data_bin/config.json", "w") as f:
    json.dump(config, f)

# 2. Save Weights
weights = data['weights']
def save_bin(name, array):
    # Ensure float32 for simplicity in CUDA
    arr_f32 = np.array(array, dtype=np.float32)
    path = os.path.join("data_bin", f"{name}.bin")
    arr_f32.tofile(path)
    print(f"Saved {name}: shape {arr_f32.shape}")

# Shared Experts
save_bin("shared_gate", weights["shared_experts.gate_proj.weight"])
save_bin("shared_up", weights["shared_experts.up_proj.weight"])
save_bin("shared_down", weights["shared_experts.down_proj.weight"])

# Router
save_bin("router_weight", weights["gate.weight"])

# Routed Experts (Flatten them into [N_EXPERTS, HIDDEN, ...])
# We assume experts are named "experts.0...", "experts.1..."
n_routed = config['n_routed_experts']
for layer in ['gate', 'up', 'down']:
    # Stack all experts for this layer type
    # Example: experts.0.gate_proj.weight
    all_experts = []
    for i in range(n_routed):
        w_name = f"experts.{i}.{layer}_proj.weight"
        all_experts.append(np.array(weights[w_name], dtype=np.float32))
    
    # Shape: [N_EXPERTS, DIM_OUT, DIM_IN]
    stacked = np.stack(all_experts)
    save_bin(f"routed_{layer}_stacked", stacked)

# 3. Save Test Inputs/Outputs individually
tests = data['tests']
for i, t in enumerate(tests):
    # Inputs
    inp = np.array(t['input'], dtype=np.float32)
    # Flatten to (Total_Tokens, Hidden_Size) for CUDA convenience
    inp_flat = inp.reshape(-1, config['hidden_size'])
    save_bin(f"test_{i}_input", inp_flat)
    
    # Outputs
    out = np.array(t['output'], dtype=np.float32)
    out_flat = out.reshape(-1, config['hidden_size'])
    save_bin(f"test_{i}_output", out_flat)

    print(f"Saved Test {i}: Tokens={inp_flat.shape[0]}, Hidden={inp_flat.shape[1]}")