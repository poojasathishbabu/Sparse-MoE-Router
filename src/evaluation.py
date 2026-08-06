import torch
from moe_engine import SparseMoELayer

def simulate_moe_token_routing():
    print("=====================================================================")
    print("🚀 INITIALIZING SPARSE MIXTURE-OF-EXPERTS (MoE) TOKEN ROUTER SUITE")
    print("=====================================================================\n")
    torch.manual_seed(2026)
    
    # Simulate a transformer context batch: [Batch=4, Sequence=16, d_model=64]
    B, S, D = 4, 16, 64
    input_tokens = torch.randn(B, S, D)
    
    # Instantiate the Sparse MoE core with 8 independent execution experts
    moe_block = SparseMoELayer(d_model=D, num_experts=8, hidden_dim=128)
    
    print("[Executing Forward Pass] Dispatching Tokens across Expert Subspaces...")
    output_states, aux_balancing_loss = moe_block(input_tokens)
    
    print(f"✔️ Token Gating Complete.")
    print(f"✔️ Restored Sequence Transformation Layer Shape: {output_states.shape}")
    print(f"✔️ Computed Load-Balancing Penalty Cost: {aux_balancing_loss.item():.6f}")
    print("\n=====================================================================")
    print("🏁 ALL SPARSE EXPERT ROUTING EVALUATIONS COMPLETED SUCCESSFULLY.")
    print("=====================================================================")

if __name__ == "__main__":
    simulate_moe_token_routing()
