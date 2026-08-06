import torch
import pytest
from src.moe_engine import Top2GatingRouter

def test_moe_load_balancing_penalty_bounds():
    batch_token_size = 256
    d_model = 32
    num_experts = 4
    
    router = Top2GatingRouter(d_model=d_model, num_experts=num_experts, lambda_balance=0.1)
    
    # Generate high-variance inputs simulating sudden structural token correlations
    extreme_inputs = torch.randn(batch_token_size, d_model) * 15.2
    
    try:
        indices, weights, balancing_loss = router(extreme_inputs)
    except Exception as exc:
        pytest.fail(f"Top-2 MoE Gating optimization loop crashed under stress: {exc}")
        
    assert indices.shape == (batch_token_size, 2)
    assert weights.shape == (batch_token_size, 2)
    assert not torch.isnan(balancing_loss)
    assert not torch.isinf(balancing_loss)
    assert balancing_loss.item() >= 0.0, "Boundary violation: Load penalty cost must be non-negative!"

if __name__ == "__main__":
    test_moe_load_balancing_penalty_bounds()
    print("✅ All automated gating balance assertions passed successfully.")
