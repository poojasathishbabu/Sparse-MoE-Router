import torch
import torch.nn as nn
import torch.nn.functional as F

class Top2GatingRouter(nn.Module):
    """
    Differentiable Top-2 Gating Router with an active Load-Balancing Penalty.
    Ensures optimal token distribution across multi-expert arrays, preventing
    expert collapse and maintaining uniform hardware resource tracking.
    """
    def __init__(self, d_model: int, num_experts: int, lambda_balance: float = 0.1):
        super().__init__()
        self.num_experts = num_experts
        self.lambda_balance = lambda_balance
        self.gate_linear = nn.Linear(d_model, num_experts, bias=False)

    def forward(self, x: torch.Tensor) -> tuple:
        """
        x shape: [Batch_Size * Sequence_Length, d_model]
        Returns: Top-2 expert indices, routing weights, and the calculated load-balancing loss.
        """
        N, D = x.size()
        
        # Step 1: Compute raw routing logits and softmax probability paths
        raw_logits = self.gate_linear(x) # [N, num_experts]
        gate_probs = F.softmax(raw_logits, dim=-1) # [N, num_experts]

        # Step 2: Extract Top-2 expert allocations and scale routing weights
        top2_probs, top2_indices = torch.topk(gate_probs, k=2, dim=-1) # [N, 2]
        
        # Re-normalize Top-2 weights so they sum perfectly to 1.0
        top2_weights = top2_probs / (top2_probs.sum(dim=-1, keepdim=True) + 1e-8)

        # Step 3: Analytical Load-Balancing Penalty Derivation
        # Fraction of tokens dispatched to each expert
        f_vector = gate_probs.mean(dim=0) # [num_experts]
        # Average probability allocated to each expert
        P_vector = gate_probs.mean(dim=0) # [num_experts]
        
        # Balanced loss minimization tracking: L = num_experts * sum(f_i * P_i)
        balancing_loss = self.num_experts * torch.sum(f_vector * P_vector) * self.lambda_balance

        return top2_indices, top2_weights, balancing_loss

class ExpertLayer(nn.Module):
    """Represents a localized expert network containing independent Feed-Forward Blocks."""
    def __init__(self, d_model: int, hidden_dim: int):
        super().__init__()
        self.w1 = nn.Linear(d_model, hidden_dim)
        self.w2 = nn.Linear(hidden_dim, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)))

class SparseMoELayer(nn.Module):
    def __init__(self, d_model: int, num_experts: int, hidden_dim: int):
        super().__init__()
        self.num_experts = num_experts
        self.router = Top2GatingRouter(d_model, num_experts)
        self.experts = nn.ModuleList([ExpertLayer(d_model, hidden_dim) for _ in range(num_experts)])

    def forward(self, x: torch.Tensor) -> tuple:
        # x shape: [Batch, Sequence, d_model]
        B, S, D = x.size()
        flat_x = x.view(-1, D)
        
        top2_indices, top2_weights, balancing_loss = self.router(flat_x)
        
        # Parallel routing output compilation buffer
        output_buffer = torch.zeros_like(flat_x)
        
        # Distribute token weights to assigned expert tracks
        for idx in range(self.num_experts):
            # Locate all token paths assigned to current expert (as top-1 or top-2 choices)
            mask_top1 = (top2_indices[:, 0] == idx)
            mask_top2 = (top2_indices[:, 1] == idx)
            
            if mask_top1.any():
                output_buffer[mask_top1] += top2_weights[mask_top1, 0:1] * self.experts[idx](flat_x[mask_top1])
            if mask_top2.any():
                output_buffer[mask_top2] += top2_weights[mask_top2, 1:2] * self.experts[idx](flat_x[mask_top2])

        return output_buffer.view(B, S, D), balancing_loss
