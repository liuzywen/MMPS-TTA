import torch.nn as nn
import torch
class FiLMMapper(nn.Module):
    def __init__(self, prompt_dim=32, patch_feat_dim=64, target_channels=256, low_rank=32):
        """
        prompt_dim: dimension of prompt latent (value returned by memory)
        patch_feat_dim: dimension of patch visual embedding
        target_channels: number of channels in target feature map (C)
        low_rank: r for low-rank projection (U: C x r)
        """
        super(FiLMMapper, self).__init__()
        self.prompt_dim = prompt_dim
        self.patch_feat_dim = patch_feat_dim
        self.target_channels = target_channels
        self.low_rank = low_rank

        # small network to combine (prompt + patch pooling) -> latent z (r)
        self.mlp = nn.Sequential(
            # nn.Linear(prompt_dim + patch_feat_dim, 128),
            nn.Linear(patch_feat_dim, 128),
            nn.ReLU(),
            nn.Linear(128, low_rank),
            nn.ReLU()
        )
        # low-rank projection matrices for gamma and beta
        # We'll produce gamma = U_gamma @ z  , beta = U_beta @ z
        self.U_gamma = nn.Parameter(torch.randn(target_channels, low_rank) * 1e-3)
        self.U_beta  = nn.Parameter(torch.randn(target_channels, low_rank) * 1e-3)

        # optional small scale clamp
        self.scale = 0.2  # final gamma will be tanh(...) * scale

    def forward(self, patch_pool):
        """
        prompt_latent: tensor [B_topk, prompt_dim]
        patch_pool: tensor [B_topk, patch_feat_dim] (pooled patch features for corresponding patches)
        returns:
            gamma: [B_topk, C]
            beta:  [B_topk, C]
        """
        # x = torch.cat([prompt_latent, patch_pool], dim=-1)  # [Bk, prompt_dim + patch_feat_dim]
        z = self.mlp(patch_pool)  # [Bk, r]
        # project
        gamma = torch.matmul(z, self.U_gamma.t())  # [Bk, C]
        beta  = torch.matmul(z, self.U_beta.t())   # [Bk, C]
        # clamp / scale
        gamma = torch.tanh(gamma) * self.scale
        beta  = torch.tanh(beta) * self.scale
        # gamma = torch.tanh(gamma)
        # beta = torch.tanh(beta)
        return gamma, beta