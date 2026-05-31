import torch
import torch.nn.functional as F

class VICRegLoss(torch.nn.Module):
    def __init__(self, inv_weight=10.0, var_weight=10.0, cov_weight=1.0, gamma=1.0, eps=1e-4):
        super().__init__()
        self.inv_weight = inv_weight
        self.var_weight = var_weight
        self.cov_weight = cov_weight
        self.gamma = gamma
        self.eps = eps

    def forward(self, x, y):
        # x: predicted latent [batch, ..., latent_dim]
        # y: target latent [batch, ..., latent_dim]
        
        # Flatten batch and spatial/temporal dims for variance/covariance
        # We want to regularize the embeddings across the entire batch
        x_flat = x.reshape(-1, x.size(-1))
        y_flat = y.reshape(-1, y.size(-1))
        
        # 1. Invariance Loss (MSE)
        # Prediction should match target
        inv_loss = F.mse_loss(x, y)
        
        # 2. Variance Loss (Hinge loss on std dev)
        # Prevents all embeddings from collapsing to the same point
        std_x = torch.sqrt(x_flat.var(dim=0) + self.eps)
        std_y = torch.sqrt(y_flat.var(dim=0) + self.eps)
        var_loss = torch.mean(F.relu(self.gamma - std_x)) + torch.mean(F.relu(self.gamma - std_y))
        
        # 3. Covariance Loss (Decorrelation)
        # Prevents different dimensions from capturing the same information
        cov_x = self.covariance_matrix(x_flat)
        cov_y = self.covariance_matrix(y_flat)
        cov_loss = self.off_diagonal(cov_x).pow_(2).sum().div(x.size(-1)) + \
                   self.off_diagonal(cov_y).pow_(2).sum().div(y.size(-1))
        
        total_loss = (self.inv_weight * inv_loss + 
                      self.var_weight * var_loss + 
                      self.cov_weight * cov_loss)
        
        return total_loss, {
            "inv": inv_loss.item(),
            "var": var_loss.item(),
            "cov": cov_loss.item()
        }

    def covariance_matrix(self, x):
        x = x - x.mean(dim=0)
        return (x.T @ x) / (x.size(0) - 1)

    def off_diagonal(self, x):
        n, m = x.shape
        assert n == m
        return x.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()

