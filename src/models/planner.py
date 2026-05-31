import torch
import torch.nn as nn

class CEMPlanner:
    def __init__(self, high_level_predictor, config):
        self.predictor = high_level_predictor
        self.config = config
        # SOTA search density
        self.n_samples = 5000
        self.n_top = 100
        self.n_iterations = 10
        self.device = next(high_level_predictor.parameters()).device
        self.action_dim = config['model']['n_entities'] * config['model']['action_dim']
        self.horizon = 25 

    @torch.no_grad()
    def plan(self, z_high, target_z_high):
        """
        z_high: [1, 256] 
        target_z_high: [1, 256] 
        """
        batch_size = z_high.size(0)
        mean = torch.zeros(batch_size, self.horizon, self.action_dim, device=self.device)
        std = torch.ones(batch_size, self.horizon, self.action_dim, device=self.device) * 0.5
        
        for i in range(self.n_iterations):
            actions = mean + std * torch.randn(self.n_samples, self.horizon, self.action_dim, device=self.device)
            z_expanded = z_high.expand(self.n_samples, -1)
            
            # Forward pass through high-level predictor
            preds = self.predictor(z_expanded, actions)
            z_pred = preds[:, -1, :] 
            
            # L2 distance
            dists = torch.norm(z_pred - target_z_high, dim=1) 
            
            # Select top samples
            _, top_indices = torch.topk(dists, self.n_top, largest=False)
            top_actions = actions[top_indices] 
            
            # Refit with momentum
            new_mean = top_actions.mean(dim=0, keepdim=True)
            new_std = top_actions.std(dim=0, keepdim=True) + 1e-6
            
            # Smooth updates
            mean = 0.9 * mean + 0.1 * new_mean
            std = 0.9 * std + 0.1 * new_std
            
        return mean.squeeze(0)

