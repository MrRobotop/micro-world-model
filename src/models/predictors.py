import torch
import torch.nn as nn
import torch.nn.functional as F

class ActionConditionedPredictor(nn.Module):
    def __init__(self, latent_dim=256, action_dim=6, n_layers=6, n_heads=8, d_ff=2048):
        super().__init__()
        self.latent_dim = latent_dim
        
        # Action projection
        self.action_proj = nn.Linear(action_dim, latent_dim)
        
        # Deeper Transformer for complex dynamics
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=latent_dim,
                nhead=n_heads,
                dim_feedforward=d_ff,
                dropout=0.1,
                activation='gelu',
                batch_first=True
            ) for _ in range(n_layers)
        ])
        
        self.output_proj = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, latent_dim)
        )

    def forward(self, z, actions):
        """
        z: [batch, latent_dim] - The context embedding
        actions: [batch, pred_len, action_dim] - Action sequence
        """
        a = self.action_proj(actions) 
        z = z.unsqueeze(1)
        x = torch.cat([z, a], dim=1) 
        
        for layer in self.layers:
            x = layer(x)
            
        preds = self.output_proj(x[:, 1:, :])
        return preds

class HJEPAPredictors(nn.Module):
    def __init__(self, config):
        super().__init__()
        latent_dim = config['model']['latent_dim']
        action_dim = config['model']['n_entities'] * config['model']['action_dim']
        
        # SOTA-tier capacity: 4 layers for micro, 8 layers for macro
        self.low_level_predictor = ActionConditionedPredictor(
            latent_dim=latent_dim, action_dim=action_dim, n_layers=4, d_ff=1024
        )
        self.high_level_predictor = ActionConditionedPredictor(
            latent_dim=latent_dim, action_dim=action_dim, n_layers=8, d_ff=2048
        )
        
        self.device = torch.device(config['training']['device'] if torch.backends.mps.is_available() else "cpu")
        self.to(self.device)
        
    def forward(self, z_low, z_high, actions_low, actions_high):
        """
        z_low: [batch, latent_dim] from Layer 2
        z_high: [batch, latent_dim] from Layer 6
        actions_low: [batch, 5, 6]
        actions_high: [batch, 25, 6]
        """
        pred_low = self.low_level_predictor(z_low, actions_low) 
        pred_high = self.high_level_predictor(z_high, actions_high) 
        
        pred_high_final = pred_high[:, -1, :] 
        
        return pred_low, pred_high_final
