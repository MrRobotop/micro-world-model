import torch
import torch.nn as nn
import torch.nn.functional as F

class ViTEncoder(nn.Module):
    def __init__(self, state_dim=15, latent_dim=256, n_layers=8, n_heads=8, d_ff=1024, dropout=0.1):
        super().__init__()
        self.latent_dim = latent_dim
        
        # Input projection
        self.input_proj = nn.Linear(state_dim, latent_dim)
        
        # Positional encoding (learnable)
        self.pos_embed = nn.Parameter(torch.zeros(1, 100, latent_dim))
        
        # Transformer layers
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=latent_dim,
                nhead=n_heads,
                dim_feedforward=d_ff,
                dropout=dropout,
                activation='gelu',
                batch_first=True
            ) for _ in range(n_layers)
        ])
        
        self.norm = nn.LayerNorm(latent_dim)
        
    def forward(self, x):
        # x shape: [batch, seq_len, 15]
        x = self.input_proj(x)
        x = x + self.pos_embed[:, :x.size(1), :]
        
        layer_outputs = []
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i == 1: # Layer 2 (0-indexed: 1)
                layer_outputs.append(self.norm(x))
            if i == 5: # Layer 6 (0-indexed: 5)
                layer_outputs.append(self.norm(x))
                
        # Returns (low_level_latent, high_level_latent)
        # Each shape: [batch, seq_len, latent_dim]
        return layer_outputs[0], layer_outputs[1]

class HJEPAEncoders(nn.Module):
    def __init__(self, config):
        super().__init__()
        latent_dim = config['model']['latent_dim']
        state_dim = config['model']['n_entities'] * config['model']['state_dim']
        
        # Joint Embedding: Context and Target Encoders share architecture but NOT weights 
        self.context_encoder = ViTEncoder(state_dim=state_dim, latent_dim=latent_dim)
        self.target_encoder = ViTEncoder(state_dim=state_dim, latent_dim=latent_dim)
        
        self.device = torch.device(config['training']['device'] if torch.backends.mps.is_available() else "cpu")
        self.to(self.device)
        
    def forward(self, context_states, target_states=None):
        # context_states: [batch, context_len, 15]
        # target_states: [batch, target_len, 15] (Optional for inference)
        
        ctx_low, ctx_high = self.context_encoder(context_states.to(self.device))
        
        if target_states is not None:
            tgt_low, tgt_high = self.target_encoder(target_states.to(self.device))
            return (ctx_low, ctx_high), (tgt_low, tgt_high)
            
        return ctx_low, ctx_high
