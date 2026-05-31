import torch
import yaml
import os
import numpy as np

def analyze():
    with open('configs/config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    device = torch.device(config['training']['device'] if torch.backends.mps.is_available() else "cpu")
    
    ckpt_path = 'checkpoints/hjepa_production_epoch_300.pt'
    checkpoint = torch.load(ckpt_path, map_location=device)
    
    from src.models.encoders import HJEPAEncoders
    encoders = HJEPAEncoders(config)
    encoders.load_state_dict(checkpoint['encoders'])
    encoders.eval()
    
    states, _ = torch.load('data/sim_data.pt')
    states = states.view(states.size(0), states.size(1), -1)[:1000].to(device)
    
    with torch.no_grad():
        z_low, z_high = encoders(states[:, :20, :])
        z = z_high[:, -1, :]
        
        # 1. Variance Check
        std = torch.sqrt(z.var(dim=0) + 1e-4)
        avg_std = std.mean().item()
        
        # 2. Covariance Check (Off-diagonal magnitude)
        z_norm = z - z.mean(dim=0)
        cov = (z_norm.T @ z_norm) / (z.size(0) - 1)
        diag = torch.diag(cov)
        off_diag = cov - torch.diag(diag)
        avg_off_diag = off_diag.abs().mean().item()
        
        # 3. Norm Check
        avg_norm = torch.norm(z, dim=1).mean().item()

    print(f"VICReg Stat Analysis (Epoch 200):")
    print(f"Average Std per Dim: {avg_std:.4f} (Target >= 1.0)")
    print(f"Average Off-Diagonal Cov: {avg_off_diag:.4f} (Target -> 0)")
    print(f"Average Latent Norm: {avg_norm:.4f}")

if __name__ == "__main__":
    analyze()
