import torch
import yaml
import os
import numpy as np
import matplotlib.pyplot as plt
from src.models.encoders import HJEPAEncoders
from src.models.predictors import HJEPAPredictors
from src.models.planner import CEMPlanner

def evaluate():
    with open('configs/config.yaml', 'r') as f:
        config = yaml.safe_load(f)
        
    device = torch.device(config['training']['device'] if torch.backends.mps.is_available() else "cpu")
    
    # Load checkpoint
    ckpt_path = 'checkpoints/hjepa_production_epoch_300.pt'
    if not os.path.exists(ckpt_path):
        print(f"Checkpoint {ckpt_path} not found!")
        return
        
    checkpoint = torch.load(ckpt_path, map_location=device)
    
    encoders = HJEPAEncoders(config)
    predictors = HJEPAPredictors(config)
    
    encoders.load_state_dict(checkpoint['encoders'])
    predictors.load_state_dict(checkpoint['predictors'])
    
    encoders.eval()
    predictors.eval()
    
    # Initialize Planner
    planner = CEMPlanner(predictors.high_level_predictor, config)
    
    # Load some data for context
    states, _ = torch.load('data/sim_data.pt')
    states = states.view(states.size(0), states.size(1), -1).to(device)
    
    # Pick a random sample
    idx = np.random.randint(len(states))
    sample = states[idx]
    
    # Goal: The actual latent state at t+45
    with torch.no_grad():
        _, z_target = encoders(sample[45:46].unsqueeze(0))
        z_target = z_target[:, -1, :] # [1, 256]
        
        # Current Context: 0-19
        _, z_ctx = encoders(sample[:20].unsqueeze(0))
        z_curr = z_ctx[:, -1, :] # [1, 256]
        
    print(f"Running CEM Planner for zero-shot goal reaching...")
    optimal_actions = planner.plan(z_curr, z_target)
    
    # Verify by predicting outcome with optimal actions
    with torch.no_grad():
        z_pred_outcome = predictors.high_level_predictor(z_curr, optimal_actions.unsqueeze(0))
        z_final = z_pred_outcome[:, -1, :]
        
        l2_dist = torch.norm(z_final - z_target).item()
        cosine_sim = torch.nn.functional.cosine_similarity(z_final, z_target).item()
        
    print(f"Planning Results:")
    print(f"L2 Distance to Goal Latent: {l2_dist:.4f}")
    print(f"Cosine Similarity to Goal: {cosine_sim:.4f}")
    
    if cosine_sim > 0.8:
        print("SUCCESS: Planner found a high-fidelity path in latent space.")
    else:
        print("PARTIAL: Planner found a direction but accuracy is limited.")

if __name__ == "__main__":
    evaluate()
