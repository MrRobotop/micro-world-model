import torch
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import yaml
import os
from tqdm import tqdm
import torch.nn.functional as F

from src.models.encoders import HJEPAEncoders
from src.models.predictors import HJEPAPredictors
from src.training.ebm_loss import VICRegLoss
from src.eval.metrics import plot_loss_components, plot_temporal_tsne, run_linear_probe

def train():
    # Load config
    with open('configs/config.yaml', 'r') as f:
        config = yaml.safe_load(f)
        
    device = torch.device(config['training']['device'] if torch.backends.mps.is_available() else "cpu")
    print(f"--- Production Training Mode ---")
    print(f"Device: {device}")
    
    # Load data
    if not os.path.exists('data/sim_data.pt'):
        print("Data not found! Run src/env/dataset_sim.py first.")
        return
        
    states, actions = torch.load('data/sim_data.pt')
    # Flatten balls into state dim: [N, 100, 3, 5] -> [N, 100, 15]
    states = states.view(states.size(0), states.size(1), -1)
    actions = actions.view(actions.size(0), actions.size(1), -1)
    
    dataset = TensorDataset(states, actions)
    loader = DataLoader(dataset, batch_size=config['training']['batch_size'], shuffle=True, drop_last=True)
    
    # Initialize models
    encoders = HJEPAEncoders(config)
    predictors = HJEPAPredictors(config)
    
    # VICReg Weights (Refined for SOTA Decorrelation)
    # Aggressively increase covariance weight to force disentangled features
    vicreg = VICRegLoss(inv_weight=25.0, var_weight=25.0, cov_weight=10.0)
    
    # Optimizer & Scheduler
    optimizer = optim.AdamW(
        list(encoders.parameters()) + list(predictors.parameters()),
        lr=2e-4, weight_decay=1e-4
    )
    
    # Production Target: 300 epochs for deeper refinement
    epochs = 300
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    loss_history = []
    
    for epoch in range(epochs):
        encoders.train()
        predictors.train()
        
        epoch_loss = 0
        pbar = tqdm(loader, desc=f"Epoch {epoch+1}/{epochs}")
        
        for batch_states, batch_actions in pbar:
            batch_states = batch_states.to(device)
            batch_actions = batch_actions.to(device)
            
            # Context: frames 0-19
            ctx_states = batch_states[:, :20, :]
            
            # Multi-Scale Targets
            # Low: t+1 to t+5 (indices 20-24)
            # High: t+25 (index 45)
            tgt_states_low = batch_states[:, 20:25, :]
            tgt_states_high = batch_states[:, 45:46, :]
            
            # Actions
            act_low = batch_actions[:, 20:25, :]
            act_high = batch_actions[:, 20:45, :]
            
            # Encoder Forward
            all_targets = torch.cat([tgt_states_low, tgt_states_high], dim=1)
            (z_ctx_low, z_ctx_high), (z_tgt_low, z_tgt_high) = encoders(ctx_states, all_targets)
            
            zt_low = z_tgt_low[:, :5, :]
            zt_high = z_tgt_high[:, 5:, :]
            
            zc_low = z_ctx_low[:, -1, :]
            zc_high = z_ctx_high[:, -1, :]
            
            # Predictor Forward
            p_low, p_high = predictors(zc_low, zc_high, act_low, act_high)
            
            # VICReg Loss Calculation
            l_low, stats_low = vicreg(p_low, zt_low)
            l_high, stats_high = vicreg(p_high, zt_high.squeeze(1))
            
            # Weighting: 2.0x for macro-event predictor to emphasize semantic learning
            total_loss = l_low + 2.0 * l_high
            
            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()
            
            epoch_loss += total_loss.item()
            pbar.set_postfix({"loss": total_loss.item(), "lr": optimizer.param_groups[0]['lr']})
            
        scheduler.step()
        loss_history.append({"epoch": epoch, "total": epoch_loss/len(loader), **stats_low})
        
        # Periodic Quality Check (Artifacts)
        if (epoch + 1) % 20 == 0 or (epoch + 1) == 1:
            encoders.eval()
            with torch.no_grad():
                sample_states, _ = next(iter(loader))
                sample_states = sample_states[:1000].to(device)
                z_low, z_high = encoders(sample_states[:, :20, :])
                
                # t-SNE for Hierarchy Check
                plot_temporal_tsne(z_low[:, -1, :], z_high[:, -1, :], 
                                  save_path=f'artifacts/tsne_epoch_{epoch+1}.pdf')
                
                # Linear Probe for Geometric Grounding (Targeting ball positions)
                run_linear_probe(z_low[:, -1, :], sample_states[:, 19, :], device,
                                save_path=f'artifacts/probe_epoch_{epoch+1}.pdf')
            
            plot_loss_components(loss_history, save_path='artifacts/loss_components.pdf')
            
            # Checkpoint
            os.makedirs('checkpoints', exist_ok=True)
            torch.save({
                'epoch': epoch,
                'encoders': encoders.state_dict(),
                'predictors': predictors.state_dict(),
                'optimizer': optimizer.state_dict(),
            }, f'checkpoints/hjepa_production_epoch_{epoch+1}.pt')

    print("--- Training Complete. Publishable artifacts saved to artifacts/ ---")

if __name__ == "__main__":
    train()
