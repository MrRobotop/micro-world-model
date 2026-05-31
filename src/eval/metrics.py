import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.manifold import TSNE
import pandas as pd
import os

def plot_loss_components(loss_history, save_path='artifacts/loss_components.pdf'):
    df = pd.DataFrame(loss_history)
    plt.figure(figsize=(10, 6))
    sns.lineplot(data=df)
    plt.title("VICReg Loss Components")
    plt.xlabel("Step")
    plt.ylabel("Loss")
    plt.yscale('log')
    plt.savefig(save_path)
    plt.close()

def plot_temporal_tsne(low_latents, high_latents, save_path='artifacts/temporal_tsne.pdf'):
    """
    low_latents: [N, 256]
    high_latents: [N, 256]
    """
    n_samples = min(1000, low_latents.shape[0])
    l_lat = low_latents[:n_samples].detach().cpu().numpy()
    h_lat = high_latents[:n_samples].detach().cpu().numpy()
    
    all_lat = np.concatenate([l_lat, h_lat], axis=0)
    labels = ["Layer 2"] * n_samples + ["Layer 6"] * n_samples
    
    tsne = TSNE(n_components=2, perplexity=30, max_iter=1000)
    embeds = tsne.fit_transform(all_lat)
    
    df = pd.DataFrame({
        "x": embeds[:, 0],
        "y": embeds[:, 1],
        "Layer": labels
    })
    
    plt.figure(figsize=(10, 8))
    sns.scatterplot(data=df, x="x", y="y", hue="Layer", alpha=0.6)
    plt.title("Latent Space Hierarchical Abstraction (t-SNE)")
    plt.savefig(save_path)
    plt.close()

class LinearProbe(nn.Module):
    def __init__(self, latent_dim=256, output_dim=6): # (x,y) for 3 balls
        super().__init__()
        self.net = nn.Linear(latent_dim, output_dim)
    def forward(self, x):
        return self.net(x)

def run_linear_probe(latents, true_states, device, save_path='artifacts/linear_probe_trajectory.pdf'):
    """
    latents: [N, 256]
    true_states: [N, 15] -> we take (x,y) for each ball: 0,1, 5,6, 10,11
    """
    # Prepare labels (x,y positions)
    # indices: 0,1, 5,6, 10,11
    label_indices = [0, 1, 5, 6, 10, 11]
    y_true = true_states[:, label_indices].to(device)
    x_lat = latents.detach().to(device)
    
    probe = LinearProbe().to(device)
    optimizer = torch.optim.Adam(probe.parameters(), lr=1e-3)
    
    # Quick train
    probe.train()
    with torch.enable_grad():
        for _ in range(500):
            pred = probe(x_lat)
            loss = torch.nn.functional.mse_loss(pred, y_true)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        
    # Plot first sample trajectory
    probe.eval()
    with torch.no_grad():
        y_pred = probe(x_lat[:100]).cpu().numpy()
        y_actual = y_true[:100].cpu().numpy()
        
    plt.figure(figsize=(8, 8))
    # Ball 1
    plt.plot(y_actual[:, 0], y_actual[:, 1], 'r-', label='Actual Ball 1', alpha=0.3)
    plt.scatter(y_pred[:, 0], y_pred[:, 1], c='r', marker='x', label='Probe Ball 1', s=10)
    plt.title("Linear Probe: Latent to Geometric (x,y)")
    plt.legend()
    plt.savefig(save_path)
    plt.close()
