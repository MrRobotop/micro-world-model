# 🌐 Micro-World Models: H-JEPA

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.20403374.svg)](https://doi.org/10.5281/zenodo.20403374)
[![License: CC BY 4.0](https://img.shields.io/badge/License-CC_BY_4.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://python.org)
[![PyTorch MPS](https://img.shields.io/badge/PyTorch-MPS%20Optimized-EE4C2C.svg)](https://pytorch.org/)

**A Hierarchical Joint-Embedding Predictive Architecture (H-JEPA) that learns physics and plans in latent space—without generative reconstruction and without an EMA target.**

![t-SNE Embeddings](artifacts/tsne_epoch_300.png)
*Figure: t-SNE projection of Layer 6 macro-event abstractions demonstrating clear spatial and temporal clustering without reliance on a bootstrapped target.*

---

## 📖 The Story

Standard JEPAs (like I-JEPA and V-JEPA) rely heavily on an **Exponential Moving Average (EMA)** to update a frozen Target Encoder. This asymmetric architecture acts as a heuristic to prevent *representation collapse* (where the model outputs a constant vector to trivially minimize prediction loss). 

**We believed there was a more mathematically principled way.**

In this project, we explicitly eliminate the EMA target. Instead, we train both Context and Target encoders jointly using an **Energy-Based Model (EBM)** framework governed by **VICReg (Variance-Invariance-Covariance Regularization)**. By enforcing variance and penalizing covariance across batch dimensions, we prevent collapse intrinsically.

The result? A model capable of zero-shot causal reasoning, multi-scale physical forecasting, and Model Predictive Control (MPC) operating *entirely in a 256-dimensional representation space*.

---

## 🧠 Core Architecture

### 1. Multi-Scale ViT Encoders (Feature Pyramids)
We utilize a 1D Vision Transformer mapping a 15-dim state to a 256-dim latent space. Tapping into intermediate layers, we extract features hierarchically:
- **Low-Level (Layer 2):** Captures micro-kinematics (immediate momentum, geometry).
- **High-Level (Layer 6):** Captures macro-events (e.g., boundaries, collisions) using Temporal Dilation.

### 2. Action-Conditioned Forward Dynamics
To become a true World Model, the network must answer counterfactuals. Our lightweight predictors take context embeddings and are conditioned directly on **Action Vectors** (external force impulses), allowing us to forecast $s_{t+k}$ without rolling out autoregressive pixel loops.

### 3. The VICReg EBM Core (The LeJEPA Shift)
Our loss landscape balances three terms:
- **Invariance:** MSE between predicted and true target embeddings.
- **Variance:** Hinge loss ensuring dimensional standard deviation remains high.
- **Covariance:** Decorrelation of feature dimensions to learn distinct physical traits (mass vs. velocity).

![Loss Components](artifacts/loss_components.png)
*Figure: Stable EBM convergence over 300 epochs. Note the variance regularization preventing collapse.*

### 4. CEM Latent Planner
We freeze the trained H-JEPA and deploy the **Cross-Entropy Method (CEM)**. Instead of Reinforcement Learning, the planner searches thousands of simulated sequences entirely in the latent space, returning optimal physical trajectories in real-time.

---

## 🚀 Quickstart

### Prerequisites
Developed and optimized for **Apple Silicon (M5 Pro)** using the PyTorch `mps` backend for unified memory compute.

```bash
python -m venv venv
source venv/bin/activate
pip install torch torchvision torchaudio
pip install pyyaml matplotlib seaborn numpy
```

### Running the Simulator
Generate the 1D continuous kinematic data with varying masses, elastic collisions, and random action impulses:
```bash
python src/env/dataset_sim.py
```

### Training the World Model
Train the EBM with the VICReg loss across both multi-scale predictors:
```bash
python src/training/train.py
```

### Evaluating & Planning
Generate paper-ready evaluation artifacts (t-SNE, Linear Probing) and test the CEM Planner:
```bash
python src/eval/metrics.py
python src/models/evaluate_planner.py
```

---

## 📚 Citation

If this research aids your work, please cite the Zenodo listing:

```bibtex
@misc{patil2026microworld,
  author       = {Rishabh Ashok Patil},
  title        = {Micro-World Models: Energy-Based Hierarchical Joint-Embedding Predictive Architectures for Continuous Kinematic Planning},
  month        = may,
  year         = 2026,
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.20403374},
  url          = {https://doi.org/10.5281/zenodo.20403374}
}
```

---
*Built as part of an exploration into causal world models and Non-Generative AGI architectures.*
