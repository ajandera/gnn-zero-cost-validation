# SS-GINE: Inference-Time Data-Free Performance Prediction of Neural Networks via Structural-Statistical Graph Meta-Representation

Official reproducible implementation, experimental logs, and pretrained checkpoints for the paper:
**"SS-GINE: Inference-Time Data-Free Performance Prediction of Neural Networks via Structural-Statistical Graph Meta-Representation"** (A. Jandera, T. Skovranek, Z. Sarosiova).

## Overview

SS-GINE decouples **offline supervised meta-training** (on labeled target architectures) from **online inference-time data-free validation** ($<0.1\text{ ms}$ per graph on GPU, zero downstream data batches or target forward passes). Each target PyTorch network $\mathcal{N}$ is parsed directly into an attributed graph $G=(V,E,X_v,X_e,\mathbf{g}_{\text{spec}})$ combining:
- **Symmetrized Normalized Graph Laplacian Spectrum** $\tilde{\mathbf{L}}_{\text{norm}} = \mathbf{I} - \tilde{\mathbf{D}}^{-1/2}\tilde{\mathbf{A}}\tilde{\mathbf{D}}^{-1/2}$ ($\tilde{\mathbf{A}}=\max(\mathbf{A},\mathbf{A}^T)$, guaranteed real eigenvalues in $[0,2]$ for arbitrary DAGs),
- **Linear-Time Truncated Power-Iteration Stable Rank** $\text{srank}(\mathbf{W}_i) = \|\mathbf{W}_i\|_F^2 / \|\mathbf{W}_i\|_2^2$ ($T=5$),
- **Exact Parameter Sparsity** $\text{sp}(\mathbf{W}_i)$, empirical weight moments $(\mu, \sigma^2, \log(1+\sigma_1))$, and operational/edge attributes,
- **Unified 4-Layer Residual Edge-Aware GINE** with strict train-split Z-score standardization, bounded edge modulation, dual multi-scale readout (`mean || max`), and spectral fusion.

## Repository Structure

```text
├── scripts/
│   ├── graph_builder.py               # Symmetrized Laplacian, power-iteration srank, PyTorch -> PyG parser
│   ├── models_and_baselines.py        # Unified SS-GINE, Plain GIN, GCN-NAS, Weight-Stats MLP, real proxies (NASWOT/NTK/SynFlow/SNIP/GradNorm)
│   ├── cifar_loader.py                # CIFAR-10/100 dataset loader
│   ├── exp_rnn_speech.py              # Real LSTM/GRU/Bi-LSTM training & perturbation on SpeechCommands v0.02 (300 models)
│   ├── exp_cnn_and_compression.py     # Real ResNet-18/VGG-11/MobileNetV2 on CIFAR-10/100 (300+300 models) + ResNet-18 compression Pareto
│   ├── exp_transformer_and_ood.py     # Real DistilBERT (GLUE SST-2/MRPC), ViT-Tiny (CIFAR-10), Pure MLP (Fashion-MNIST)
│   ├── exp_nasbench201.py             # Official 15,625-cell NATS-Bench TSS (NAS-Bench-201) + real zero-cost proxies
│   ├── run_unified_reeval.py          # Unified 5-seed evaluation, 7-mode ablation, coherent attribution, 5-family LOFO OOD & Joint Multi-Family
│   ├── generate_figures_and_tables.py # Generates all vector PDF figures directly from JSON outputs
│   └── run_*.sbatch                   # SLURM scripts used on PERUN HPC (NVIDIA H200 GPUs)
├── checkpoints/                       # Pretrained unified SS-GINE checkpoints + train scalers (.pt)
├── results/                           # Authentic 5-seed experimental JSON outputs
└── figures/                           # Authentic vector PDF figures generated directly from results/
```

## Summary of Authentic Empirical Results (5-Seed Mean $\pm$ Std, NVIDIA H200)

| Benchmark (Real Trained Models) | SS-GINE MSE | SS-GINE Spearman $\rho$ | Topology-Only GINE $\rho$ | Plain GIN $\rho$ | Weight-Stats MLP $\rho$ | Best Zero-Cost Proxy $\rho$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **RNN SpeechCommands** (300 models) | **0.00294** | **0.934 ± 0.026** | 0.062 ± 0.040 | 0.918 ± 0.037 | 0.900 ± 0.058 | 0.834 (GradNorm) |
| **CNN CIFAR-10** (300 models) | **0.00279** | **0.941 ± 0.037** | 0.216 ± 0.100 | 0.918 ± 0.034 | 0.929 ± 0.036 | 0.682 (GradNorm) |
| **CNN CIFAR-100** (300 models) | **0.01229** | **0.925 ± 0.028** | 0.391 ± 0.043 | 0.865 ± 0.047 | 0.851 ± 0.026 | 0.704 (GradNorm) |
| **DistilBERT GLUE SST-2** (200 models) | **0.00204** | **0.926 ± 0.024** | -0.049 ± 0.149 | 0.921 ± 0.036 | 0.896 ± 0.018 | 0.443 (SynFlow) |
| **DistilBERT GLUE MRPC** (200 models) | **0.02334** | **0.866 ± 0.069** | 0.066 ± 0.147 | 0.848 ± 0.048 | 0.821 ± 0.065 | 0.499 (NTK) |
| **ViT-Tiny CIFAR-10** (200 models) | **0.00319** | **0.941 ± 0.016** | -0.064 ± 0.271 | 0.930 ± 0.013 | 0.928 ± 0.021 | 0.789 (GradNorm) |
| **Joint 5-Family Unified** (RNN+CNN+SST2+ViT+MLP) | **0.00194** | **0.978 ± 0.009** | — | — | — | — |

## Reproducing All Experiments

```bash
pip install -r requirements.txt
# 1. Generate real trained backbones, perturbations, and zero-cost proxies:
python scripts/exp_rnn_speech.py --n_variants 300
python scripts/exp_cnn_and_compression.py --n_variants 300
python scripts/exp_transformer_and_ood.py --n_variants 200
python scripts/exp_nasbench201.py --nats_path data/NATS-tss-v1_0-3ffb9-simple --proxy_eval_n 1500
# 2. Run unified 5-seed evaluation, 7-mode ablations, 5-family LOFO OOD, and Joint Multi-Family:
python scripts/run_unified_reeval.py --results_root results --nats_path data/NATS-tss-v1_0-3ffb9-simple
# 3. Generate all paper figures directly from JSON outputs:
python scripts/generate_figures_and_tables.py --results_dir results --figures_dir figures
```
