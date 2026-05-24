# Quantile-based Activation Sparsification for Efficient Diffusion Models

This repository contains the implementation of the paper **"Quantile-based Activation Sparsification for Efficient Diffusion Models"**. It introduces a training-aware activation sparsification method for diffusion transformers, aimed at reducing computational cost while retaining strong generation quality.

## Abstract

Diffusion models achieve strong generative performance, but their training and inference remain computationally expensive. This research investigates activation sparsification in diffusion transformer architectures to reduce computational cost. We introduce a training-aware sparsification method for feed-forward blocks based on two complementary components:

- **Quantile Layer Normalization (QLayerNorm)**: Reshapes activation distributions in a quantile-guided manner instead of empirical mean-centering, which structurally enforces rigorous sparsity bounds.
- **Quantile GELU Masking**: Applies explicit threshold masking dynamically while preserving the optimization benefits of smooth non-monotonic nonlinearities like GELU.

Experiments on DiT-S/2 trained on ImageNet-256 demonstrate that the joint QLayerNorm and Quantile GELU configuration achieves a **50% activation sparsity level** with an FID of 51.09. Furthermore, combining QLayerNorm with standard GELU improves the baseline FID from 49.40 to 48.20 purely through optimization and representation stability.

## Method Overview

The proposed method introduces quantile-based components to explicitly control activation sparsity inside the network.

### Quantile Layer Normalization
Shifts the feature distribution using quantile statistics aggregated across batch and sequence, producing an explicit sparsity ratio when pushed through ReLU or subsequent thresholding.
![QLayerNorm](figures/image1.png)

### Quantile GELU Masking
Maintains the smooth structure of GELU, but dynamically applies spatial masks leveraging quantile thresholds to attain predetermined activation sparsity.
![QGELU](figures/image2.png)

### Modified DiT Block Architecture
Quantile Layer Norm and Quantile GELU are applied strictly inside the Feedforward path. MHSA and conditional modulation pathways remain undisturbed.
![Modified DiT Block](figures/image3.png)

## Repository Structure

- `models/`: Central network architectures such as standard DiT and DiffiT, containing the block definitions.
- `modifiers/`: The core implementations of `QLayerNorm` and `Quantile GELU Masking`, designed to be drop-in replacements for standard activations, MLPs, and normalization layers without disturbing MHSA or the class embeddings.
- `diffusion/`: Core logic for the Gaussian diffusion and reverse processes (respacing).
- `utils/`: Dataset and training utilities.
- `extract_features.py`: Extracts and pre-caches continuous spatial latent representations from datasets via a pre-trained VAE.
- `train.py`: The main distributed training script for the modified diffusion transformers.
- `sample_ddp.py`: Distributed generation script to sample visuals from the trained checkpoint.
- `evaluator.py`: Utility to compute evaluation metrics like FID, IS, and measure empirical activation sparsity levels mid-run.

## Main Results (DiT-S/2 on ImageNet-256)

| Method                                  | FID ↓  | IS ↑   | Activation Out Sparsity (%) |
|-----------------------------------------|--------|--------|-----------------------------|
| Baseline DiT-S/2                        | 49.40  | 29.85  | 0.00                        |
| **QLayerNorm + standard GELU (Ours)**   | 48.20  | 31.41  | 0.00                        |
| **QLayerNorm + Quantile GELU (Ours)**   | 51.09  | 29.09  | 0.50                        |

## Installation

Ensure you have a working PyTorch environment. Install the necessary dependencies (including `diffusers` for VAE components and `accelerate` for distributed training):

```bash
pip install torch torchvision accelerate diffusers tqdm
```

## Usage

### 1. Extract Features
First, process your image dataset to extract latents and eliminate realtime VAE decoding bottlenecks:
```bash
python extract_features.py
```

### 2. Training
To train the modified DiT models using the quantile-based sparsity modifiers on the computed features:
```bash
python train.py --model DiT-S/2 --act-layer QuantileGELU --norm-layer QLayerNorm
```
Configurations such as target dataset, model size, and batch sizes can directly be modified through standard common arguments.

### 3. Sampling
Generate samples using DDP across available GPUs once trained:
```bash
python sample_ddp.py --model DiT-S/2 --ckpt ./path/to/checkpoint.pt
```

### 4. Evaluation
Evaluate the numerical quality of the output directory against standard distribution references:
```bash
python evaluator.py
```

## Acknowledgments

This codebase is heavily built upon the [fast-DiT](https://github.com/chuanyangjin/fast-DiT) repository, an efficient PyTorch implementation of the original [Diffusion Transformer (DiT)](https://github.com/facebookresearch/DiT). The `diffusers` library natively hosts the pre-trained SD-VAE variants.

## Citation

If you find this work or codebase helpful in your research, please consider citing:

```bibtex
@article{anonymous2026quantile,
  title={Quantile-based Activation Sparsification for Efficient Diffusion Models},
  author={Serkov Aleksandr},
  year={2026},
  journal={The 29th international conference INTERNET AND MODERN SOCIETY (IMS–2026)}
}
```