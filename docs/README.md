# LeJEPA: Statistical Tests for Self-Supervised Learning

## What This Is

LeJEPA is a statistical testing library that provides the core regularization components for self-supervised representation learning. The central idea: constrain learned embeddings to follow a standard isotropic Gaussian distribution (N(0,1) in each dimension) using differentiable statistical tests.

This repository implements a collection of **univariate and multivariate statistical tests** designed to detect deviations from normality. These tests serve as loss functions that penalize embeddings when they drift away from the target distribution.

**Scale**: Designed for self-supervised learning on vision models (ViT, ConvNeXt, ResNets) trained on ImageNet-scale datasets (100-1000 epochs, 100M+ samples).

**Context**: This is the regularization component of the LeJEPA framework described in "Provable and Scalable Self-Supervised Learning Without the Heuristics" (arXiv:2511.08544). Training infrastructure is external.

## What's Actually Here

This repository contains:

- **10 univariate statistical tests** (`lejepa.univariate`): Tests that measure deviation from standard normal N(0,1) for 1D data
  - EppsPulley: Characteristic function-based test (two implementations)
  - AndersonDarling: Empirical distribution function (EDF) test
  - CramerVonMises: Another EDF-based test
  - ShapiroWilk: Correlation-based test
  - Watson: Circular variant of CVM
  - ExtendedJarqueBera / VCReg: Moment-based tests
  - Entropy: Information-theoretic test
  - Moments: Direct moment matching
  - NLL: Negative log-likelihood

- **6 multivariate statistical tests** (`lejepa.multivariate`): Extensions to high-dimensional embeddings
  - SlicingUnivariateTest: Random projection + univariate test (primary approach)
  - BHEP: Beta-Henze Energy-based Projection
  - HZ: Henze-Zirkler (adaptive bandwidth BHEP)
  - COMB: Combination kernel test
  - HV, BHEP_M: Additional variants

- **Comprehensive unit tests** (`tests/`): Test suites for all statistical tests

- **Figure generation scripts** (`figures/`): Standalone scripts to reproduce paper visualizations

- **Evaluation artifacts** (`eval/`): Pre-computed results and visualizations (GIFs, PCA plots)

## What's Notably Not Here

- **No training loop**: The actual self-supervised pretraining code lives in an external framework (`stable_pretraining`, referenced but not included)
- **No data loading**: No dataloaders or augmentation pipelines (those are in the training framework)
- **No model architectures**: No ViT, ConvNeXt, or ResNet implementations (use timm, torchvision, or similar)
- **No evaluation harness**: Linear probe evaluation code is external
- **No deployment code**: This is a research artifact, not a production system

## Why It Matters

Traditional self-supervised learning methods (SimCLR, BYOL, I-JEPA) rely on heuristics:
- Stop-gradient operations
- Teacher-student exponential moving averages
- Carefully tuned learning rate schedules
- Projection heads with specific architectures
- Negative samples or masking strategies

LeJEPA replaces these heuristics with a **single, principled objective**: make embeddings Gaussian. The statistical tests in this repo are the mechanism.

**What this enables**:
1. **Theoretical grounding**: Minimizing these test statistics provably minimizes downstream prediction risk under certain conditions
2. **Simplicity**: One hyperparameter (loss weight λ) instead of 5-10 moving parts
3. **Stability**: No collapse modes; Gaussian constraint prevents degeneracy
4. **Scalability**: Tests run in O(N) or O(N²) time with distributed training support

**Divergence from standard patterns**:
- Unlike contrastive methods: no negative samples, no temperature tuning
- Unlike BYOL/I-JEPA: no stop-gradient, no EMA teacher
- Unlike MAE: no masking, no reconstruction decoder
- Unlike VICReg: not just variance/covariance regularization; tests full distribution shape

The statistical tests here are **differentiable**, **batchable**, and **GPU-accelerated** PyTorch modules designed to slot into any pretraining loop as a regularization loss.
