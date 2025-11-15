# Architecture

## Execution Flow: From Embeddings to Loss

The typical execution path when using LeJEPA statistical tests as regularization:

```
1. Forward pass through encoder (external: ViT, ResNet, etc.)
   └─> embeddings: [batch_size, embedding_dim]

2. Instantiate a multivariate test (one-time setup)
   └─> loss_fn = SlicingUnivariateTest(univariate_test=EppsPulley(...), num_slices=1024)

3. Compute loss (every training step)
   └─> loss = loss_fn(embeddings)
       ├─> Project embeddings onto random 1D directions (num_slices times)
       ├─> Apply univariate test to each projection
       └─> Aggregate test statistics across slices

4. Backpropagate
   └─> loss.backward()
```

**Key observation**: The tests operate on **batches of embeddings** produced by your model. They are loss functions, not models themselves.

## Module Structure

```
lejepa/
├── univariate/          # 1D statistical tests (test N(0,1))
│   ├── base.py          # UnivariateTest base class
│   ├── epps_pulley.py   # Characteristic function test
│   ├── anderson_darling.py
│   ├── cramer_von_mises.py
│   ├── shapiro_wilk.py
│   ├── watson.py
│   ├── jarque_bera.py   # ExtendedJarqueBera, VCReg
│   ├── entropy.py
│   ├── moments.py
│   ├── likelihood.py    # NLL (negative log-likelihood)
│   └── utils.py
│
├── multivariate/        # High-dimensional tests
│   ├── base.py          # MultivariatetTest base class
│   ├── slicing.py       # SlicingUnivariateTest (main approach)
│   ├── bhep.py          # Beta-Henze Energy Projection
│   ├── hz.py            # Henze-Zirkler (adaptive BHEP)
│   ├── comb.py          # Combination kernel test
│   ├── hv.py            # Additional variant
│   └── bhep_m.py        # BHEP variant
│
└── __init__.py          # Exports univariate, multivariate submodules
```

## Core Abstractions

### UnivariateTest (lejepa/univariate/base.py:10)

Base class for all 1D tests. Signature:

```python
class UnivariateTest(torch.nn.Module):
    def forward(self, x):
        # x: (*, N, K) where N=samples, K=slices/features
        # Returns: (*, K) test statistics, one per slice
```

**Responsibilities**:
- Accept batched 1D data (with batch dims `*`, sample dim `N`, slice dim `K`)
- Sort data if required (`self.sorted` flag)
- Compute test statistic for each slice independently
- Support distributed training via `dist_mean()` helper

**Key methods**:
- `prepare_data(x)`: Sort samples if needed
- `dist_mean(x)`: All-reduce across distributed ranks (if DDP enabled)
- `world_size`: Property returning distributed world size (1 if not distributed)

All univariate tests inherit from this and implement `forward(x)`.

### MultivariatetTest (lejepa/multivariate/base.py:6)

Base class for multivariate tests. Signature:

```python
class MultivariatetTest(torch.nn.Module):
    def forward(self, x):
        # x: (N, D) where N=samples, D=embedding dimension
        # Returns: scalar test statistic
```

**Responsibilities**:
- Accept numpy arrays or torch tensors (convert internally)
- Validate 2D shape (N, D)
- Compute multivariate test statistic (scalar output)

**Key method**:
- `prepare_data(x)`: Convert numpy to torch, validate 2D shape

### SlicingUnivariateTest (lejepa/multivariate/slicing.py:15)

**Primary multivariate approach**. Extends univariate tests to high dimensions via random projections.

**Pattern**:
```python
SlicingUnivariateTest(
    univariate_test: UnivariateTest,  # Any 1D test
    num_slices: int,                   # Number of random projections
    reduction: str = "mean",           # "mean" | "sum" | None
    sampler: str = "gaussian",         # Projection sampling method
    clip_value: float = None           # Threshold small statistics to 0
)
```

**Execution path** (lejepa/multivariate/slicing.py:119):
1. Generate random projection matrix `A` of shape `(D, num_slices)` from standard Gaussian
2. Normalize each column of `A` to unit norm: `A /= ||A||_2`
3. Project embeddings: `x_projected = x @ A` (shape: `(N, num_slices)`)
4. Apply univariate test to `x_projected`: `stats = univariate_test(x_projected)` (returns `(num_slices,)`)
5. Aggregate: `mean(stats)` or `sum(stats)` or return all

**Distributed consistency**: The random seed is synchronized across all DDP ranks using `all_reduce(MAX)` to ensure identical projections everywhere (lejepa/multivariate/slicing.py:133).

**Generator caching**: Reuses a single `torch.Generator` across forward passes, updating seed via `global_step` counter (lejepa/multivariate/slicing.py:111).

## Wiring: How Components Fit Together

### Typical instantiation (from README example):

```python
import lejepa

# Step 1: Choose univariate test
univariate_test = lejepa.univariate.EppsPulley(num_points=17)

# Step 2: Wrap in slicing for multivariate use
loss_fn = lejepa.multivariate.SlicingUnivariateTest(
    univariate_test=univariate_test,
    num_slices=1024
)

# Step 3: Use in training loop
embeddings = model(images)  # (batch_size, embed_dim)
loss = loss_fn(embeddings)
loss.backward()
```

### Alternative: Direct multivariate tests (BHEP, HZ)

```python
# BHEP: manual bandwidth
loss_fn = lejepa.multivariate.BHEP(beta=0.1)
loss = loss_fn(embeddings)  # embeddings: (N, D)

# HZ: adaptive bandwidth (no tuning needed)
loss_fn = lejepa.multivariate.HZ()
loss = loss_fn(embeddings)
```

These compute kernel-based statistics directly on (N, D) data without slicing.

## Data Flow Diagram

```
Embeddings (N, D)
    │
    ├─> [SlicingUnivariateTest] ──────────────┐
    │       │                                   │
    │       ├─> Generate random A: (D, K)      │
    │       ├─> Normalize columns              │
    │       ├─> Project: X @ A = (N, K)        │
    │       │                                   │
    │       └─> [UnivariateTest] ──────────┐   │
    │               │                       │   │
    │               ├─> Sort (if needed)   │   │
    │               ├─> Compute stats      │   │
    │               │   (per slice)        │   │
    │               └─> Return (K,)        │   │
    │                                       │   │
    │       <─────── stats ─────────────────┘   │
    │                                           │
    │       ├─> Aggregate (mean/sum)            │
    │       └─> Return scalar ──────────────────┘
    │
    ├─> [BHEP/HZ/COMB] ────────────────────────┐
    │       │                                   │
    │       ├─> Compute pairwise distances     │
    │       ├─> Apply kernel                   │
    │       ├─> Sum/average                    │
    │       └─> Return scalar ──────────────────┘
    │
    └─> Loss (scalar)
```

## Key Patterns

### 1. All tests are `torch.nn.Module` subclasses

Every test (univariate and multivariate) is a PyTorch module:
- Can be moved to GPU: `test.to(device)`
- Can be saved/loaded: `torch.save(test.state_dict(), path)`
- Can be wrapped in DDP (though typically not needed; applied to embeddings, not models)
- Stateful: some tests register buffers (e.g., precomputed integration points in EppsPulley)

### 2. Distributed training support

Univariate tests support DDP via `dist_mean()` helper (lejepa/univariate/base.py:24):
- Aggregates statistics across all ranks using `all_reduce(AVG)`
- Automatically detects if `torch.distributed` is initialized
- Falls back to no-op if running on single GPU

SlicingUnivariateTest synchronizes random seeds across ranks (lejepa/multivariate/slicing.py:133) to ensure identical projections.

### 3. Buffers for precomputed values

Tests like EppsPulley (lejepa/univariate/epps_pulley.py:73) register buffers for integration points, weights, and kernel values:
```python
self.register_buffer("t", t)           # Integration points
self.register_buffer("phi", phi)       # Gaussian kernel values
self.register_buffer("weights", weights)  # Integration weights
```

These are moved to device automatically when you call `.to(device)` and included in state dicts.

### 4. No configuration files or YAML

There is no config system. Tests are instantiated directly in Python with keyword arguments. Training scripts (external) use Hydra configs, but the tests themselves are plain Python.

### 5. Shape conventions

**Univariate tests**:
- Input: `(*, N, K)` where `*` is batch dims, `N` is samples, `K` is slices/features
- Output: `(*, K)` test statistics

**Multivariate tests**:
- Input: `(N, D)` where `N` is samples, `D` is dimensions
- Output: scalar

**SlicingUnivariateTest** bridges these: takes `(N, D)`, projects to `(N, K)`, passes to univariate test, aggregates to scalar.

## Dependencies and Constraints

### Framework dependencies
- **PyTorch** (≥1.10): Core framework; all tests are `nn.Module`
- **NumPy**: Used in some tests for coefficient computation, validation
- **loguru**: Logging (imported in pyproject.toml but not used in core tests)
- **pytest**: Testing framework

### Hardware assumptions
- **CPU or CUDA**: Tests work on both; no special kernels
- **No specific GPU requirements**: No mixed-precision assumptions in test code (though training uses bf16)
- **Distributed training**: Optional; tests degrade gracefully to single-process mode

### Environment variables
- None required by the test library itself
- Distributed training uses standard PyTorch environment variables (`RANK`, `WORLD_SIZE`, etc.) if DDP is initialized

### Constraints
- **Batch size**: Tests operate on batches; need `N ≥ 1` samples. Some tests (HZ) warn if `N < 20`.
- **Dimensionality**: SlicingUnivariateTest requires `D ≥ 1`; no upper limit but memory scales as O(N·D·K).
- **Numerical stability**: Some tests (BHEP, HZ) compute pairwise distances (O(N²·D) memory); may OOM for very large batches (N > 5000).

## Incomplete / Experimental Areas

See `docs/status.md` for detailed discussion, but key flags:

1. **Two EppsPulley classes** in same file (lejepa/univariate/epps_pulley.py:16 and :102) — second one appears to be an older, slower implementation
2. **COMB test** has commented question about a constant term (lejepa/multivariate/comb.py:77)
3. **Training scripts** reference external `stable_pretraining` library not included in repo
4. **No gradient clipping or loss scaling** in tests themselves (handled externally if needed)
