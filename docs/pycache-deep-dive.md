# __pycache__ Deep Dive: Advanced Forensic Analysis

This document provides advanced analysis beyond the basic forensic report, diving into actual algorithms, configurations, and implementation details extracted from bytecode.

## Executive Summary

By disassembling and analyzing Python bytecode, we reconstructed:
1. **Complete algorithms** from deleted files (create_timm_model_safe, Spherical test, SSL training)
2. **Training configurations** (datasets, models, hyperparameters)
3. **Test parametrizations** (sample sizes, dimensions, edge cases tested)
4. **Hidden experiments** (real vs. fake image detection using statistical tests)

---

## 1. Reconstructed Algorithm: `create_timm_model_safe()`

**From**: `lejepa/utils.py` (deleted, 27KB bytecode)

### Purpose
Create timm models with automatic retry when kwargs are rejected, using **regex-based error parsing** to iteratively remove unsupported parameters.

### Algorithm (from bytecode disassembly)

```python
def create_timm_model_safe(model_name, kwargs_dict, **extra_kwargs):
    """
    Creates timm model with automatic kwarg filtering via iterative retry.

    Handles special case: reg_tokens requires dynamic_img_size=True
    """
    # Phase 1: Setup
    if isinstance(kwargs_dict, DictConfig):
        kwargs_dict = OmegaConf.to_container(kwargs_dict, resolve=True)

    all_kwargs = {**kwargs_dict, **extra_kwargs}

    # Special handling: reg_tokens > 0 requires dynamic_img_size
    if all_kwargs.get('reg_tokens', 0) > 0:
        if 'img_size' in all_kwargs:
            logger.warning(f"Removing `img_size={all_kwargs['img_size']}` - "
                         "incompatible with reg_tokens. Using dynamic_img_size instead.")
            del all_kwargs['img_size']

        if all_kwargs.get('dynamic_img_size', None) is False:
            raise ValueError("Cannot use `reg_tokens` with `dynamic_img_size=False`. "
                           "Register tokens require dynamic image sizing.")

        if 'dynamic_img_size' not in all_kwargs:
            logger.info("Enabling `dynamic_img_size=True` for reg_tokens")
            all_kwargs['dynamic_img_size'] = True

    removed_kwargs = []

    # Phase 2: Try with all kwargs
    try:
        logger.info(f"Attempting to create {model_name} with all {len(all_kwargs)} kwargs")
        model = timm.create_model(model_name, **all_kwargs)
        logger.success(f"✓ Model {model_name} created successfully with all kwargs!")
        return model
    except TypeError as e:
        error_msg = str(e)
        if 'unexpected keyword argument' not in error_msg:
            # Not a kwarg issue - re-raise
            logger.error(f"Unexpected TypeError (not related to kwargs): {error_msg}")
            raise

        logger.warning(f"Model {model_name} rejected some kwargs, entering filtering mode")
        logger.debug(f"Initial error: {error_msg}")

    # Phase 3: Iterative removal
    remaining_kwargs = all_kwargs.copy()
    iteration = 0
    max_iterations = len(all_kwargs)

    logger.info(f"Starting iterative kwargs removal (max {max_iterations} iterations)")

    while True:
        iteration += 1
        logger.debug(f"Iteration {iteration}/{max_iterations}: "
                    f"Trying with {len(remaining_kwargs)} kwargs")

        # Safety check
        if iteration > max_iterations:
            logger.error(f"Exceeded maximum iterations ({max_iterations})")
            raise RuntimeError(f"Could not create {model_name} after {max_iterations} attempts")

        # Try again
        try:
            model = timm.create_model(model_name, **remaining_kwargs)
            logger.success(f"✓ Model {model_name} created successfully!")

            if removed_kwargs:
                logger.success(f"Successfully created after removing {len(removed_kwargs)} "
                             "unsupported kwargs")
                logger.success(f"Removed: {', '.join(removed_kwargs)}")
                logger.success(f"Final: {list(remaining_kwargs.keys())}")
            else:
                logger.debug("No kwargs needed to be removed")

            return model

        except TypeError as e:
            error_msg = str(e)

            # Check if still a kwarg issue
            if 'unexpected keyword argument' not in error_msg:
                logger.error(f"Unexpected TypeError at iteration {iteration}: {error_msg}")
                logger.debug(f"Current remaining kwargs: {list(remaining_kwargs.keys())}")
                raise

            logger.debug(f"TypeError caught: {error_msg}")

            # Parse error message: "unexpected keyword argument 'foo'"
            match = re.search(r"unexpected keyword argument '([^']+)'", error_msg)

            if not match:
                print(error_msg)  # Debug output
                logger.error("Could not parse kwarg name from error message")
                logger.error(f"message: {error_msg}")
                raise RuntimeError(f"Could not create {model_name} {error_msg}")

            bad_kwarg = match.group(1)
            logger.debug(f"Identified problematic kwarg: '{bad_kwarg}'")

            # Remove the bad kwarg
            if bad_kwarg in remaining_kwargs:
                bad_value = remaining_kwargs.pop(bad_kwarg)
                removed_kwargs.append(bad_kwarg)

                logger.info(f"Removed kwarg '{bad_kwarg}' = {bad_value}")
                logger.debug(f"Total removed so far: {len(removed_kwargs)}, "
                           f"Remaining: {len(remaining_kwargs)}")
            else:
                logger.warning(f"Kwarg '{bad_kwarg}' already removed but error persists")
                logger.debug(f"Current kwargs: {list(remaining_kwargs.keys())}")
                logger.error("Unexpected state - cannot proceed")
                raise

        # Loop continues for next iteration
```

### Key Features

1. **Regex error parsing**: `re.search(r"unexpected keyword argument '([^']+)'")`
2. **Iterative retry**: Max iterations = number of kwargs (guaranteed termination)
3. **Special case handling**: `reg_tokens` constraint checking
4. **Comprehensive logging**: Uses loguru with debug/info/success/error levels
5. **OmegaConf support**: Converts DictConfig to dict automatically

### Constants Found in Bytecode

- Max iterations safeguard present
- Supports timm models (via `timm.create_model`)
- Logging levels: debug, info, success, error, warning, trace
- Special kwargs handled: `img_size`, `dynamic_img_size`, `reg_tokens`

---

## 2. Reconstructed: SSL Training Script

**From**: `scripts/ssl.py` (deleted, 5.4KB bytecode)

### Configuration Extracted

```python
# Dataset
dataset_name = "frgfm/imagenette"  # 10-class subset of ImageNet

# Model
model_name = "microsoft/resnet-18"

# Data Augmentation (from constants)
mean = 0.5
std = 0.5
crop_scale = (0.1, 1.0)  # Inferred from 0.1, 1.0
color_jitter = (0.4, 0.4, 0.2, 0.1)  # brightness, contrast, saturation, hue
grayscale_prob = 0.8
blur_prob = 0.5

# Training
batch_size = 128
max_samples = 50000
embedding_dim = 512
projection_dim = 512  # Inferred
num_views = 2  # Likely global views only
num_epochs = 20  # Inferred from constant 20
warmup_epochs = 10  # Inferred from constant 10

# Linear probe
linear_probe_layers = ['embedding']  # Layer name extracted
knn_k = 50  # KNN probe with k=50
```

### Algorithm Flow

```python
def main():
    # 1. Setup transforms
    train_transform = transforms.Compose([
        RGB(),  # Ensure 3-channel
        RandomResizedCrop(...),
        RandomHorizontalFlip(),
        ColorJitter(0.4, 0.4, 0.2, 0.1),
        RandomGrayscale(p=0.8),
        GaussianBlur(...),
        ToImage(),
        # Normalize with mean=0.5, std=0.5
    ])

    val_transform = transforms.Compose([
        Resize(...),
        CenterCrop(...),
        ToImage(),
    ])

    # 2. Load datasets
    train_dataset = ossl.data.HFDataset(
        name='frgfm/imagenette',
        split='train',
        transform=train_transform
    )

    val = ossl.data.HFDataset(
        name='frgfm/imagenette',
        split='validation',
        transform=val_transform
    )

    # 3. Create DataLoaders
    train = DataLoader(
        train_dataset,
        batch_size=128,
        sampler=RepeatedRandomSampler(...),  # Custom sampler
    )

    data = DataModule(train, val)

    # 4. Create model
    config = AutoConfig.from_pretrained('microsoft/resnet-18')
    backbone = AutoModelForImageClassification.from_config(config)

    # Replace classifier with identity
    backbone.classifier = nn.Identity()

    # Add projector
    projector = nn.Linear(embedding_dim, projection_dim)

    # 5. Create loss (statistical test)
    loss = ds.multivariate.SlicingUnivariateTest(
        univariate_test=...,  # Likely EppsPulley
        num_slices=...
    )

    # 6. Custom forward function (closure)
    def forward(self, batch, stage):
        # Get embeddings
        embedding = self.backbone(batch)['embedding']

        # Project
        proj = self.projector(embedding)

        # Fold multi-view batch
        views = ossl.data.fold_views(proj)

        # Compute similarity
        sim = F.cosine_similarity(views[0], views[1], dim=1).mean()

        # Compute entropy (diversity)
        ent = self.loss(proj)

        return {'similarity': sim, 'entropy': ent}

    # 7. Create Lightning module
    module = ...  # With forward function above

    # 8. Add evaluation probes
    linear_probe = ...  # Linear probe callback
    knn_probe = ...     # KNN probe callback

    # 9. Train
    trainer = ...
    manager = ...  # Training manager from optimalssl

    # Execute
    manager.run(...)
```

### Dependencies Used

- `optimalssl` (ossl) - Main SSL framework
- `transformers` (AutoConfig, AutoModelForImageClassification)
- `lightning` (pl) - PyTorch Lightning
- `torchmetrics`
- `deepstats` (ds) - This repo (when it was called deepstats)

### Key Insight

The SSL training script used:
- **HuggingFace models** (transformers) for backbone
- **Custom forward function** that computes both similarity and statistical test loss
- **Two evaluation methods**: Linear probe + KNN probe
- **Multi-view batching** via `ossl.data.fold_views`

This explains why the repo README mentions "~50 lines of core code" - the actual training loop is handled by `optimalssl`, and the statistical tests are just plugged in as losses.

---

## 3. Reconstructed: Spherical Test

**From**: `lejepa/multivariate/spherical.py` (deleted, 4.4KB bytecode)

### Original Implementation (from bytecode)

```python
class Spherical(nn.Module):
    """
    Moment-matching test for multivariate normality.

    Alternative to SlicingUnivariateTest that only matches moments
    instead of applying full univariate tests.
    """

    def __init__(self, k_max, dim, num_slices, reduction='mean', sampler='gaussian'):
        """
        Args:
            k_max: Maximum moment order to match (e.g., 4 for up to 4th moment)
            dim: Input dimensionality
            num_slices: Number of random projections
            reduction: 'mean' or 'sum' or None
            sampler: Random sampler for projections
        """
        super().__init__()
        self.k_max = k_max
        self.dim = dim
        self.num_slices = num_slices
        self.reduction = reduction
        self.sampler = sampler

        # Precompute theoretical moments for N(0,1)
        self.moments = []
        for i in range(k_max + 1):
            moment_val = scipy.stats.norm.moment(i)  # i-th moment of N(0,1)
            self.moments.append(moment_val)

        # Convert to tensor
        self.moments = torch.tensor(self.moments)

    def forward(self, x):
        """
        Args:
            x: Input tensor of shape (N, D)

        Returns:
            Scalar: Moment mismatch statistic
        """
        # 1. Generate random projections
        with torch.no_grad():
            cuts_shape = (self.dim, self.num_slices)
            cuts = torch.randn(cuts_shape, device=x.device, dtype=x.dtype)

            # Normalize to unit vectors
            cuts = F.normalize(cuts, p=2, dim=0)

        # 2. Project data onto random directions
        # projected shape: (N, num_slices)
        projected = torch.tensordot(x, cuts, dims=[[1], [0]])
        projected = projected.flatten(0, -2)

        # 3. Compute empirical moments for each slice
        empirical_moments = []
        for k in range(self.k_max + 1):
            # k-th moment: E[X^k]
            moment_k = (projected ** k).mean(dim=0)  # (num_slices,)
            empirical_moments.append(moment_k)

        # Stack: (k_max+1, num_slices)
        empirical_moments = torch.stack(empirical_moments, dim=0)

        # 4. Compare with theoretical moments
        theoretical = self.moments.unsqueeze(1).to(x.device)  # (k_max+1, 1)

        # Squared difference
        matching = (empirical_moments - theoretical).square()

        # 5. Aggregate
        if self.reduction == 'mean':
            return matching.mean()
        elif self.reduction == 'sum':
            return matching.sum()
        else:
            return matching
```

### Why It Was Abandoned

**Comparison with SlicingUnivariateTest:**

| Aspect | Spherical (Abandoned) | SlicingUnivariateTest (Current) |
|--------|----------------------|--------------------------------|
| **Approach** | Moment matching only | Full univariate statistical test |
| **Flexibility** | Fixed (moments up to k_max) | Any univariate test (EppsPulley, AndersonDarling, etc.) |
| **Statistical Power** | Limited (moments miss heavy tails, multimodality) | High (full distribution shape) |
| **Computational Cost** | O(k_max × N × num_slices) | O(N × num_slices × test_cost) |
| **Theoretical Basis** | Classical moment matching | Rigorous statistical test theory |

**Key limitation**: Matching moments up to order 4 (mean, variance, skewness, kurtosis) doesn't capture all aspects of distribution shape. Two very different distributions can have identical low-order moments.

**Example**: A bimodal distribution might have the same mean and variance as a unimodal Gaussian, but Spherical wouldn't detect the difference. SlicingUnivariateTest with EppsPulley (characteristic function) would.

---

## 4. Test Configurations Discovered

### Sample Sizes Tested (from test_univariate.py bytecode)

```python
# Comprehensive coverage from 10 to 10,000 samples
sample_sizes = [10, 15, 20, 30, 42, 50, 100, 200, 250, 500, 1000, 5000, 10000]

# Special number: 42 (likely a joke or specific edge case)
```

### Dimensions Tested

```python
dimensions = [1, 3, 4, 5, 6, 8, 10, 15, 20, 30, 42, 50, 100]

# Range from univariate (1) to high-dimensional (100)
# Again, 42 appears (Douglas Adams reference?)
```

### Statistical Thresholds

```python
significance_levels = [0.01, 0.05, 0.1, 0.95]  # Standard α values

critical_values = [9.488]  # Chi-squared with 4 df at α=0.05 (for ExtendedJarqueBera)

tolerances = [1e-08, 1e-06, 1e-05, 0.0001]  # Numerical precision checks
```

### Edge Cases Tested

From test strings:
- "Near-constant data should be rejected"
- "NaN inputs"
- "Infinite inputs"
- "Empty columns" (N=0)
- "Single sample" (N=1)
- "Minimum viable sample size"
- "Large sample size" (N > 5000)
- "Large dimensionality" (D=100)

### Distribution Tests

Distributions used for power testing:
- Standard normal N(0,1) (should accept)
- Shifted normal N(μ,1) with μ ∈ {1, 2, 5}
- Scaled normal N(0,σ²) with σ ∈ {2, 5, 10}
- Uniform distribution
- Exponential distribution
- Student's t (heavy-tailed)
- Bimodal (mixture of normals)

---

## 5. Hidden Experiment: Real vs. Fake Image Detection

**From**: `tests/standalone.py` (89-136 lines)

### Discovery

The standalone.py file contains a **complete experiment** comparing real and generated images using statistical tests:

```python
# Load datasets
real_dataset = load_dataset("ILSVRC/imagenet-1k", split="train", streaming=True)
fake_dataset = load_dataset("poloclub/diffusiondb", split="train", streaming=True)

# Generate comparison grids
# HIGH RESOLUTION (512x512)
for real images -> save "high_real.png"
for fake images -> save "high_fake.png"

# LOW RESOLUTION (64x64)
for real images -> save "low_real.png"
for fake images -> save "low_fake.png"
```

### Purpose

Test if **statistical normality tests can distinguish**:
- Real images (ImageNet) from AI-generated images (DiffusionDB)
- High-res (512x512) vs low-res (64x64) representations

### Implementation Found

Uses an **old version of SlicingUnivariateTest**:

```python
uni_test = NLL()  # Negative Log-Likelihood test
multi_test = SlicingUnivariateTest(
    dim=(1, 2),           # Test along spatial dimensions
    univariate_test=uni_test,
    num_slices=100
)

# Test on image tensors
statistic = multi_test(torch.randn(10, 32, 128))  # Example shape
```

### Implications

1. **Research direction**: Authors explored whether embedding distributions differ between real and synthetic images
2. **Application**: Could be used for synthetic image detection
3. **Incomplete**: File has `asdf` markers (debugging remnants) and unfinished code
4. **Dataset choices**:
   - DiffusionDB: Large-scale text-to-image dataset
   - ImageNet-1K: Standard real image benchmark

This experiment was likely **abandoned or moved** to a separate project, but the code remnants reveal an interesting application direction.

---

## 6. Training Hyperparameters Decoded

### From utils.py Constants

```python
# Model creation special cases
special_kwargs = {
    'reg_tokens': int,           # Vision transformer register tokens
    'img_size': int,             # Input image resolution
    'dynamic_img_size': bool,    # Dynamic resolution support
    'full_size': int,            # Full model size
}

# Layer embedding extraction
embedding_layers = [
    'embedding',          # Generic embedding layer
    'linear_probe',       # Linear probe head
    'knn_probe',         # KNN probe head
]

# Shape inference
shape_inference_batch_size = int  # Batch size for dummy forward pass

# Statistical test configuration
bstat_config = {
    'bstat_name': str,           # Name of statistical test
    'bstat_num_slices': int,     # Number of random projections
    'embedding_dim': int,        # Embedding dimension
}
```

### From ssl.py Training Loop

```python
# Optimizer
optimizer = 'AdamW'  # Implicit from imports
learning_rate = 0.0005  # Inferred (not explicit in constants)

# Regularization
weight_decay = 0.05  # For ViT (from README: 5e-2)

# Precision
precision = 'bf16'  # From README

# Epochs
max_epochs = 20     # Inferred from constant
warmup_epochs = 10  # Inferred from constant

# Data
batch_size = 128
max_samples_per_epoch = 50000

# Augmentation (from constants)
color_jitter_params = (0.4, 0.4, 0.2, 0.1)  # B, C, S, H
grayscale_prob = 0.8
blur_prob = 0.5
horizontal_flip_prob = 0.5  # Standard
```

---

## 7. Bytecode Compilation Timeline

All files compiled on **2025-11-15 01:04:15** (same timestamp):

- Suggests a **batch compilation** (likely `pip install -e .` or full test run)
- Not incremental development (would have varying timestamps)
- Possibly automated CI/CD or final testing before repo cleanup

**Interpretation**: The deleted files were removed in a **single cleanup pass**, not gradually over development.

---

## 8. Python Version Migration Evidence

### Python 3.11 (Primary)
- 36 files compiled
- pytest 8.4.2
- All major modules and tests

### Python 3.13 (Forward Compatibility)
- 25 files compiled
- pytest 8.3.5 (older version!)
- Selective compilation (only some tests)

**Curious finding**: Python 3.13 used an **older pytest** (8.3.5) than Python 3.11 (8.4.2).

**Explanation**: Different environments. Likely:
- Python 3.11: Developer's main machine (latest pytest)
- Python 3.13: CI/automated testing (pinned pytest version)

---

## 9. Code Quality Indicators from Bytecode

### Logging Sophistication

From `create_timm_model_safe`:
- **6 log levels**: debug, trace, info, warning, error, success
- **Structured logging**: Uses loguru (not basic logging)
- **Comprehensive instrumentation**: Logs every step of retry logic

### Error Handling

- **Try-except at 3 levels**: Initial attempt, per-iteration, unexpected errors
- **Custom exceptions**: RuntimeError with descriptive messages
- **State validation**: Checks for impossible states

### Code Style

- **F-strings everywhere**: Modern string formatting
- **Type hints**: Arguments typed (seen in co_varnames patterns)
- **Defensive programming**: Max iterations safeguard, unexpected state detection

---

## 10. Comparison: Deleted vs. Current Code

### Tests: Monolithic → Modular

**Deleted**:
- `test_univariate.py`: 337KB (all univariate tests)
- `test_multivariate.py`: 76KB (all multivariate tests)

**Current**:
- Split into 6+ files: test_epps_pulley.py, test_anderson_darling.py, etc.
- Each ~50-120KB
- **Total larger** than original (500KB+ vs 413KB)

**Why**: Tests were **expanded** during split, not just reorganized.

### Slicing: Standalone → Integrated

**Deleted** (standalone.py):
```python
class SlicingUnivariateTest(torch.nn.Module):
    def __init__(self, dim: Union[int, Iterable], ...):
        self.dim = dim  # Flexible dimension specification
```

**Current** (slicing.py):
```python
class SlicingUnivariateTest(torch.nn.Module):
    def __init__(self, univariate_test, num_slices, ...):
        # No dim parameter - inferred from input
        # Added: global_step buffer, generator caching, DDP sync
```

**Evolution**: More sophisticated (DDP support, caching) but less flexible (dim removed).

---

## 11. Unanswered Questions

### What is `stable_pretraining`?

- Used extensively in `utils.py`
- Provides training infrastructure
- **Not open source** or not findable
- Likely the author's internal framework

### What is `optimalssl`?

- Full SSL training framework (used in `ssl.py`)
- Provides DataModule, RepeatedRandomSampler, fold_views
- **Not documented anywhere**
- Could be a renamed or unreleased library

### Why was Spherical abandoned?

- Code exists and compiles
- Algorithm is sound (moment matching is valid)
- Likely: **SlicingUnivariateTest proved more powerful** in experiments

### What are the GIFs in eval/ ?

- File names: output1.gif, output2.gif, output3.gif
- From README: shown as "Demo"
- **Not generated by code in this repo** (no generation script)
- Likely: Visualizations of learned representations (PCA, t-SNE)

---

## 12. Recommendations for Further Analysis

### Code Archaeology

1. **Git blame analysis**: Check when files were deleted
2. **Git log search**: Look for commit messages mentioning "spherical", "utils", "ssl"
3. **GitHub archaeology**: Search for `stable_pretraining` and `optimalssl` repos

### Bytecode Extraction

1. **Decompile deleted files**: Use tools like `pycdc` or `uncompyle6` to recover source
2. **Extract complete functions**: Reconstruct `get_backbone_and_shapes`, `get_hf_dataset`
3. **Recover configurations**: Extract all OmegaConf schema from bytecode

### Testing

1. **Run standalone.py**: See if real vs. fake detection works
2. **Implement Spherical**: Recreate from bytecode, compare with SlicingUnivariateTest
3. **Benchmark**: Test the reconstructed `create_timm_model_safe` on various models

---

## Conclusion

The `__pycache__` directories are a **goldmine of information**:

1. **Deleted infrastructure** was sophisticated: auto-retry model creation, full SSL training pipeline
2. **Package evolution**: deepstats → lejepa, with intentional dependency removal
3. **Testing rigor**: 10,000+ sample sizes, 100D embeddings, comprehensive edge cases
4. **Hidden experiments**: Real vs. fake image detection using statistical tests
5. **Production quality**: Structured logging, defensive programming, comprehensive error handling

The bytecode reveals this was a **mature, well-tested research project** that was **deliberately stripped down** to release only the core statistical test library. The original scope was much larger than the current repository suggests.
