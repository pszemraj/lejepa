# Usage

## Minimal Example

The smallest working example using the core SIGReg (Sketched Isotropic Gaussian Regularization) loss:

```python
import torch
import lejepa

# Create a univariate test
univariate_test = lejepa.univariate.EppsPulley(num_points=17)

# Wrap it for multivariate use via random slicing
loss_fn = lejepa.multivariate.SlicingUnivariateTest(
    univariate_test=univariate_test,
    num_slices=1024
)

# Generate some embeddings (normally from your model)
embeddings = torch.randn(256, 512)  # (batch_size=256, embed_dim=512)

# Compute loss
loss = loss_fn(embeddings)

# Backpropagate
loss.backward()

print(f"Loss: {loss.item():.6f}")
```

**Expected output**: A scalar loss value. For random N(0,1) embeddings, the loss should be close to 0 (typically < 0.01). For non-Gaussian embeddings, it will be higher.

## Typical Workflow: Self-Supervised Training

**Note**: This repo does not include training infrastructure. The following shows how to integrate LeJEPA tests into your own training loop.

```python
import torch
import torch.nn as nn
import lejepa

# 1. Define your model (e.g., ViT encoder)
class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        # Your architecture here (e.g., from timm)
        self.backbone = ...  # ViT, ResNet, ConvNeXt, etc.
        self.projector = nn.Linear(768, 512)  # Map to embedding space

    def forward(self, x):
        features = self.backbone(x)
        embeddings = self.projector(features)
        return embeddings

# 2. Instantiate model and loss
model = Encoder().cuda()
optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=5e-2)

# SIGReg loss
univariate_test = lejepa.univariate.EppsPulley(num_points=17)
sigreg_loss = lejepa.multivariate.SlicingUnivariateTest(
    univariate_test=univariate_test,
    num_slices=1024,
    reduction="mean"
).cuda()

# 3. Training loop
for epoch in range(100):
    for batch_idx, images in enumerate(dataloader):
        images = images.cuda()

        # Forward pass
        embeddings = model(images)

        # Compute SIGReg loss (regularize to N(0,1))
        loss = sigreg_loss(embeddings)

        # Optional: scale by hyperparameter λ
        lambda_sigreg = 0.01
        total_loss = lambda_sigreg * loss

        # Backward pass
        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()

        if batch_idx % 100 == 0:
            print(f"Epoch {epoch}, Batch {batch_idx}, Loss: {loss.item():.6f}")
```

**Multi-view setup** (as described in the paper README):

```python
import torchvision.transforms as T

# Data augmentation (2 global + 6 local views)
global_transform = T.Compose([
    T.RandomResizedCrop(224, scale=(0.3, 1.0)),
    T.RandomHorizontalFlip(),
    T.ColorJitter(0.4, 0.4, 0.2, 0.1),
    T.RandomGrayscale(p=0.2),
    T.GaussianBlur(kernel_size=23, sigma=(0.1, 2.0)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

local_transform = T.Compose([
    T.RandomResizedCrop(98, scale=(0.05, 0.3)),
    # ... same augmentations as global ...
])

# Generate views
def get_views(image):
    global_views = [global_transform(image) for _ in range(2)]
    local_views = [local_transform(image) for _ in range(6)]
    return global_views + local_views  # List of 8 views

# Training loop with views
for images in dataloader:
    views = [get_views(img) for img in images]
    all_views = torch.stack([v for img_views in views for v in img_views])  # (batch*8, C, H, W)

    embeddings = model(all_views.cuda())  # (batch*8, embed_dim)
    loss = sigreg_loss(embeddings)
    # ... backprop as above ...
```

## Configuration and Customization

### Choosing a univariate test

Different tests have different computational costs and sensitivities:

```python
# Fast: Epps-Pulley (characteristic function, ~O(N·K·P) where P=integration points)
ep = lejepa.univariate.EppsPulley(t_max=3.0, n_points=17, integration="trapezoid")

# Medium: Anderson-Darling (EDF-based)
ad = lejepa.univariate.AndersonDarling()

# Medium: Jarque-Bera (moment-based)
jb = lejepa.univariate.ExtendedJarqueBera()

# Simple: VCReg (variance + covariance only)
vc = lejepa.univariate.VCReg()

# Then wrap in SlicingUnivariateTest
loss_fn = lejepa.multivariate.SlicingUnivariateTest(ep, num_slices=1024)
```

**Paper default**: `EppsPulley(num_points=17)` with `num_slices=1000-1024`.

### Tuning num_slices

Trade-off between **accuracy** (more slices = better multivariate test power) and **speed** (more slices = more compute).

```python
# Fast but less accurate
loss_fn = lejepa.multivariate.SlicingUnivariateTest(ep, num_slices=128)

# Balanced (paper default)
loss_fn = lejepa.multivariate.SlicingUnivariateTest(ep, num_slices=1024)

# Slow but high-fidelity
loss_fn = lejepa.multivariate.SlicingUnivariateTest(ep, num_slices=4096)
```

**Rule of thumb**: `num_slices ≈ embedding_dim` works well. For 512-dim embeddings, 512-1024 slices is reasonable.

### Using reduction modes

```python
# Mean (default): average statistic across slices (returns scalar)
loss_fn = lejepa.multivariate.SlicingUnivariateTest(ep, num_slices=1024, reduction="mean")

# Sum: sum statistics (higher magnitude; may need smaller λ)
loss_fn = lejepa.multivariate.SlicingUnivariateTest(ep, num_slices=1024, reduction="sum")

# None: return per-slice statistics (shape: (num_slices,))
# Useful for debugging or computing custom aggregations
loss_fn = lejepa.multivariate.SlicingUnivariateTest(ep, num_slices=1024, reduction=None)
stats = loss_fn(embeddings)  # shape: (1024,)
loss = stats.mean()  # or stats.max(), or custom weighting
```

### Using direct multivariate tests (no slicing)

BHEP and HZ compute statistics directly on (N, D) embeddings without random projections:

```python
# BHEP: manual bandwidth parameter
bhep = lejepa.multivariate.BHEP(beta=0.1)
loss = bhep(embeddings)  # embeddings: (N, D)

# HZ: automatic bandwidth (Henze-Zirkler rule)
hz = lejepa.multivariate.HZ()
loss = hz(embeddings)  # No tuning needed

# COMB: combination kernel
comb = lejepa.multivariate.COMB(gamma=0.1)
loss = comb(embeddings)
```

**Trade-off**: These are O(N²·D) in time and memory (pairwise distances). Slicing is O(N·D·K) and scales better for large batches.

### Clipping small statistics

Useful to ignore negligible deviations (noise reduction):

```python
loss_fn = lejepa.multivariate.SlicingUnivariateTest(
    univariate_test=ep,
    num_slices=1024,
    clip_value=0.01  # Set stats < 0.01 to 0
)
```

## Distributed Training

Tests support PyTorch DDP out of the box:

```python
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

# Initialize DDP
dist.init_process_group(backend='nccl')
rank = dist.get_rank()

# Wrap model in DDP
model = Encoder().cuda(rank)
model = DDP(model, device_ids=[rank])

# Loss function (no DDP wrapper needed)
loss_fn = lejepa.multivariate.SlicingUnivariateTest(
    lejepa.univariate.EppsPulley(num_points=17),
    num_slices=1024
).cuda(rank)

# Training loop (same as single-GPU)
for images in dataloader:
    embeddings = model(images.cuda(rank))
    loss = loss_fn(embeddings)  # Automatically syncs across ranks
    loss.backward()
    optimizer.step()
```

**What's synchronized**:
1. **Random projection seeds** (in SlicingUnivariateTest): All ranks use identical projections
2. **Statistics aggregation** (in UnivariateTest): Statistics are averaged across ranks via `all_reduce`

## Running Tests

The repo includes comprehensive unit tests. To run them:

```bash
cd /path/to/lejepa
pytest tests/
```

**Specific test suites**:

```bash
# Test a specific univariate test
pytest tests/test_epps_pulley.py -v

# Test multivariate tests
pytest tests/test_bhep.py -v
pytest tests/test_hz.py -v

# Run only fast tests (marked with @pytest.mark.unit)
pytest tests/ -m unit

# Run with detailed output
pytest tests/ -v --tb=short
```

**Note**: Tests are CPU-only by default. Some tests explicitly set `torch.set_default_device("cpu")` to avoid GPU dependencies.

## Running Figure Generation Scripts

Standalone scripts to reproduce paper figures:

```bash
cd figures/

# Figure 1: Bound constant
python bound_constant.py
# Output: bound_constant.pdf

# Figure 2: Sobolev spheres
python 3d_sobolev.py
# Output: 3d_sphere_0.png, 3d_sphere_1.png, 3d_sphere_2.png

# Figure 3: Nonparametric example
python nonparametric_example.py
# Output: 2d_slicing_dim_*_N_*_slices_*.pdf

# Teaser manifold visualization
python teaser_manifold.py
```

These are self-contained; edit parameters at the top of each script to vary sample size, dimensionality, etc.

## Limits and Edge Cases

### Known constraints

1. **Batch size**: Univariate tests need `N ≥ 1` sample. Multivariate tests (BHEP, HZ) work best with `N ≥ 20`.
   - Very small batches (`N < 10`) may produce noisy statistics.
   - SlicingUnivariateTest is robust to smaller batches.

2. **Embedding dimensionality**: SlicingUnivariateTest requires `D ≥ 1`. No upper limit, but memory usage is O(N·D·num_slices).
   - For `D > 10,000`, consider reducing `num_slices` or using BHEP/HZ directly.

3. **Sequence length**: Tests operate on **pooled embeddings** (one vector per sample). If you have sequence data (e.g., from a transformer), you must pool first:
   ```python
   # Example: ViT with CLS token
   cls_tokens = model(images)[:, 0, :]  # (batch, seq_len, dim) -> (batch, dim)
   loss = loss_fn(cls_tokens)

   # Example: Mean pooling
   mean_pooled = model(images).mean(dim=1)  # (batch, seq_len, dim) -> (batch, dim)
   loss = loss_fn(mean_pooled)
   ```

4. **Memory for pairwise tests**: BHEP, HZ, COMB compute O(N²) pairwise distances. For `N > 5000`, you may OOM on 16GB GPUs.
   - Solution: Use SlicingUnivariateTest (O(N·D·K) memory) or subsample batches.

### Sharp edges

1. **Two EppsPulley classes**: There are two implementations in `lejepa/univariate/epps_pulley.py`. The first (line 16) is the fast version used by default. The second (line 102) is an older, slower implementation. Both are exported; use the first one.

2. **Integration point parity**: The fast EppsPulley requires `n_points` to be odd (asserted at line 66). This is due to the symmetry optimization. Passing an even number will raise an assertion error.

3. **Clip value interactions**: If `clip_value` is too high (e.g., `clip_value=1.0`), nearly all statistics may be clipped to 0, resulting in `loss=0` and no gradient. Use small values (0.01-0.1) or None.

4. **COMB constant term**: The COMB test (lejepa/multivariate/comb.py:78) has a commented-out constant term. The current implementation may not match the paper formula exactly. Use BHEP or HZ for production.

5. **No automatic scaling**: Tests return raw statistics (not normalized by embedding dimension). You may need to scale the loss by a hyperparameter λ depending on your setup:
   ```python
   total_loss = 0.01 * sigreg_loss(embeddings)  # λ = 0.01
   ```

### Flags that do nothing / incomplete features

- **`sorted` flag in UnivariateTest**: Set to `True` to skip sorting in `forward()` (assumes pre-sorted input). Rarely used; most tests sort internally.
- **`sampler` parameter in SlicingUnivariateTest**: Currently only `"gaussian"` is implemented. Other samplers are not available.

## Debugging Tips

### Check if embeddings are Gaussian

```python
import matplotlib.pyplot as plt

embeddings = model(images).detach().cpu().numpy()  # (N, D)

# Plot histogram of first dimension
plt.hist(embeddings[:, 0], bins=50)
plt.title("Embedding dimension 0")
plt.show()

# Should look Gaussian with mean ≈ 0, std ≈ 1
print(f"Mean: {embeddings[:, 0].mean():.3f}")
print(f"Std: {embeddings[:, 0].std():.3f}")
```

### Per-slice statistics

```python
loss_fn = lejepa.multivariate.SlicingUnivariateTest(
    ep, num_slices=1024, reduction=None  # Return all slices
)
stats = loss_fn(embeddings)  # (1024,)

print(f"Min stat: {stats.min().item():.6f}")
print(f"Max stat: {stats.max().item():.6f}")
print(f"Mean stat: {stats.mean().item():.6f}")

# Plot distribution of statistics
import matplotlib.pyplot as plt
plt.hist(stats.cpu().numpy(), bins=50)
plt.title("Distribution of slice statistics")
plt.show()
```

### Test on known Gaussian data

```python
# Generate N(0,1) embeddings (should give low loss)
gaussian_embeddings = torch.randn(256, 512).cuda()
loss_gaussian = loss_fn(gaussian_embeddings)
print(f"Gaussian loss: {loss_gaussian.item():.6f}")  # Should be < 0.01

# Generate non-Gaussian embeddings (should give high loss)
uniform_embeddings = torch.rand(256, 512).cuda()  # Uniform [0,1]
loss_uniform = loss_fn(uniform_embeddings)
print(f"Uniform loss: {loss_uniform.item():.6f}")  # Should be > 0.1
```

If the test doesn't distinguish these, something is wrong.
