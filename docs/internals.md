# Internals

This document explains how the interesting parts work under the hood.

## 1. Random Slicing for Multivariate Testing

### Core Idea

Testing whether a high-dimensional distribution is multivariate Gaussian is hard. Testing whether a 1D distribution is Gaussian is easy (many classical tests exist). **Slicing** bridges the gap:

> If X ~ N(0, I_D) in D dimensions, then any 1D projection A^T X ~ N(0, 1) for unit vector A.
>
> Conversely, if "enough" random projections are all N(0,1), the original distribution is approximately isotropic Gaussian.

**Implementation** (lejepa/multivariate/slicing.py:119-154):

```python
def forward(self, x):
    # x: (N, D) embeddings
    # Generate K random unit vectors
    A = torch.randn(D, K, device=x.device, generator=self._generator)
    A /= A.norm(p=2, dim=0)  # Normalize to unit norm

    # Project embeddings onto random directions
    x_projected = x @ A  # (N, D) @ (D, K) = (N, K)

    # Apply univariate test to each of K projections
    stats = self.univariate_test(x_projected)  # (K,)

    # Aggregate
    return stats.mean()  # or stats.sum(), depending on reduction
```

**Why it works**:
1. Each column of `A` is a random direction in D-dimensional space
2. `x @ A[:, k]` is the projection of all N samples onto direction k
3. If x is truly N(0, I), each projection should be N(0, 1)
4. Univariate test detects deviations from N(0, 1) in each projection
5. Averaging over many random projections gives a robust multivariate test

**Optimization: Symmetry exploitation** (lejepa/univariate/epps_pulley.py:72-78):

The fast EppsPulley leverages that characteristic functions are symmetric:
```python
# Only compute for t ≥ 0 (linearly spaced points)
t = torch.linspace(0, t_max, n_points)

# Double the weights to account for t < 0 (by symmetry)
weights = torch.full((n_points,), 2 * dt)
weights[[0, -1]] = dt  # Half-weight at boundaries
```

This halves the number of integration points needed.

### Random Seed Synchronization for DDP

**Problem**: In distributed training, each GPU must use **identical** random projections. Otherwise, different ranks compute different losses and gradients diverge.

**Solution** (lejepa/multivariate/slicing.py:133-143):

```python
# Synchronize global_step across all ranks (take max)
global_step_sync = all_reduce(self.global_step.clone(), op="MAX")
seed = global_step_sync.item()

# Use synchronized seed for generator
g = self._get_generator(x.device, seed)
A = torch.randn(proj_shape, device=x.device, generator=g)

# Increment step for next call
self.global_step.add_(1)
```

**Why MAX**: If one rank has incremented `global_step` but another hasn't (due to timing), taking the max ensures all ranks converge to the furthest-ahead step. This prevents desynchronization.

**Generator caching**: A single `torch.Generator` is reused across calls, updated via `manual_seed()`. This avoids reallocating generators on every forward pass.

## 2. Epps-Pulley: Characteristic Function Test

### Mathematical Formulation

The Epps-Pulley test compares the **empirical characteristic function** of the data to the theoretical characteristic function of N(0,1).

For a sample X = {x₁, ..., xₙ}, the empirical characteristic function is:
```
φ̂(t) = (1/N) Σᵢ exp(i·t·xᵢ) = (1/N) Σᵢ [cos(t·xᵢ) + i·sin(t·xᵢ)]
```

For N(0,1), the theoretical characteristic function is:
```
φ₀(t) = exp(-t²/2)
```

The test statistic is:
```
T = N ∫ |φ̂(t) - φ₀(t)|² w(t) dt
```

where `w(t) = exp(-t²/2)` is a Gaussian weight function.

### Implementation Details (lejepa/univariate/epps_pulley.py:80-99)

**Precomputation** (in `__init__`):
```python
t = torch.linspace(0, t_max, n_points)  # Integration points
phi = exp(-t²/2)  # Theoretical CF (real part; imaginary part is 0 for symmetric)
weights = 2·dt·phi  # Integration weights with symmetry doubling
```

**Forward pass**:
```python
def forward(self, x):
    # x: (*, N, K) - batched samples across K slices
    x_t = x.unsqueeze(-1) * self.t  # Broadcast: (*, N, K, P) where P = n_points

    # Compute empirical CF (only real part needed due to mean centering assumption)
    cos_vals = torch.cos(x_t)  # Real part of e^(itx)
    sin_vals = torch.sin(x_t)  # Imaginary part of e^(itx)

    cos_mean = cos_vals.mean(-3)  # Average over N samples: (*, K, P)
    sin_mean = sin_vals.mean(-3)  # (*, K, P)

    # DDP: aggregate across ranks
    cos_mean = all_reduce(cos_mean)
    sin_mean = all_reduce(sin_mean)

    # Compute squared error: |φ̂(t) - φ₀(t)|²
    # φ₀(t) is real, so: |φ̂ - φ₀|² = (cos_mean - phi)² + sin_mean²
    err = (cos_mean - self.phi).square() + sin_mean.square()

    # Integrate: sum(err * weights)
    return (err @ self.weights) * N * self.world_size  # Scale by total samples
```

**Why this is efficient**:
- No complex number arithmetic (split into real/imaginary)
- Precomputed φ₀ and weights (no exp() in forward pass)
- Symmetry halves the number of points
- Vectorized over all K slices simultaneously

**Complexity**: O(N·K·P) where P = `n_points` (typically 17).

## 3. BHEP and Henze-Zirkler: Energy-Based Tests

### BHEP (Beta-Henze Energy Projection)

**Core idea**: Measure the "energy distance" between the empirical distribution of embeddings and a standard multivariate normal, using a Gaussian kernel.

**Statistic** (lejepa/multivariate/bhep.py:45-78):

```
T = (1/N²) Σᵢⱼ K(xᵢ, xⱼ) - 2/(N·c₁) Σᵢ K̃(xᵢ) + c₂
```

where:
- `K(xᵢ, xⱼ) = exp(-β²/2 · ||xᵢ - xⱼ||²)` (Gaussian kernel between samples)
- `K̃(xᵢ) = exp(-β²/(2+2β²) · ||xᵢ||²)` (Gaussian kernel with reference distribution)
- `c₁ = (1 + β²)^(D/2)` (normalization constant)
- `c₂ = 1/(1 + 2β²)^(D/2)` (constant term)
- `β` is the bandwidth parameter (controls kernel width)

**Implementation**:

```python
# Compute pairwise squared distances: ||xᵢ - xⱼ||²
pairwise_distances = -2 * x @ x.T + squared_norms.unsqueeze(1) + squared_norms.unsqueeze(0)
# Shape: (N, N)

# Left term: (1/N²) Σᵢⱼ exp(-β²/2 · ||xᵢ - xⱼ||²)
lhs = torch.exp(pairwise_distances * (-beta_squared / 2)).sum() / (N**2)

# Right term: 2/(N·c₁) Σᵢ exp(-β²/(2+2β²) · ||xᵢ||²)
scaling_factor = 2 / ((1 + beta_squared) ** (D / 2))
exponent = -beta_squared / (2 + 2 * beta_squared)
rhs = scaling_factor * torch.exp(squared_norms * exponent).sum() / N

# Constant
constant = 1 / ((1 + 2 * beta_squared) ** (D / 2))

# Final statistic
statistic = lhs - rhs + constant
```

**Trade-offs**:
- **Pros**: Direct multivariate test; no random projections; theoretically well-founded
- **Cons**: O(N²·D) memory and time; sensitive to bandwidth β

### HZ (Henze-Zirkler)

**Difference from BHEP**: HZ is BHEP with **automatic bandwidth selection**.

**Bandwidth rule** (lejepa/multivariate/hz.py:236-242):

```python
β = (1/√2) × [(2D + 1) × N / 4]^(1/(D+4))
```

This is the Henze-Zirkler optimal bandwidth, derived from asymptotic power analysis.

**Implementation** (lejepa/multivariate/hz.py:254-387):

```python
def forward(self, x):
    x = self.prepare_data(x)
    N, D = x.shape

    # Compute optimal bandwidth
    optimal_beta = self.compute_bandwidth(n_samples=N, n_dims=D)

    # Reuse BHEP computation with optimal bandwidth
    self._bhep.beta = optimal_beta  # Update internal BHEP instance
    statistic = self._bhep.forward(x)

    return statistic
```

**Why this matters**: No manual tuning of β. Just call `HZ()` and it adapts to your data dimensionality and sample size.

**Caveats**:
- Assumes data is centered (mean ≈ 0) for optimal power
- Warns if N < 10 (unreliable) or D/N > 0.1 (curse of dimensionality)

## 4. Distributed Training Support

### UnivariateTest: Statistic Aggregation

**Mechanism** (lejepa/univariate/base.py:24-35):

```python
def dist_mean(self, x):
    if is_dist_avail_and_initialized():
        torch.distributed.nn.functional.all_reduce(x, torch.distributed.ReduceOp.AVG)
    return x

@property
def world_size(self):
    if is_dist_avail_and_initialized():
        return dist.get_world_size()
    return 1
```

**Usage in EppsPulley**:
```python
cos_mean = all_reduce(cos_mean)  # Average across ranks
sin_mean = all_reduce(sin_mean)  # Average across ranks
# ... compute statistic ...
return statistic * N * self.world_size  # Scale by total samples
```

**What this does**:
- Each rank computes statistics on its local batch (N_local samples)
- `all_reduce(AVG)` averages statistics across all ranks
- Final statistic is scaled by `N_total = N_local * world_size`

**Why it's correct**: The statistic is a sample average; averaging across ranks and scaling by total sample count gives the same result as if all data were on one GPU.

### SlicingUnivariateTest: Seed Synchronization

Already covered above. Key point: **projections must be identical across ranks**.

## 5. Performance Hacks and Optimizations

### Precomputed Buffers

Many tests precompute expensive values and store them as buffers:

**Example: EppsPulley** (lejepa/univariate/epps_pulley.py:73-78):
```python
self.register_buffer("t", t)          # Integration points
self.register_buffer("phi", phi)      # exp(-t²/2)
self.register_buffer("weights", weights)  # dt·phi (with symmetry)
```

**Benefits**:
1. Values are computed once (in `__init__`), not every forward pass
2. Automatically moved to correct device via `.to(device)`
3. Included in state dict (can save/load)

**Trade-off**: Slight memory overhead, but negligible compared to model size.

### Pairwise Distance Broadcasting

**Naive approach** (O(N²·D) memory + O(N²·D) time):
```python
pairwise_dists = torch.zeros(N, N)
for i in range(N):
    for j in range(N):
        pairwise_dists[i, j] = ((x[i] - x[j]) ** 2).sum()
```

**Optimized approach** (lejepa/multivariate/bhep.py:59-62):
```python
# Using: ||xᵢ - xⱼ||² = ||xᵢ||² + ||xⱼ||² - 2·xᵢᵀxⱼ
squared_norms = x.square().sum(dim=1)  # (N,) - O(N·D)
pairwise_distances = (
    -2 * x @ x.T  # (N, N) matrix multiply - O(N²·D)
    + squared_norms.unsqueeze(1)  # Broadcasting
    + squared_norms.unsqueeze(0)
)
```

**Why faster**:
- Matrix multiply `x @ x.T` is highly optimized (BLAS/cuBLAS)
- Broadcasting `squared_norms` is O(N²) memory copy (fast)
- No Python loops

### Symmetry Exploitation in Integration

**Epps-Pulley optimization**: Characteristic functions are even functions (symmetric around t=0). The integral from -∞ to ∞ equals twice the integral from 0 to ∞:

```python
# Instead of integrating from -t_max to +t_max (2P points):
t = torch.linspace(-t_max, t_max, 2*n_points)  # ❌ Slow

# Integrate from 0 to t_max and double the weight:
t = torch.linspace(0, t_max, n_points)  # ✓ Fast
weights = 2 * dt * phi  # Account for negative t
```

This halves the number of `cos()` and `sin()` evaluations.

## 6. Numerical Stability Considerations

### Handling Small Variances

**ExtendedJarqueBera** (lejepa/univariate/jarque_bera.py:169):
```python
std = var.sqrt().clamp(min=1e-8)  # Prevent division by zero
skewness = ((x - mean) / std).pow(3).mean(dim=0)
```

**Why**: If variance is near zero (constant embeddings), division by `std` explodes. Clamping to a minimum prevents NaN/Inf.

### Exponential Underflow

**BHEP** (lejepa/multivariate/bhep.py:65):
```python
lhs = torch.exp(pairwise_distances * (-beta_squared / 2)).sum() / (N**2)
```

If `beta_squared` is large or distances are large, the exponent can be very negative (e.g., -1000), causing underflow to 0. This is **intentional**: distant points contribute negligible weight to the kernel sum.

PyTorch's `exp()` handles underflow gracefully (returns 0, not NaN).

### Gradient Clipping

**Not implemented in tests**. If you need gradient clipping, apply it externally:

```python
loss = loss_fn(embeddings)
loss.backward()
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
optimizer.step()
```

## 7. Abstractions: Clean vs. Pragmatic

### Clean: UnivariateTest Base Class

Provides a **consistent interface** for all 1D tests:
- Input shape: `(*, N, K)`
- Output shape: `(*, K)`
- Helpers: `prepare_data()`, `dist_mean()`, `world_size`

**Extension pattern**:
```python
class MyTest(UnivariateTest):
    def forward(self, x):
        x = self.prepare_data(x)  # Sort if needed
        # Compute statistic
        stat = ...
        return self.dist_mean(stat)  # Sync across DDP
```

This makes it **trivial to add new tests**: just implement `forward()`, and you get DDP support for free.

### Pragmatic: BHEP Instance Reuse in HZ

HZ doesn't reimplement BHEP's statistic; it **reuses** a BHEP instance and updates its bandwidth:

```python
class HZ(MultivariatetTest):
    def __init__(self):
        super().__init__()
        self._bhep = BHEP(beta=1.0)  # Dummy initial bandwidth

    def forward(self, x):
        optimal_beta = self.compute_bandwidth(N, D)
        self._bhep.beta = optimal_beta  # Mutate internal state
        return self._bhep.forward(x)
```

**Why this is pragmatic**:
- Avoids code duplication (BHEP logic is ~40 lines)
- Slightly ugly (mutating `self._bhep.beta` is a side effect)
- But: simple, fast, and works

### Ugly but Pragmatic: Dual EppsPulley Classes

There are **two classes named `EppsPulley`** in the same file (lejepa/univariate/epps_pulley.py:16 and :102). The second definition **overwrites** the first in the module namespace.

**Why this exists**:
- The first (fast) version was added later
- The second (slow) version was kept for backward compatibility or comparison
- Both are exported in `__init__.py` (lejepa/univariate/__init__.py:9): `EppsPulley, EppsPulley`

**Result**: Only the second (slow) class is actually accessible via `lejepa.univariate.EppsPulley`.

**Fix would be**: Rename the fast version to `FastEppsPulley` or remove the slow version. But as-is, the code works if you use the intended (first) definition directly.

This is **technical debt** but not critical.

## 8. What's Actually Fast vs. What's Slow

**Fast** (O(N·D·K) or better):
- SlicingUnivariateTest: O(N·D·K) for projection, O(N·K·P) for univariate test
  - Example: N=256, D=512, K=1024, P=17 → ~2M operations
- ExtendedJarqueBera: O(N·D) (just moment computation)
- VCReg: O(N·D) (mean + variance)

**Medium** (O(N²·D)):
- BHEP: O(N²·D) for pairwise distances, O(N²) for kernel sum
  - Example: N=256, D=512 → 256²·512 = 33M operations + 65K kernel evals
- HZ: Same as BHEP (just adds bandwidth calculation)
- COMB: Same as BHEP

**Slow** (O(N²·D) + complex operations):
- Second EppsPulley (slow version): Uses complex numbers, no symmetry optimization

**Memory**:
- SlicingUnivariateTest: O(N·D + D·K) (embeddings + projection matrix)
- BHEP/HZ/COMB: O(N²) (pairwise distance matrix) ← **bottleneck for large batches**

**Rule of thumb**:
- For N < 500: BHEP/HZ are fine
- For N > 500: Use SlicingUnivariateTest (scales much better)
- For N > 5000: You may need to subsample or use gradient accumulation

## 9. When Tests Might Fail Silently

### 1. Non-centered embeddings

Most tests (especially BHEP/HZ) assume **mean ≈ 0**. If your embeddings have a strong mean (e.g., all positive), the test may not detect non-Gaussianity correctly.

**Solution**: Center embeddings before testing:
```python
embeddings = embeddings - embeddings.mean(dim=0, keepdim=True)
loss = loss_fn(embeddings)
```

Or use ExtendedJarqueBera, which explicitly tests for zero mean.

### 2. Degenerate embeddings (all constant)

If `embeddings[i, j] = c` for all i, j, the variance is zero. Tests like Jarque-Bera divide by standard deviation, which causes NaN.

**Mitigation**: Most tests clamp `std` to a minimum (e.g., 1e-8), returning a large (but finite) statistic.

### 3. Batch size = 1

With N=1, sample statistics are undefined (can't estimate variance, skewness, etc.). Most tests will return NaN or a degenerate value.

**Solution**: Ensure `batch_size ≥ 2` (preferably ≥ 20 for robust statistics).

### 4. Slice reduction = None with external aggregation

If you set `reduction=None` and forget to aggregate:
```python
loss_fn = SlicingUnivariateTest(ep, num_slices=1024, reduction=None)
stats = loss_fn(embeddings)  # (1024,) tensor
stats.backward()  # ❌ Error: can't backprop a non-scalar
```

**Fix**: Always aggregate before backprop:
```python
loss = stats.mean()
loss.backward()  # ✓
```
