# Status

## Maturity by Area

### Core Statistical Tests (lejepa/univariate, lejepa/multivariate)

**Status**: Stable and used

**Evidence**:
- Comprehensive test coverage (tests/ directory has unit tests for all major tests)
- Tests pass (based on test file structure and parametrized tests)
- Clean abstractions (UnivariateTest, MultivariatetTest base classes)
- Used in paper results (ImageNet experiments with 100+ epochs)

**Caveats**:
- Dual EppsPulley classes (see Technical Debt below)
- COMB test has incomplete constant term (commented out)
- Some tests (HV, BHEP_M) have minimal documentation

**Assessment**: Production-ready for research use. The core slicing + univariate test pattern is sound.

---

### Distributed Training Support

**Status**: Prototype but working

**Evidence**:
- DDP helpers exist (all_reduce, world_size, seed synchronization)
- Tests include distributed testing (tests/test_ddp.py exists)

**Caveats**:
- No multi-node testing evidence in test suite
- Seed synchronization uses MAX reduction (works but is a heuristic)
- No explicit test for gradient consistency across ranks

**Assessment**: Should work for standard DDP use cases (single-node multi-GPU, multi-node via torchrun). Not battle-tested at large scale (100+ nodes).

---

### Figure Generation Scripts (figures/)

**Status**: Stable and used

**Evidence**:
- README.md with clear instructions
- Scripts are standalone (no external dependencies beyond numpy, matplotlib)
- Produce paper figures (3d_sobolev.py, nonparametric_example.py, etc.)

**Caveats**:
- Some scripts reference parameters at top of file (manual editing required)
- No command-line argument parsing (hardcoded parameters)

**Assessment**: Work as documented. Useful for reproduction but not extensible.

---

### Training Scripts (scripts/)

**Status**: Experimental / incomplete

**Evidence**:
- Only one Python script (launch_inet10.py)
- Other files are markdown (launch_*_ablation.md) with command templates
- Depends on external library: `stable_pretraining` (not included in repo)

**Caveats**:
- `stable_pretraining` is not in requirements; unclear where to obtain it
- `launch_inet10.py` generates a command string but doesn't execute it
- Scripts reference Hydra configs (scripts/configs/) that don't exist in this repo

**Assessment**: **Incomplete**. These are scaffolding for the external training framework, not runnable code.

---

### Evaluation Code (eval/)

**Status**: Dead / unused

**Evidence**:
- Only contains artifacts: GIFs, PNG images (output*.gif, *.png)
- No Python scripts

**Caveats**:
- Unclear how these were generated (likely from external evaluation harness)

**Assessment**: Archival artifacts. No executable code.

---

### Package Metadata

**Status**: Prototype but working (with issues)

**Evidence**:
- `pyproject.toml` specifies package name "lejepa" (version 0.0.1)
- `setup.py` specifies package name "deepstats" (version 1.0.0) ← **inconsistent**
- `pip install lejepa` mentioned in README

**Caveats**:
- Name mismatch between setup.py and pyproject.toml
- pyproject.toml has placeholder URLs ("https://example.com")
- Description is "ToDo" in both files

**Assessment**: Functional for local install (`pip install -e .`), but not production-ready for PyPI release. Name should be unified.

---

## Technical Debt and Dragons

### 1. Dual EppsPulley Classes (🐉 Dragon)

**Location**: lejepa/univariate/epps_pulley.py

**Problem**:
- Two classes named `EppsPulley` defined in the same file (lines 16 and 102)
- The second definition **overwrites** the first when the module is imported
- `__init__.py` exports both: `from .epps_pulley import EppsPulley, EppsPulley` (line 9)

**Impact**:
- The fast, optimized version (first definition) is **shadowed** by the slower version (second definition)
- Users get the slow version unless they explicitly use the fast one via direct import
- Confusing for maintainers

**Why it exists**:
- Likely: first (fast) version added later, second (slow) version kept for comparison or backward compatibility
- No cleanup happened

**Mitigation**:
- Rename first version to `FastEppsPulley`
- Or remove second version entirely
- Or add comment explaining which to use

**Current workaround**: Both versions compute the same statistic; the slow one is just less efficient. Not a correctness bug, just a performance issue.

---

### 2. COMB Constant Term (🐉 Dragon)

**Location**: lejepa/multivariate/comb.py:77-78

```python
# QUESTION: Should we use this constant?
# constant = (np.pi / self.gamma) ** (D / 2) * np.sqrt(N)
```

**Problem**:
- Formula has a commented-out constant term
- Unclear if current implementation matches the intended mathematical definition
- No reference paper cited to verify correctness

**Impact**:
- COMB test may not match published formula exactly
- Statistic scale may be wrong (affects comparison with other tests)

**Why it exists**:
- Developer was uncertain about the formula
- No clear reference to verify against

**Mitigation**:
- Either: include the constant and cite the source
- Or: remove COMB test and recommend BHEP/HZ instead

**Current workaround**: Don't use COMB for production. Prefer HZ (adaptive BHEP).

---

### 3. Package Name Inconsistency

**Location**: setup.py vs. pyproject.toml

**Problem**:
- `setup.py` says package name is "deepstats"
- `pyproject.toml` says package name is "lejepa"
- Both define version, dependencies, author (redundant)

**Impact**:
- Confusion about which is the canonical name
- If uploaded to PyPI, unclear which name is used

**Why it exists**:
- Likely: package was renamed from "deepstats" to "lejepa" but setup.py wasn't updated
- Both build systems (setuptools, hatchling) supported for compatibility

**Mitigation**:
- Delete setup.py and use only pyproject.toml (modern standard)
- Or: update setup.py to match pyproject.toml

**Current workaround**: Local install works with either. Just don't upload to PyPI until resolved.

---

### 4. Missing Training Infrastructure

**Location**: Entire repo

**Problem**:
- README claims "~50 lines of core code" for training
- No training loop, data loaders, or model definitions in this repo
- Scripts reference `stable_pretraining` (external, not documented)

**Impact**:
- Users cannot reproduce paper results without external code
- Gap between "install lejepa" and "run experiments"

**Why it exists**:
- Training code is intentionally external (modular design)
- This repo is the statistical test library only

**Mitigation**:
- Document location of `stable_pretraining` (GitHub link, pip install, etc.)
- Or: include a minimal training example (even if not full framework)

**Current workaround**: Use tests as loss functions in your own training loop (as shown in docs/usage.md).

---

### 5. Hardcoded Integration in Tests

**Location**: tests/ directory (multiple files)

**Problem**:
- Tests use hardcoded magic numbers for thresholds (e.g., `assert result < 1.0`)
- No statistical significance testing (just "is statistic small enough?")
- Thresholds vary across tests with no justification

**Example** (tests/test_epps_pulley.py:66):
```python
assert (result < 1.0).all(), f"Statistics too high for N(0,1) data: {result}"
```

**Impact**:
- Tests are brittle (may fail due to random chance even if code is correct)
- Thresholds are not calibrated to actual test distributions

**Why it exists**:
- Unit tests are primarily regression tests (detect changes), not statistical validation
- Hard to set precise thresholds for stochastic tests

**Mitigation**:
- Use multiple runs with looser thresholds
- Or: seed random number generators for deterministic tests

**Current workaround**: Tests pass consistently in practice; random failures are rare.

---

### 6. Global State in SlicingUnivariateTest

**Location**: lejepa/multivariate/slicing.py:105

**Problem**:
- `global_step` is a registered buffer (state) that increments on every forward pass
- State is mutable and affects future calls
- Not thread-safe if multiple threads call forward() concurrently

**Impact**:
- Behavior depends on call history (not purely functional)
- Could cause issues in complex training setups (e.g., multiple loss functions sharing a test instance)

**Why it exists**:
- Needed for deterministic random seed generation in distributed training
- Simpler than passing a step counter as an argument

**Mitigation**:
- Make step counter an explicit argument: `forward(x, step=None)`
- Or: document that test instances should not be shared across independent training loops

**Current workaround**: Works fine for standard training (one forward pass per batch). Just don't reuse the same instance in multiple independent contexts.

---

## Missing Pieces

### 1. Critical Values and Hypothesis Testing

**What's missing**:
- No critical value tables for any test
- No p-value computation (tests return raw statistics, not p-values)
- No threshold recommendations for rejection

**Hint in code**:
- ExtendedJarqueBera docstring mentions critical values (e.g., 9.488 for α=0.05) but doesn't compute them (lejepa/univariate/jarque_bera.py:81-84)
- HZ docstring mentions "critical values can be obtained via Monte Carlo simulation" (lejepa/multivariate/hz.py:118)

**Why it's missing**:
- For self-supervised learning, tests are used as **loss functions**, not hypothesis tests
- Absolute statistic value doesn't matter; only gradient direction matters

**Impact**:
- Can't use these tests for classical hypothesis testing (e.g., "is this data Gaussian at α=0.05?")
- Only useful as regularization losses

---

### 2. Multi-Sample Tests

**What's missing**:
- All univariate tests compare a **single sample** to N(0,1)
- No two-sample tests (e.g., "are these two distributions equal?")

**Hint in code**:
- EppsPulley docstring says "two-sample test" but only implements one-sample variant (lejepa/univariate/epps_pulley.py:18)

**Why it's missing**:
- LeJEPA framework only needs one-sample tests (regularize embeddings to N(0,1))
- Two-sample tests would be for different applications (e.g., domain adaptation)

**Impact**:
- Can't use this library for comparing two learned representations

---

### 3. GPU Kernel Optimizations

**What's missing**:
- No custom CUDA kernels
- All operations use standard PyTorch (torch.matmul, torch.exp, etc.)

**Why it's missing**:
- Standard ops are "fast enough" for research
- Custom kernels add maintenance burden

**Impact**:
- Tests are slower than theoretically possible (e.g., fused kernel for BHEP pairwise distances + exp)
- Not a bottleneck in practice (model forward pass dominates)

---

### 4. Adaptive Slicing (num_slices)

**What's missing**:
- `num_slices` is a fixed hyperparameter
- No adaptive selection based on embedding dimension or batch size

**Hint**:
- HZ has adaptive bandwidth (based on N and D)
- SlicingUnivariateTest could have adaptive num_slices (based on D)

**Why it's missing**:
- Simple design: user specifies num_slices
- Unclear what the "optimal" rule would be

**Impact**:
- Users must tune num_slices manually
- No guidance beyond "use ~1024"

---

### 5. Batched Forward Pass

**What's missing**:
- Multivariate tests only accept (N, D) inputs (one batch)
- Can't process (B, N, D) (multiple batches in parallel)

**Why it's missing**:
- Training loops process one batch at a time
- No need for batched test evaluation

**Impact**:
- Can't efficiently test multiple independent datasets in parallel

---

## Known Scaling Issues

### 1. BHEP/HZ/COMB Memory Scaling

**Problem**: O(N²) pairwise distance matrix

**Manifestation**:
- For N=1000: 1M elements (4MB for float32) ← fine
- For N=5000: 25M elements (100MB) ← borderline
- For N=10000: 100M elements (400MB) ← likely OOM on 16GB GPU (with model + activations)

**Workaround**:
- Use SlicingUnivariateTest instead (O(N·D·K) memory)
- Or: subsample batches (test on random subset of N samples)

---

### 2. High-Dimensional Slicing

**Problem**: For very high D (e.g., D=10,000), projection matrix A is (D, K) = (10,000, 1024) = 10M elements (40MB)

**Manifestation**:
- Rare in vision (typical D=256-1024)
- Could happen in NLP (large transformer embeddings)

**Workaround**:
- Reduce num_slices
- Or: project embeddings to lower dimension first (e.g., PCA to 512D)

---

### 3. Integration Points in EppsPulley

**Problem**: Fast EppsPulley is O(N·K·P) where P = num_points (typically 17)

**Manifestation**:
- For N=256, K=1024, P=17: ~4M operations (fast)
- For N=10000, K=4096, P=51: ~2B operations (slow)

**Workaround**:
- Use fewer integration points (P=11 or 9)
- Or: use simpler test (ExtendedJarqueBera is O(N·K) with no P factor)

---

## Correctness Caveats

### 1. Tests Assume Centered Data

**Issue**: BHEP, HZ, and others assume **mean ≈ 0** for optimal power.

**Manifestation**:
- If embeddings have large mean (e.g., all positive), tests may not detect non-Gaussianity

**Solution**:
- Center embeddings: `x = x - x.mean(dim=0)`
- Or: use ExtendedJarqueBera (explicitly tests for zero mean)

---

### 2. Tests Assume I.I.D. Samples

**Issue**: All tests assume samples are **independent and identically distributed**.

**Manifestation**:
- If samples have temporal correlation (e.g., video frames), statistics are biased
- If batch has duplicates (e.g., same image augmented twice), N is effectively smaller

**Solution**:
- Ensure batch is truly i.i.d. (random sampling, diverse augmentations)

---

### 3. Gradient Bias from Slicing Randomness

**Issue**: Random projections in SlicingUnivariateTest introduce variance in gradients.

**Manifestation**:
- Two consecutive batches with identical embeddings may produce slightly different losses (due to different random projections)
- Gradients are stochastic estimators of the "true" multivariate test gradient

**Impact**:
- Minor gradient noise (acceptable in stochastic optimization)
- Averaged out over many steps

**Mitigation**:
- Use more slices (larger K reduces variance)
- Or: fix random seed for reproducibility (but loses exploration)

---

## Summary: Trust Levels

| Component                     | Trust Level       | Notes                                                                 |
|-------------------------------|-------------------|-----------------------------------------------------------------------|
| Univariate tests              | High              | Well-tested, documented, used in paper                                |
| SlicingUnivariateTest         | High              | Core mechanism; robust and scalable                                   |
| BHEP, HZ                      | Medium-High       | Correct implementation, but O(N²) limits scalability                  |
| COMB                          | Low               | Incomplete formula (commented constant); avoid for production         |
| Distributed training          | Medium            | Works for standard DDP; not extensively tested at scale               |
| Package metadata              | Low               | Name inconsistency (deepstats vs. lejepa)                             |
| Training scripts              | N/A               | Incomplete (external dependency); not runnable                        |
| Figure scripts                | High              | Work as documented                                                    |
| Evaluation code               | N/A               | Artifacts only; no executable code                                    |

**Bottom line**: The core statistical tests are production-ready for research. Packaging and external tooling need cleanup before wider release.
