# __pycache__ Forensic Analysis

This document analyzes the compiled Python bytecode (.pyc files) found in the repository's `__pycache__` directories to understand what was actually executed in this fork, including deleted files that left bytecode artifacts.

## Summary

**What we found:**
- 4 source files were deleted but their compiled .pyc files remain
- Code was executed with both Python 3.11 and Python 3.13
- Two different pytest versions were used (8.3.5 and 8.4.2)
- Original development was done on a different machine (`/private/home/rbalestriero/`)
- The package was renamed from "deepstats" to "lejepa" (evidence in file paths)

---

## Deleted Files (Source Missing, Bytecode Present)

### 1. **lejepa/utils.py** (27KB compiled)

**Original path:** `/private/home/rbalestriero/code/lejepa/lejepa/utils.py`

**Purpose:** Training infrastructure and model utilities

**Functions discovered:**

1. **`create_timm_model_safe(model_name, kwargs_dict)`**
   - Creates timm models with automatic parameter filtering
   - Iteratively removes unsupported kwargs when model creation fails
   - Uses regex to parse error messages and identify bad parameters
   - Variables: `max_iterations`, `removed_kwargs`, `match`, `bad_kwarg`, `bad_value`
   - Docstring excerpt: *"Creates a timm model instance with automatic parameter filtering and validation. This function provides robust model creation by automatically detecting and removing unsupported keyword a..."*

2. **`get_bstat(cfg)`**
   - Creates statistical test instances (the loss functions in this repo)
   - Variables: `ds` (deepstats), `test`, `loss`
   - Takes a config object and returns a test instance

3. **`get_backbone_and_shapes(cfg, embedding_layers_to_return, shape_inference_batch_size)`**
   - Creates model backbone and infers embedding shapes
   - Variables: `spt` (stable_pretraining), `timm`, `inspect`, `logger`, `backbone`, `embedding_source`, `wrapped_backbone`, `dummy_input`, `output_shape`, `embedding_shapes`
   - Handles missing kwargs for model initialization
   - Uses dummy input to infer output shapes

4. **`get_hf_dataset(name, train_transform, test_transform, **kwargs)`**
   - Loads HuggingFace datasets
   - Variables: `datasets`, `combine`, `validation`, `train_dataset`, `class_label`, `num_classes`, `ConcatDataset`, `extra`, `val_dataset`
   - Supports combining multiple datasets

5. **`names_shapes_to_callbacks(module, callback_name, shapes, names, num_classes, lr, weight_decay, optimizer_name)`**
   - Creates PyTorch Lightning callbacks for linear probing
   - Defines inner functions: `modular_agg(x, mode)`, `modular_noagg(x, mode)`
   - Defines inner class: `MyModule(agg, linear, names)`
   - Sets up optimizer and scheduler
   - Variables: `torchmetrics`, `partial`, `torchvision`, `callbacks`, `lr_name`, `preprocess`, `layers`, `optimizer`, `sched`

**Dependencies imported:**
- `torch`, `typing.Dict`, `typing.Tuple`, `typing.Any`
- `timm` (model library)
- `re` (regex for error parsing)
- `typing.Optional`, `typing.Union`
- `omegaconf.DictConfig`, `omegaconf.OmegaConf`
- `loguru.logger`
- `stable_pretraining` as `spt` ← **External dependency, not in this repo**

**Why this matters:** This was the **glue code** connecting the statistical tests to actual model training. Without this file, users can't reproduce the training setup described in the paper. The tests are just loss functions; this file wired them into a training loop.

---

### 2. **lejepa/multivariate/spherical.py** (4.4KB compiled)

**Original path:** `/private/home/rbalestriero/code/deepstats/deepstats/multivariate/spherical.py`

**Note:** File path says **"deepstats"** not "lejepa" - evidence of package rename.

**Purpose:** Spherical test for multivariate normality (alternative to slicing)

**Class discovered:**

**`Spherical(k_max, dim, num_slices, reduction, sampler)`**
- `__init__(self, k_max, dim, num_slices, reduction, sampler)`:
  - Initializes moments up to order `k_max`
  - Variables: `moments`, loop variable `i`, `moment_val`

- `forward(self, x)`:
  - Variables: `cut_dims`, `cuts_shape`, `cuts`, `projected`, `k`, `moments`, `matching`
  - Uses random projections (similar to SlicingUnivariateTest)
  - Compares empirical moments to theoretical Gaussian moments
  - List comprehension at line 38 (likely projecting data)

**Dependencies:**
- `torch`
- `typing.Iterable`, `typing.Union`
- `numpy` as `np`
- `scipy.stats.norm`
- `nn.Module` (base class)

**Why deleted:** Likely superseded by `SlicingUnivariateTest` (more flexible, can use any univariate test). Spherical test is a specialized variant that only matches moments.

---

### 3. **scripts/ssl.py** (5.4KB compiled)

**Original path:** `/private/home/rbalestriero/code/deepstats/scripts/ssl.py`

**Purpose:** Self-supervised learning training script

**Function discovered:**

**`main()`**
- Variables:
  - `mean`, `std`: Normalization parameters
  - `train_transform`, `val_transform`: Data augmentation pipelines
  - `train_dataset`, `val`: Datasets
  - `data`: Data module
  - `forward`: Custom forward function (closure)
  - `config`: Configuration object
  - `backbone`, `projector`: Model components
  - `loss`: Statistical test (SIGReg loss)
  - `module`: Lightning module
  - `linear_probe`, `knn_probe`: Evaluation probes
  - `trainer`: PyTorch Lightning trainer
  - `manager`: Training manager (from `optimalssl`)

- Inner function **`forward(self, batch, stage)`**:
  - Variables: `proj`, `views`, `sim`, `ent`
  - Processes multi-view batches
  - Computes projections, similarity, and entropy

**Dependencies:**
- `optimalssl` as `ossl` ← **External dependency**
- `torch`
- `transformers.AutoModelForImageClassification`, `transformers.AutoConfig`
- `lightning` as `pl` (PyTorch Lightning)
- `optimalssl.data.transforms`
- `torchmetrics`
- `deepstats` as `ds` ← **This repo, when it was called "deepstats"**

**Why deleted:** This was a **complete training script** using external frameworks (`optimalssl`, likely the author's own SSL framework). Removed to make the repo a standalone statistical test library without external dependencies.

---

### 4. **tests/test_base.py** (4.2KB compiled)

**Original path:** Unknown (only Python 3.13 version exists)

**Purpose:** Base test functionality (likely tests for `UnivariateTest` and `MultivariatetTest` base classes)

**Why deleted:** Possibly merged into other test files or deemed redundant.

---

### 5. **tests/test_univariate.py** (337KB compiled!)

**Original path:** Unknown

**Purpose:** Comprehensive univariate test suite

**Note:** This is the **largest compiled test file** (337KB for Python 3.11 version, 11KB for Python 3.13). The huge size suggests:
- Hundreds of parametrized tests
- Multiple test classes
- Extensive test coverage

**Why deleted:** Likely split into separate files:
- `test_epps_pulley.py` (119KB)
- `test_anderson_darling.py` (76KB)
- `test_jarque_bera.py` (100KB)
- `test_shapiro_wilk.py` (113KB)
- `test_cramer_von_mises.py` (64KB)
- `test_watson.py` (31KB)

The total of these individual files (~500KB) exceeds the original, suggesting tests were expanded as they were split.

---

### 6. **tests/test_multivariate.py** (76KB compiled)

**Original path:** Unknown

**Purpose:** Multivariate test suite

**Why deleted:** Likely split into:
- `test_bhep.py` (73KB)
- `test_hz.py` (107KB)

Again, the split files are larger than the original, suggesting expansion.

---

## Python Versions Used

### Python 3.11
- Used for most development and testing
- pytest version: **8.4.2**
- Files compiled:
  - All main library code (`lejepa/`, `lejepa/univariate/`, `lejepa/multivariate/`)
  - All major tests (test_anderson_darling, test_bhep, test_epps_pulley, test_hz, test_jarque_bera, test_shapiro_wilk, test_watson, test_cramer_von_mises, test_ddp, test_utils)
  - Deleted file: `utils.py`, `spherical.py`

### Python 3.13
- Used for some testing (possibly CI or newer environment)
- pytest version: **8.3.5** (older than 3.11's pytest 8.4.2 - suggests different machines)
- Files compiled:
  - Core library code (`__init__.py` files, base classes)
  - Select tests: `test_base.py`, `test_multivariate.py`, `test_univariate.py`, `test_preference.py`
  - Deleted file: `ssl.py`, `spherical.py`, `slice_test.py`

**Interpretation:** Primary development was on Python 3.11. Python 3.13 testing was lighter (fewer compiled files), possibly automated CI or a developer testing forward compatibility.

---

## Missing Test File: slice_test.py

**Path:** `lejepa/multivariate/slice_test.cpython-313-pytest-8.3.5.pyc` (1.7KB)

**Note:** This is a **pytest test file** (notice `-pytest-8.3.5` in filename), not a module.

**Purpose:** Tests for `SlicingUnivariateTest` class (the primary multivariate approach)

**Why missing:** Content was likely moved into `test_hz.py` or another multivariate test file.

---

## Original Development Environment

Based on file paths in .pyc files:

**Developer:** `rbalestriero` (Randall Balestriero, first author)

**Machine path:** `/private/home/rbalestriero/code/`

**Project names:**
- `lejepa/` - Current package name
- `deepstats/` - **Original package name** (before rename to "lejepa")

**Evidence:**
- `spherical.py` compiled from: `/private/home/rbalestriero/code/deepstats/deepstats/multivariate/spherical.py`
- `ssl.py` compiled from: `/private/home/rbalestriero/code/deepstats/scripts/ssl.py`
- `utils.py` compiled from: `/private/home/rbalestriero/code/lejepa/lejepa/utils.py`

**Timeline reconstruction:**
1. Project started as "deepstats" (generic statistical tests)
2. Renamed to "lejepa" (LeJEPA paper-specific)
3. Files like `spherical.py` and `ssl.py` were developed under "deepstats"
4. `utils.py` was developed under "lejepa"
5. External dependencies (`stable_pretraining`, `optimalssl`) were stripped out
6. Monolithic test files split into per-test files

---

## What Was Actually Executed

### Tests Run (from .pyc evidence):

**Python 3.11 + pytest 8.4.2:**
- ✓ `test_anderson_darling.py` (76KB)
- ✓ `test_bhep.py` (73KB)
- ✓ `test_cramer_von_mises.py` (64KB)
- ✓ `test_ddp.py` (3.4KB) ← Distributed training tests
- ✓ `test_epps_pulley.py` (119KB) - Most complex test
- ✓ `test_hz.py` (107KB)
- ✓ `test_jarque_bera.py` (100KB)
- ✓ `test_multivariate.py` (76KB, deleted)
- ✓ `test_preference.py` (9KB)
- ✓ `test_shapiro_wilk.py` (113KB)
- ✓ `test_univariate.py` (337KB, deleted) - Largest test file
- ✓ `test_utils.py` (60KB)
- ✓ `test_watson.py` (31KB)

**Python 3.13 + pytest 8.3.5:**
- ✓ `test_base.py` (4.2KB, deleted)
- ✓ `test_multivariate.py` (4.7KB, deleted)
- ✓ `test_preference.py` (8.3KB)
- ✓ `test_univariate.py` (11KB, deleted)
- ✓ `slice_test.py` (1.7KB, deleted) - Likely for SlicingUnivariateTest

### Modules Imported:

**From core library:**
- All univariate tests: EppsPulley, AndersonDarling, CramerVonMises, ShapiroWilk, Watson, ExtendedJarqueBera, VCReg, Entropy, Moments, NLL
- All multivariate tests: SlicingUnivariateTest, BHEP, HZ, COMB, HV, BHEP_M
- Deleted: Spherical (replaced by SlicingUnivariateTest)

**External (from deleted files):**
- `stable_pretraining` (spt) - Training framework (not in repo)
- `optimalssl` (ossl) - SSL framework (not in repo)
- `timm` - Model architectures
- `omegaconf` - Configuration management
- `loguru` - Logging
- `transformers` - HuggingFace models
- `lightning` (PyTorch Lightning) - Training framework

---

## Implications for Documentation

### What This Tells Us:

1. **Missing training infrastructure is real**: `utils.py` and `ssl.py` were the bridge between tests and actual training. Without them, users can't train models using this repo alone.

2. **External dependencies were intentionally removed**: The code originally depended on:
   - `stable_pretraining` (author's framework)
   - `optimalssl` (SSL library)
   - These are not documented anywhere because they were stripped out

3. **Package was renamed**: "deepstats" → "lejepa"
   - Explains the inconsistency between `setup.py` (says "deepstats") and `pyproject.toml` (says "lejepa")
   - `setup.py` was never updated after the rename

4. **Tests were refactored**: Monolithic test files were split into per-test files for better organization

5. **Spherical test was abandoned**: Replaced by the more flexible `SlicingUnivariateTest` approach

6. **DDP tests exist**: `test_ddp.py` confirms distributed training support was tested

---

## Recommendations

### For docs/status.md:

Add section:
> **Deleted Infrastructure**
>
> The following files existed during development but were removed before release:
> - `lejepa/utils.py`: Training utilities (timm model creation, dataset loading, linear probe setup)
> - `scripts/ssl.py`: Complete SSL training script using external frameworks
> - `lejepa/multivariate/spherical.py`: Moment-matching multivariate test (superseded by SlicingUnivariateTest)
>
> These files depended on external packages not included in this repo:
> - `stable_pretraining`: Author's training framework
> - `optimalssl`: SSL library
>
> Without these files, this repo provides **statistical tests only**, not a complete training pipeline.

### For docs/install.md:

Add warning:
> **Note**: The .pyc files in `__pycache__` directories reference deleted files (`utils.py`, `ssl.py`) and external dependencies (`stable_pretraining`, `optimalssl`) that are not available. These are artifacts from the original development environment and can be ignored. The current repo is a standalone statistical test library.

### For docs/architecture.md:

Add historical note:
> **Historical note**: This package was originally named "deepstats" (evidence in .pyc file paths and setup.py). It was renamed to "lejepa" for the paper release. The name inconsistency between `setup.py` and `pyproject.toml` is a remnant of this transition.

---

## Technical Details

### .pyc File Structure (Python 3.11)

```
Magic number: a70d0d0a  (Python 3.11)
Bit field: 00000000     (PEP 552: hash-based or timestamp-based)
Timestamp: varies       (when .py was last modified)
Code object: marshalled bytecode
```

### File Size Correlation

Largest compiled tests = most complex:
1. `test_univariate.py` - 337KB (deleted, split)
2. `test_epps_pulley.py` - 119KB
3. `test_shapiro_wilk.py` - 113KB
4. `test_hz.py` - 107KB
5. `test_jarque_bera.py` - 100KB

This matches the complexity in the source code (extensive parametrized tests, docstrings, multiple test classes).

---

## Conclusion

The `__pycache__` directories reveal:
- This fork is a **stripped-down** version of a larger training framework
- Original code (`deepstats`) had full SSL training capabilities
- The rename to "lejepa" was accompanied by removal of external dependencies
- Tests were extensively run (both Python 3.11 and 3.13)
- DDP support was tested (`test_ddp.py`)
- The `Spherical` test was an experimental approach that was abandoned

**Bottom line**: The repository as it exists today is the "core" statistical test library extracted from a larger project. The deleted files (`utils.py`, `ssl.py`, `spherical.py`) are the "scaffolding" that was removed to create a standalone, dependency-free package.
