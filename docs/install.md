# Installation

## Minimal CPU-Only Setup

For CPU-only environments or quick testing, install PyTorch with CPU support:

```bash
# Install ninja (improves PyTorch build performance)
pip install ninja

# Install PyTorch CPU-only version
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Install lejepa from source
git clone https://github.com/rbalestr-lab/lejepa.git
cd lejepa
pip install -e .
```

**What this installs**:
- PyTorch (CPU-only, no CUDA)
- torchvision (for data transforms if you build your own training loop)
- lejepa package and dependencies (numpy, loguru, pytest)

**Verify installation**:

```bash
python -c "import lejepa; print(lejepa.__version__)"
# Should print: No version info (0.0.1 from pyproject.toml)

python -c "import lejepa; print(dir(lejepa.univariate))"
# Should list: EppsPulley, AndersonDarling, etc.
```

---

## Standard GPU Setup

For training on CUDA GPUs:

```bash
# Install ninja
pip install ninja

# Install PyTorch with CUDA support (check pytorch.org for your CUDA version)
# Example for CUDA 11.8:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# Install lejepa from source
git clone https://github.com/rbalestr-lab/lejepa.git
cd lejepa
pip install -e .
```

**CUDA version selection**:
- Check your CUDA version: `nvcc --version` or `nvidia-smi`
- Visit https://pytorch.org/get-started/locally/ and select your CUDA version
- Common options:
  - CUDA 11.8: `--index-url https://download.pytorch.org/whl/cu118`
  - CUDA 12.1: `--index-url https://download.pytorch.org/whl/cu121`

**Verify GPU support**:

```bash
python -c "import torch; print(torch.cuda.is_available())"
# Should print: True

python -c "import torch; print(torch.cuda.get_device_name(0))"
# Should print your GPU name, e.g., "NVIDIA A100-SXM4-40GB"
```

---

## From PyPI (if available)

**Note**: As of the repo snapshot, the package is version 0.0.1 and may not be on PyPI. The README mentions `pip install lejepa`, but this has not been verified.

If the package is published:

```bash
pip install lejepa
```

Otherwise, install from source as shown above.

---

## Dependencies

### Required (from pyproject.toml)

- **Python** ≥ 3.8
- **torch**: PyTorch (≥1.10 recommended, though not enforced in pyproject.toml)
- **numpy**: For numerical operations in some tests
- **loguru**: Logging library (imported but not heavily used in core tests)
- **pytest**: For running unit tests

### Optional

- **torchvision**: Only needed if you build your own data pipeline (transforms, datasets)
- **matplotlib**: For figure generation scripts (figures/ directory)
- **scipy**: Only used in some unit tests for reference comparisons (not in core library)

---

## Hardware Assumptions

### Compute

- **CPU**: Works on any x86_64 or ARM CPU (via PyTorch CPU builds)
- **GPU**: Tested on NVIDIA GPUs (CUDA required). No special GPU features needed (no mixed-precision in test code, though training uses bf16).
- **TPU/MPS**: Not tested, but standard PyTorch ops should work

### Memory

- **Minimal**: Core tests can run on 4GB RAM (CPU) or 8GB VRAM (GPU)
- **Recommended**:
  - For training: 16GB+ VRAM (to fit model + embeddings + pairwise matrices for BHEP/HZ)
  - For large batches (N > 1000): 32GB+ VRAM

---

## Environment Variables

**None required** by the lejepa library itself.

**For distributed training** (optional):

Standard PyTorch DDP environment variables:

- `RANK`: Current process rank (set by torchrun or SLURM)
- `WORLD_SIZE`: Total number of processes
- `MASTER_ADDR`, `MASTER_PORT`: Coordinator address (for multi-node)
- `LOCAL_RANK`: GPU index on current node

These are automatically set if you launch with `torchrun`:

```bash
torchrun --nproc_per_node=4 train.py  # 4 GPUs on one node
```

**For debugging**:

- `CUDA_VISIBLE_DEVICES`: Restrict which GPUs are visible to PyTorch
  ```bash
  CUDA_VISIBLE_DEVICES=0,1 python train.py  # Only use GPUs 0 and 1
  ```

---

## Installing Development Dependencies

If you plan to run tests or modify the code:

```bash
# Clone repo
git clone https://github.com/rbalestr-lab/lejepa.git
cd lejepa

# Install in editable mode with dev dependencies
pip install -e .
pip install pytest scipy matplotlib  # Additional test/figure deps

# Run tests
pytest tests/ -v
```

**Test dependencies** (from test files):
- pytest
- scipy (for reference implementations in some tests)
- numpy
- torch

---

## Platform-Specific Notes

### Linux (Ubuntu/Debian)

Most common platform for ML research. Should work out of the box.

```bash
# If you get errors about missing libraries:
sudo apt-get update
sudo apt-get install build-essential python3-dev
```

### macOS

PyTorch supports Apple Silicon (M1/M2) via MPS backend:

```bash
# Install PyTorch with MPS support
pip install torch torchvision

# Verify MPS availability
python -c "import torch; print(torch.backends.mps.is_available())"
```

**Caveat**: Distributed training (DDP) may not work on macOS. Use single-GPU or CPU mode.

### Windows

PyTorch on Windows works but is less tested in the ML research community.

```bash
# Use Anaconda or Miniconda for easier setup
conda install pytorch torchvision pytorch-cuda=11.8 -c pytorch -c nvidia

# Then install lejepa
pip install -e .
```

**Caveat**: Some tests may assume Unix-like paths (`/tmp/`, etc.). Most core functionality should work.

---

## Docker Setup (Optional)

For reproducible environments:

```dockerfile
FROM pytorch/pytorch:2.0.1-cuda11.7-cudnn8-runtime

# Install dependencies
RUN pip install ninja numpy loguru pytest

# Clone and install lejepa
WORKDIR /workspace
RUN git clone https://github.com/rbalestr-lab/lejepa.git
WORKDIR /workspace/lejepa
RUN pip install -e .

# Verify
RUN python -c "import lejepa; import torch; print('LeJEPA installed, CUDA:', torch.cuda.is_available())"
```

Build and run:

```bash
docker build -t lejepa:latest .
docker run --gpus all -it lejepa:latest bash
```

---

## Troubleshooting

### "No module named 'lejepa'"

**Cause**: Package not installed or not in Python path.

**Fix**:
```bash
# Install from source
cd /path/to/lejepa
pip install -e .

# Or add to PYTHONPATH (temporary fix)
export PYTHONPATH=/path/to/lejepa:$PYTHONPATH
```

### "CUDA out of memory"

**Cause**: Batch size too large for your GPU.

**Fix**:
- Reduce batch size
- Use SlicingUnivariateTest instead of BHEP/HZ (lower memory usage)
- Use gradient accumulation (split batch across multiple forward/backward passes)

### "torch.distributed not available"

**Cause**: Trying to use DDP features without `torch.distributed` installed.

**Fix**:
- Tests degrade gracefully (check `is_dist_avail_and_initialized()` in code)
- If you don't need DDP, this is not an error
- If you do need DDP, ensure PyTorch was built with distributed support:
  ```bash
  python -c "import torch; print(torch.distributed.is_available())"
  # Should print: True
  ```

### "AssertionError: n_points must be odd"

**Cause**: Passing even `n_points` to EppsPulley.

**Fix**:
```python
# Use odd number
test = EppsPulley(n_points=17)  # ✓
test = EppsPulley(n_points=16)  # ✗ AssertionError
```

### Dual EppsPulley classes issue

**Cause**: Two classes with same name in epps_pulley.py.

**Current behavior**: Importing `lejepa.univariate.EppsPulley` gives the second (slower) definition.

**Workaround**: The slow version still works; it's just less efficient. No action needed unless you profile and find it's a bottleneck.

---

## Version Requirements

From pyproject.toml and code inspection:

| Dependency | Minimum Version | Recommended | Notes |
|------------|-----------------|-------------|-------|
| Python     | 3.8             | 3.9+        | f-strings, type hints used extensively |
| PyTorch    | 1.10            | 2.0+        | Code uses `torch.distributed.nn`, buffers |
| NumPy      | (any)           | 1.20+       | Used for basic array ops |
| loguru     | (any)           | Latest      | Imported but not critical |
| pytest     | (any)           | Latest      | For running tests |

**Not enforced in pyproject.toml**: The `dependencies` list in pyproject.toml doesn't specify version constraints for PyTorch. This is intentional (to avoid conflicts with user's PyTorch installation).

---

## Building from Source (Advanced)

If you want to build a wheel for distribution:

```bash
cd lejepa

# Install build tools
pip install build

# Build wheel
python -m build

# Output: dist/lejepa-0.0.1-py3-none-any.whl
```

Install the wheel:

```bash
pip install dist/lejepa-0.0.1-py3-none-any.whl
```

---

## Next Steps After Installation

1. **Verify installation**: Run a minimal example (see docs/usage.md)
2. **Run tests**: `pytest tests/` to ensure everything works
3. **Explore examples**: Check docs/usage.md for training loop integration
4. **Generate figures**: Try `python figures/bound_constant.py` to test end-to-end

---

## Known Installation Issues

1. **Package name confusion**: `setup.py` says "deepstats" but `pyproject.toml` says "lejepa". Installing via `pip install -e .` uses pyproject.toml (lejepa). No functional impact.

2. **Missing stable_pretraining**: Scripts reference this external library. Not needed for core functionality (only for full training replication). No installation instructions available.

3. **No version metadata**: `lejepa.__version__` is not defined. Version is in pyproject.toml but not exposed programmatically.
