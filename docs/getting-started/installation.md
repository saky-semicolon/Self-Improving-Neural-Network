# Installation

## System Requirements

Before installing Self-Improving Neural Networks, ensure your system meets the following requirements:

### Hardware Requirements
- **GPU**: NVIDIA GPU with CUDA support (recommended)
- **RAM**: Minimum 8GB, recommended 16GB+
- **Storage**: At least 10GB free space for datasets and models

### Software Requirements
- **Python**: 3.8 or higher
- **Operating System**: Linux, macOS, or Windows
- **CUDA**: 11.0+ (for GPU acceleration)

## Installation Methods

### Method 1: Using pip (Recommended)

The easiest way to install the framework:

```bash
pip install self-improving-nn
```

For the latest development version:

```bash
pip install git+https://github.com/self-improving-nn/self-improving-nn.git
```

### Method 2: From Source

For development or customization:

```bash
# Clone the repository
git clone https://github.com/self-improving-nn/self-improving-nn.git
cd self-improving-nn

# Install in development mode
pip install -e .

# Install with development dependencies
pip install -e ".[dev]"
```

### Method 3: Using Docker

For containerized deployment:

```bash
# Pull the official image
docker pull selfimprovingnn/framework:latest

# Run with GPU support
docker run -it --gpus all selfimprovingnn/framework:latest

# Or build from source
docker build -t self-improving-nn .
```

### Method 4: Using Conda

Create a conda environment:

```bash
# Create environment
conda create -n self-improving-nn python=3.9
conda activate self-improving-nn

# Install PyTorch with CUDA
conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia

# Install the framework
pip install self-improving-nn
```

## Verification

Verify your installation:

```python
import self_improving_nn
print(f"Self-Improving NN version: {self_improving_nn.__version__}")

# Check CUDA availability
import torch
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"CUDA devices: {torch.cuda.device_count()}")
```

Expected output:
```
Self-Improving NN version: 0.1.0
CUDA available: True
CUDA devices: 1
```

## Dependencies

### Core Dependencies
The framework automatically installs these essential packages:

- `torch>=1.13.0` - Deep learning framework
- `torchvision>=0.14.0` - Computer vision utilities
- `numpy>=1.21.0` - Numerical computing
- `scikit-learn>=1.1.0` - Machine learning utilities
- `hydra-core>=1.2.0` - Configuration management
- `omegaconf>=2.2.0` - Configuration framework

### Optional Dependencies

Install additional features as needed:

```bash
# For explainability features
pip install self-improving-nn[explainability]

# For advanced optimization
pip install self-improving-nn[advanced]

# For audio processing
pip install self-improving-nn[audio]

# For NLP features
pip install self-improving-nn[nlp]

# All optional dependencies
pip install self-improving-nn[all]
```

## Development Setup

For contributors and developers:

### 1. Fork and Clone
```bash
git clone https://github.com/yourusername/self-improving-nn.git
cd self-improving-nn
```

### 2. Install Development Dependencies
```bash
pip install -e ".[dev]"
```

### 3. Install Pre-commit Hooks
```bash
pre-commit install
```

### 4. Run Tests
```bash
pytest tests/
```

## Troubleshooting

### Common Issues

#### CUDA Out of Memory
```python
# Reduce batch size or use CPU
device = "cpu"  # or "cuda" with smaller batches
```

#### Import Errors
```bash
# Reinstall with force
pip install --force-reinstall self-improving-nn
```

#### Version Conflicts
```bash
# Create clean environment
conda create -n clean-env python=3.9
conda activate clean-env
pip install self-improving-nn
```

### Getting Help

If you encounter issues:

1. Check the [FAQ](../development/faq.md)
2. Search [GitHub Issues](https://github.com/self-improving-nn/self-improving-nn/issues)
3. Join our [Discord](https://discord.gg/self-improving-nn)
4. Create a [new issue](https://github.com/self-improving-nn/self-improving-nn/issues/new)

## What's Next?

After successful installation:

1. **[Quick Start](quickstart.md)** - Run your first model
2. **[Architecture Overview](architecture.md)** - Understand the framework
3. **[Configuration Guide](../user-guide/configuration.md)** - Customize your setup
4. **[Tutorials](../tutorials/meta-learning.md)** - Step-by-step learning

---

!!! tip "Performance Tips"
    - Use GPU acceleration when available
    - Install from conda-forge for better dependency resolution
    - Consider using Docker for reproducible environments
    - Monitor memory usage with large models

!!! warning "Version Compatibility"
    - Python 3.7 and below are not supported
    - CUDA versions below 11.0 may have compatibility issues
    - Windows users may need Visual Studio Build Tools
