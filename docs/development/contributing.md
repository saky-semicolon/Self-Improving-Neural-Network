# Contributing to Self-Improving Neural Networks

We welcome contributions from the community! This guide will help you get started with contributing to the Self-Improving Neural Networks framework.

## 🤝 Ways to Contribute

### 🐛 Bug Reports
Found a bug? Help us improve by reporting it:
- Check existing issues first
- Provide detailed reproduction steps
- Include system information and error logs
- Use the bug report template

### ✨ Feature Requests  
Have an idea for a new feature?
- Check if it's already been requested
- Explain the use case and motivation
- Provide implementation suggestions if possible
- Use the feature request template

### Documentation
Improve our documentation:
- Fix typos and grammar errors
- Add examples and tutorials
- Improve API documentation
- Translate documentation

### Code Contributions
Contribute code improvements:
- Bug fixes
- New features
- Performance optimizations
- Code quality improvements

## Development Setup

### Prerequisites

- **Python 3.8+** 
- **Git**
- **CUDA-capable GPU** (recommended)

### Fork and Clone

1. Fork the repository on GitHub
2. Clone your fork locally:

```bash
git clone https://github.com/yourusername/self-improving-nn.git
cd self-improving-nn
```

### Development Environment

#### Option 1: Virtual Environment

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install in development mode
pip install -e ".[dev]"
```

#### Option 2: Conda Environment

```bash
# Create conda environment
conda create -n self-improving-nn python=3.9
conda activate self-improving-nn

# Install PyTorch with CUDA
conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia

# Install package in development mode
pip install -e ".[dev]"
```

#### Option 3: Docker Development

```bash
# Build development image
docker build -t self-improving-nn-dev --target development .

# Run development container
docker run -it --gpus all \
  -v $(pwd):/workspace \
  -p 8888:8888 \
  self-improving-nn-dev
```

### Verify Setup

```bash
# Run tests to verify setup
pytest tests/

# Check code style
make lint

# Run example
python examples/basic_usage.py
```

## 📝 Development Workflow

### 1. Create Feature Branch

```bash
git checkout -b feature/your-feature-name
```

### 2. Make Changes

Follow our coding standards:

#### Code Style
- Use **Black** for code formatting
- Follow **PEP 8** style guidelines  
- Use **type hints** for all functions
- Write **docstrings** in NumPy style

#### Example Code Structure

```python
"""Module docstring describing the module purpose."""

from typing import Optional, Dict, Any, List
import torch
import torch.nn as nn

from self_improving_nn.core.base import BaseModel


class ExampleModel(BaseModel):
    """
    Example model implementation.
    
    This model demonstrates proper code structure and documentation
    following the framework conventions.
    
    Parameters
    ----------
    input_dim : int
        Input feature dimension
    hidden_dim : int, optional
        Hidden layer dimension, by default 128
    output_dim : int
        Output feature dimension
        
    Examples
    --------
    >>> model = ExampleModel(input_dim=784, output_dim=10)
    >>> output = model(torch.randn(32, 784))
    >>> print(output.shape)
    torch.Size([32, 10])
    """
    
    def __init__(
        self, 
        input_dim: int,
        hidden_dim: int = 128,
        output_dim: int = 10
    ) -> None:
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        
        # Build model layers
        self.layers = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the model.
        
        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (batch_size, input_dim)
            
        Returns
        -------
        torch.Tensor
            Output tensor of shape (batch_size, output_dim)
        """
        return self.layers(x)
    
    def get_config(self) -> Dict[str, Any]:
        """
        Get model configuration.
        
        Returns
        -------
        Dict[str, Any]
            Model configuration dictionary
        """
        return {
            "input_dim": self.input_dim,
            "hidden_dim": self.hidden_dim,
            "output_dim": self.output_dim
        }
```

### 3. Write Tests

Create comprehensive tests for your code:

```python
"""Tests for ExampleModel."""

import pytest
import torch
from self_improving_nn.models import ExampleModel


class TestExampleModel:
    """Test suite for ExampleModel."""
    
    def test_initialization(self):
        """Test model initialization."""
        model = ExampleModel(input_dim=784, output_dim=10)
        
        assert model.input_dim == 784
        assert model.output_dim == 10
        assert model.hidden_dim == 128  # default value
    
    def test_forward_pass(self):
        """Test forward pass."""
        model = ExampleModel(input_dim=784, output_dim=10)
        x = torch.randn(32, 784)
        
        output = model(x)
        
        assert output.shape == (32, 10)
        assert not torch.isnan(output).any()
    
    def test_get_config(self):
        """Test configuration retrieval."""
        model = ExampleModel(input_dim=784, hidden_dim=256, output_dim=10)
        config = model.get_config()
        
        expected_config = {
            "input_dim": 784,
            "hidden_dim": 256, 
            "output_dim": 10
        }
        
        assert config == expected_config
    
    @pytest.mark.parametrize("input_dim,output_dim", [
        (100, 5),
        (512, 20),
        (1024, 100)
    ])
    def test_different_dimensions(self, input_dim, output_dim):
        """Test model with different input/output dimensions."""
        model = ExampleModel(input_dim=input_dim, output_dim=output_dim)
        x = torch.randn(16, input_dim)
        
        output = model(x)
        
        assert output.shape == (16, output_dim)
```

### 4. Run Quality Checks

```bash
# Format code
make format

# Run linting
make lint

# Run tests
make test

# Check type hints
mypy self_improving_nn/

# Run all checks
make check-all
```

### 5. Update Documentation

#### Docstring Standards

Use **NumPy-style docstrings**:

```python
def train_model(
    model: BaseModel,
    dataset: BaseDataset,
    epochs: int = 100,
    learning_rate: float = 0.001,
    device: str = "cuda"
) -> Dict[str, float]:
    """
    Train a model on the given dataset.
    
    Parameters
    ----------
    model : BaseModel
        The model to train
    dataset : BaseDataset
        Training dataset
    epochs : int, optional
        Number of training epochs, by default 100
    learning_rate : float, optional
        Learning rate for optimizer, by default 0.001
    device : str, optional
        Training device, by default "cuda"
    
    Returns
    -------
    Dict[str, float]
        Training metrics including final loss and accuracy
        
    Raises
    ------
    ValueError
        If learning_rate is not positive
    RuntimeError
        If CUDA is not available when device="cuda"
        
    Examples
    --------
    >>> model = PrototypicalNetwork(input_channels=1, hidden_channels=[64, 64])
    >>> dataset = OmniglotDataset(root="./data", download=True)
    >>> metrics = train_model(model, dataset, epochs=50)
    >>> print(f"Final accuracy: {metrics['accuracy']:.3f}")
    Final accuracy: 0.847
    """
```

#### Update API Documentation

If you add new modules or significant functionality:

1. Add docstrings to all public functions/classes
2. Update relevant documentation files in `docs/`
3. Add examples to tutorials if applicable
4. Update the changelog

### 6. Commit Changes

Follow **Conventional Commits** format:

```bash
# Good commit messages
git commit -m "feat: add adaptive learning rate scheduler"
git commit -m "fix: resolve CUDA memory leak in training loop"
git commit -m "docs: improve meta-learning tutorial examples"
git commit -m "test: add comprehensive tests for evolution module"

# Bad commit messages  
git commit -m "update stuff"
git commit -m "fix bug"
git commit -m "changes"
```

**Commit Types:**
- `feat:` - New feature
- `fix:` - Bug fix
- `docs:` - Documentation changes
- `test:` - Adding/updating tests
- `refactor:` - Code refactoring
- `perf:` - Performance improvements
- `style:` - Code style changes (formatting)
- `ci:` - CI/CD changes

## 🧪 Testing Guidelines

### Test Structure

```
tests/
├── unit/                   # Unit tests
│   ├── test_core.py
│   ├── test_models.py
│   └── test_training.py
├── integration/            # Integration tests
│   ├── test_workflows.py
│   └── test_end_to_end.py
├── fixtures/               # Test fixtures
│   └── sample_data.py
└── conftest.py            # Pytest configuration
```

### Writing Good Tests

#### 1. Unit Tests
Test individual components in isolation:

```python
def test_prototypical_network_forward():
    """Test forward pass of PrototypicalNetwork."""
    model = PrototypicalNetwork(
        input_channels=1,
        hidden_channels=[64, 64],
        output_dim=64
    )
    
    # Create mock data
    support_images = torch.randn(5, 1, 28, 28)  # 5-way
    support_labels = torch.arange(5)
    query_images = torch.randn(25, 1, 28, 28)   # 5 queries per class
    
    # Test forward pass
    logits = model(support_images, support_labels, query_images)
    
    # Verify output shape
    assert logits.shape == (25, 5)  # 25 queries, 5 classes
    assert not torch.isnan(logits).any()
```

#### 2. Integration Tests
Test component interactions:

```python
def test_meta_learning_training_pipeline():
    """Test complete meta-learning training pipeline."""
    # Setup components
    model = PrototypicalNetwork(input_channels=1, hidden_channels=[32, 32])
    dataset = OmniglotDataset(root="./test_data", episodes=10)
    trainer = MetaLearningTrainer(model, device="cpu")
    
    # Run training
    results = trainer.train(dataset, episodes=5)
    
    # Verify results
    assert "loss" in results
    assert "accuracy" in results
    assert results["loss"] > 0
    assert 0 <= results["accuracy"] <= 1
```

#### 3. Property-Based Testing
Use hypothesis for property-based testing:

```python
from hypothesis import given, strategies as st

@given(
    input_channels=st.integers(min_value=1, max_value=10),
    hidden_channels=st.lists(st.integers(min_value=16, max_value=256), min_size=2, max_size=6),
    output_dim=st.integers(min_value=16, max_value=512)
)
def test_model_properties(input_channels, hidden_channels, output_dim):
    """Test model properties with various architectures."""
    model = PrototypicalNetwork(
        input_channels=input_channels,
        hidden_channels=hidden_channels,
        output_dim=output_dim
    )
    
    # Model should have positive number of parameters
    assert model.get_num_parameters() > 0
    
    # Model should accept appropriate input
    batch_size = 8
    image_size = 28
    x = torch.randn(batch_size, input_channels, image_size, image_size)
    
    # Should not raise exception
    features = model.encoder(x)
    assert features.shape == (batch_size, output_dim)
```

### Test Categories

#### Fast Tests (< 1 second)
```python
@pytest.mark.fast
def test_model_initialization():
    """Quick test for model initialization."""
    pass
```

#### Slow Tests (> 10 seconds)
```python
@pytest.mark.slow
def test_full_training_loop():
    """Comprehensive training test."""
    pass
```

#### GPU Tests
```python
@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_gpu_training():
    """Test training on GPU."""
    pass
```

### Running Tests

```bash
# Run all tests
pytest

# Run fast tests only
pytest -m fast

# Run with coverage
pytest --cov=self_improving_nn --cov-report=html

# Run specific test file
pytest tests/test_models.py

# Run with verbose output
pytest -v

# Run tests matching pattern
pytest -k "test_prototypical"
```

## Pull Request Process

### 1. Before Submitting

- [ ] All tests pass locally
- [ ] Code follows style guidelines
- [ ] Documentation is updated
- [ ] Changelog is updated (for significant changes)
- [ ] No merge conflicts with main branch

### 2. Pull Request Template

Use this template for your PR:

```markdown
## Description
Brief description of changes and motivation.

## Type of Change
- [ ] Bug fix (non-breaking change which fixes an issue)
- [ ] New feature (non-breaking change which adds functionality)
- [ ] Breaking change (fix or feature that would cause existing functionality to not work as expected)
- [ ] Documentation update

## Testing
- [ ] New tests added for new functionality
- [ ] All existing tests pass
- [ ] Manual testing completed

## Checklist
- [ ] Code follows project style guidelines
- [ ] Self-review completed
- [ ] Documentation updated
- [ ] No unnecessary files included

## Related Issues
Fixes #(issue number)
```

### 3. Review Process

1. **Automated Checks**: CI/CD runs tests and quality checks
2. **Code Review**: Maintainers review your code
3. **Feedback**: Address any requested changes
4. **Approval**: Once approved, your PR will be merged

### 4. After Merge

- Delete your feature branch
- Update your local main branch
- Consider contributing more!

## Documentation Contributions

### Types of Documentation

1. **API Documentation**: Docstrings and API references
2. **Tutorials**: Step-by-step learning guides
3. **Examples**: Practical usage examples
4. **User Guides**: Comprehensive usage instructions

### Writing Guidelines

#### 1. Be Clear and Concise
```markdown
# Good
This function computes prototypes for each class by averaging support features.

# Bad  
This function does prototype computation using mathematical operations on tensors.
```

#### 2. Include Examples
```python
def compute_prototypes(support_features, support_labels):
    """
    Compute class prototypes from support features.
    
    Examples
    --------
    >>> support_features = torch.randn(10, 64)  # 10 samples, 64-dim features
    >>> support_labels = torch.tensor([0, 0, 1, 1, 2, 2, 0, 1, 2, 1])
    >>> prototypes = compute_prototypes(support_features, support_labels)
    >>> print(prototypes.shape)
    torch.Size([3, 64])  # 3 classes, 64-dim prototypes
    """
```

#### 3. Use Proper Formatting
- Use **bold** for important concepts
- Use `code` formatting for technical terms
- Use > blockquotes for notes and tips
- Use tables for structured information

### Building Documentation

```bash
# Install documentation dependencies
pip install -e ".[docs]"

# Build documentation
mkdocs serve

# View at http://localhost:8000
```

## 🏆 Recognition

### Contributors Wall
All contributors are recognized in our:
- Contributors file
- Release notes
- Documentation credits
- Annual contributor highlights

### Contribution Levels

- **Contributor**: Made at least one merged contribution
- **Regular Contributor**: 5+ merged contributions  
- **Core Contributor**: 20+ contributions + code review participation
- **Maintainer**: Long-term commitment + administrative responsibilities

## 🤔 Getting Help

### Communication Channels

- **GitHub Issues**: Bug reports and feature requests
- **GitHub Discussions**: General questions and discussions  
- **Discord**: Real-time chat and collaboration
- **Email**: Direct contact for sensitive issues

### Mentorship Program

New contributors can request mentorship:
- Guidance on first contributions
- Code review and feedback
- Learning path recommendations
- Pairing sessions for complex features

## 📄 Code of Conduct

We are committed to providing a welcoming and inclusive environment. Please read and follow our [Code of Conduct](CODE_OF_CONDUCT.md).

### Our Pledge

- Be respectful and inclusive
- Welcome newcomers and help them learn
- Focus on what's best for the community
- Show empathy towards other community members

## Thank You!

Every contribution, no matter how small, makes a difference. Thank you for helping make Self-Improving Neural Networks better for everyone!

---

**Ready to contribute?** Start by checking our [good first issues](https://github.com/self-improving-nn/self-improving-nn/labels/good%20first%20issue) or join our [Discord community](https://discord.gg/self-improving-nn) to connect with other contributors!
