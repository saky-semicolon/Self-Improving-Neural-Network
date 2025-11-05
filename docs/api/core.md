# Core API Reference

The core module provides the foundational classes and interfaces that all other components build upon. Understanding these base classes is crucial for extending the framework.

## Base Classes

::: self_improving_nn.core.base

### BaseModel

The abstract base class for all neural network models in the framework.

```python
class BaseModel(nn.Module, ABC):
    """
    Abstract base class for all models in the framework.
    
    Provides common functionality including:
    - Model saving and loading
    - Device management  
    - Parameter freezing/unfreezing
    - Architecture parameter extraction
    """
```

#### Methods

##### `__init__()`
```python
def __init__(self):
    """Initialize the base model."""
```

##### `save_model(path: str) -> None`
```python
def save_model(self, path: str) -> None:
    """
    Save model state dict to specified path.
    
    Args:
        path: Path to save the model
    """
```

##### `load_model(path: str, device: str = "cpu") -> None`
```python
def load_model(self, path: str, device: str = "cpu") -> None:
    """
    Load model state dict from specified path.
    
    Args:
        path: Path to load the model from
        device: Device to load the model to
    """
```

##### `freeze_parameters() -> None`
```python
def freeze_parameters(self) -> None:
    """Freeze all model parameters for feature extraction."""
```

##### `unfreeze_parameters() -> None`
```python
def unfreeze_parameters(self) -> None:
    """Unfreeze all model parameters for training."""
```

##### `get_num_parameters() -> int`
```python
def get_num_parameters(self) -> int:
    """
    Get total number of trainable parameters.
    
    Returns:
        Number of trainable parameters
    """
```

##### `to_device(device: Union[str, torch.device]) -> "BaseModel"`
```python
def to_device(self, device: Union[str, torch.device]) -> "BaseModel":
    """
    Move model to specified device.
    
    Args:
        device: Target device
        
    Returns:
        Self for method chaining
    """
```

#### Abstract Methods

##### `forward(*args, **kwargs) -> torch.Tensor`
```python
@abstractmethod
def forward(self, *args, **kwargs) -> torch.Tensor:
    """
    Forward pass through the model.
    
    Must be implemented by subclasses.
    """
```

#### Example Usage

```python
from self_improving_nn.core.base import BaseModel
import torch.nn as nn

class MyCustomModel(BaseModel):
    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.linear = nn.Linear(input_dim, output_dim)
    
    def forward(self, x):
        return self.linear(x)

# Usage
model = MyCustomModel(784, 10)
print(f"Parameters: {model.get_num_parameters()}")

# Save and load
model.save_model("my_model.pth")
model.load_model("my_model.pth")

# Device management
model.to_device("cuda")

# Parameter freezing
model.freeze_parameters()  # For feature extraction
model.unfreeze_parameters()  # Resume training
```

---

### BaseTrainer

The abstract base class for all training strategies.

```python
class BaseTrainer(ABC):
    """
    Abstract base class for all trainers in the framework.
    
    Provides common training functionality including:
    - Optimizer management
    - Learning rate scheduling
    - Logging and monitoring
    - Checkpointing
    """
```

#### Methods

##### `__init__(model, device="cuda", learning_rate=0.001, **kwargs)`
```python
def __init__(
    self, 
    model: BaseModel,
    device: str = "cuda",
    learning_rate: float = 0.001,
    **kwargs
):
    """
    Initialize the base trainer.
    
    Args:
        model: Model to train
        device: Training device
        learning_rate: Learning rate for optimizer
        **kwargs: Additional trainer-specific arguments
    """
```

##### `setup_optimizer(optimizer_type: str = "adam") -> None`
```python
def setup_optimizer(self, optimizer_type: str = "adam") -> None:
    """
    Setup optimizer for training.
    
    Args:
        optimizer_type: Type of optimizer ("adam", "sgd", etc.)
    """
```

##### `setup_scheduler(scheduler_type: str = "step", **kwargs) -> None`
```python
def setup_scheduler(self, scheduler_type: str = "step", **kwargs) -> None:
    """
    Setup learning rate scheduler.
    
    Args:
        scheduler_type: Type of scheduler
        **kwargs: Scheduler-specific arguments
    """
```

##### `log_metrics(metrics: Dict[str, float], step: int) -> None`
```python
def log_metrics(self, metrics: Dict[str, float], step: int) -> None:
    """
    Log training metrics.
    
    Args:
        metrics: Dictionary of metric names and values
        step: Current training step
    """
```

##### `save_checkpoint(path: str, epoch: int, metrics: Dict[str, float]) -> None`
```python
def save_checkpoint(
    self, 
    path: str, 
    epoch: int, 
    metrics: Dict[str, float]
) -> None:
    """
    Save training checkpoint.
    
    Args:
        path: Path to save checkpoint
        epoch: Current epoch
        metrics: Current metrics
    """
```

##### `load_checkpoint(path: str) -> Dict[str, Any]`
```python
def load_checkpoint(self, path: str) -> Dict[str, Any]:
    """
    Load training checkpoint.
    
    Args:
        path: Path to checkpoint
        
    Returns:
        Checkpoint data
    """
```

#### Abstract Methods

##### `train(*args, **kwargs) -> Dict[str, float]`
```python
@abstractmethod
def train(self, *args, **kwargs) -> Dict[str, float]:
    """
    Main training loop.
    
    Must be implemented by subclasses.
    
    Returns:
        Training metrics
    """
```

##### `evaluate(*args, **kwargs) -> Dict[str, float]`
```python
@abstractmethod  
def evaluate(self, *args, **kwargs) -> Dict[str, float]:
    """
    Evaluation method.
    
    Must be implemented by subclasses.
    
    Returns:
        Evaluation metrics
    """
```

#### Example Usage

```python
from self_improving_nn.core.base import BaseTrainer

class MyCustomTrainer(BaseTrainer):
    def train(self, dataset, epochs=100):
        metrics = {}
        
        for epoch in range(epochs):
            epoch_loss = 0.0
            
            for batch in dataset:
                # Training logic here
                loss = self.train_step(batch)
                epoch_loss += loss
            
            # Log metrics
            metrics = {"loss": epoch_loss, "epoch": epoch}
            self.log_metrics(metrics, epoch)
            
            # Save checkpoint
            if epoch % 10 == 0:
                self.save_checkpoint(f"checkpoint_{epoch}.pth", epoch, metrics)
        
        return metrics
    
    def evaluate(self, dataset):
        # Evaluation logic here
        return {"accuracy": 0.95}

# Usage
trainer = MyCustomTrainer(model, device="cuda", learning_rate=0.001)
trainer.setup_optimizer("adam")
trainer.setup_scheduler("step", step_size=30, gamma=0.1)

results = trainer.train(dataset, epochs=100)
```

---

### BaseDataset

The abstract base class for all datasets.

```python
class BaseDataset(Dataset, ABC):
    """
    Abstract base class for all datasets in the framework.
    
    Provides common dataset functionality including:
    - Data loading and preprocessing
    - Transform management
    - Caching mechanisms
    """
```

#### Methods

##### `__init__(root: str, transform=None, download=False)`
```python
def __init__(
    self, 
    root: str,
    transform: Optional[Callable] = None,
    download: bool = False
):
    """
    Initialize the base dataset.
    
    Args:
        root: Root directory for data
        transform: Optional transform to apply
        download: Whether to download data if not present
    """
```

##### `set_transform(transform: Callable) -> None`
```python
def set_transform(self, transform: Callable) -> None:
    """
    Set the transform for the dataset.
    
    Args:
        transform: Transform function to apply
    """
```

##### `get_stats() -> Dict[str, Any]`
```python
def get_stats(self) -> Dict[str, Any]:
    """
    Get dataset statistics.
    
    Returns:
        Dictionary containing dataset statistics
    """
```

#### Abstract Methods

##### `__len__() -> int`
```python
@abstractmethod
def __len__(self) -> int:
    """Return the size of the dataset."""
```

##### `__getitem__(index: int) -> Tuple[torch.Tensor, ...]`
```python
@abstractmethod
def __getitem__(self, index: int) -> Tuple[torch.Tensor, ...]:
    """
    Get item at specified index.
    
    Args:
        index: Index of item to retrieve
        
    Returns:
        Tuple of tensors (data, labels, etc.)
    """
```

##### `download_data() -> None`
```python
@abstractmethod
def download_data(self) -> None:
    """Download dataset if not present."""
```

#### Example Usage

```python
from self_improving_nn.core.base import BaseDataset
import torch
from torchvision import transforms

class MyCustomDataset(BaseDataset):
    def __init__(self, root, transform=None, download=False):
        super().__init__(root, transform, download)
        
        # Load your data
        self.data = []  # Load from files
        self.labels = []  # Load labels
        
        if download and not self._check_exists():
            self.download_data()
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, index):
        image = self.data[index]
        label = self.labels[index]
        
        if self.transform:
            image = self.transform(image)
        
        return image, label
    
    def download_data(self):
        # Download logic here
        pass
    
    def _check_exists(self):
        # Check if data exists
        return False

# Usage  
transform = transforms.Compose([
    transforms.Resize((84, 84)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485], std=[0.229])
])

dataset = MyCustomDataset(
    root="./data",
    transform=transform,
    download=True
)

print(f"Dataset size: {len(dataset)}")
print(f"Dataset stats: {dataset.get_stats()}")
```

---

## Utility Functions

### Device Management

```python
def get_device(device_name: Optional[str] = None) -> torch.device:
    """
    Get appropriate device for computation.
    
    Args:
        device_name: Specific device name ("cuda", "cpu", etc.)
        
    Returns:
        PyTorch device object
    """
```

### Model Utilities

```python
def count_parameters(model: nn.Module) -> int:
    """
    Count trainable parameters in a model.
    
    Args:
        model: PyTorch model
        
    Returns:
        Number of trainable parameters
    """

def freeze_layer(layer: nn.Module) -> None:
    """
    Freeze parameters in a specific layer.
    
    Args:
        layer: Layer to freeze
    """

def unfreeze_layer(layer: nn.Module) -> None:
    """
    Unfreeze parameters in a specific layer.
    
    Args:
        layer: Layer to unfreeze  
    """
```

### Training Utilities

```python
def setup_training(
    model: BaseModel,
    optimizer_type: str = "adam",
    learning_rate: float = 0.001,
    scheduler_type: str = "step",
    **kwargs
) -> Tuple[torch.optim.Optimizer, Optional[torch.optim.lr_scheduler._LRScheduler]]:
    """
    Setup optimizer and scheduler for training.
    
    Args:
        model: Model to train
        optimizer_type: Type of optimizer
        learning_rate: Learning rate
        scheduler_type: Type of scheduler
        **kwargs: Additional arguments
        
    Returns:
        Optimizer and scheduler
    """
```

---

## Error Handling

### Custom Exceptions

```python
class ModelError(Exception):
    """Base exception for model-related errors."""
    pass

class TrainingError(Exception):
    """Base exception for training-related errors."""
    pass

class DatasetError(Exception):
    """Base exception for dataset-related errors."""
    pass

class ConfigurationError(Exception):
    """Base exception for configuration-related errors."""
    pass
```

### Error Handling Example

```python
from self_improving_nn.core.base import ModelError

try:
    model = MyCustomModel(input_dim=784, output_dim=10)
    model.load_model("nonexistent_model.pth")
except ModelError as e:
    print(f"Model error: {e}")
    # Handle model-specific error
except FileNotFoundError as e:
    print(f"File not found: {e}")
    # Handle file error
```

---

## Type Hints and Protocols

The core module provides comprehensive type hints for better IDE support and code clarity:

```python
from typing import Protocol, Union, Optional, Dict, Any, Tuple, List, Callable
import torch
from torch import nn

# Type aliases for common types
Device = Union[str, torch.device]
Tensor = torch.Tensor
PathLike = Union[str, Path]
Metrics = Dict[str, float]

# Protocol definitions
class Trainable(Protocol):
    """Protocol for trainable objects."""
    
    def train(self, *args, **kwargs) -> Metrics:
        """Train the object."""
        ...
    
    def evaluate(self, *args, **kwargs) -> Metrics:
        """Evaluate the object."""
        ...

class Configurable(Protocol):
    """Protocol for configurable objects."""
    
    def get_config(self) -> Dict[str, Any]:
        """Get configuration."""
        ...
    
    def set_config(self, config: Dict[str, Any]) -> None:
        """Set configuration."""  
        ...
```

---

## Best Practices

### 1. **Inherit from Base Classes**
Always inherit from the appropriate base class to ensure consistency:

```python
class MyModel(BaseModel):  # Good
    pass

class MyModel(nn.Module):  # ❌ Avoid - missing base functionality
    pass
```

### 2. **Use Type Hints**
Provide proper type hints for better code clarity:

```python
def forward(self, x: torch.Tensor) -> torch.Tensor:  # Good
    return self.model(x)

def forward(self, x):  # ❌ Avoid - no type information
    return self.model(x)
```

### 3. **Handle Errors Gracefully**
Use appropriate exception handling:

```python
try:
    model.load_model(path)
except ModelError:
    # Handle model-specific error
    pass
except FileNotFoundError:
    # Handle file error
    pass
```

### 4. **Use Abstract Methods**
Mark methods as abstract when they must be implemented by subclasses:

```python
@abstractmethod
def forward(self, x: torch.Tensor) -> torch.Tensor:
    """Must be implemented by subclasses."""
    pass
```

---

## See Also

- **[Models API](models.md)** - Model implementations using these base classes
- **[Training API](training.md)** - Training implementations  
- **[Datasets API](datasets.md)** - Dataset implementations
- **[Configuration Guide](../user-guide/configuration.md)** - Configuring framework components
