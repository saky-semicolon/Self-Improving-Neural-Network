# Configuration

The Self-Improving Neural Networks framework uses [Hydra](https://hydra.cc/) and [OmegaConf](https://omegaconf.readthedocs.io/) for powerful, flexible configuration management. This system allows you to configure every aspect of your experiments without changing code.

## Configuration Philosophy

### Composable Configs
Build complex configurations from simple, reusable components:

```yaml
# config/experiment.yaml
defaults:
  - model: prototypical
  - dataset: omniglot
  - training: meta_learning
  - _self_

# Override specific parameters
model:
  hidden_channels: [128, 128, 128, 128]
training:
  episodes: 2000
```

### Environment-Specific Overrides
Different settings for different environments:

```yaml
# config/training/meta_learning.yaml
defaults:
  - base_training

episodes: 1000
learning_rate: 0.001

# config/training/meta_learning_dev.yaml  
defaults:
  - meta_learning

episodes: 100  # Faster for development
log_interval: 10
```

## 📁 Configuration Structure

```
config/
├── 📄 config.yaml              # Main configuration
├── 📁 model/                   # Model configurations
│   ├── prototypical.yaml       # Prototypical Networks
│   ├── adaptive.yaml           # Adaptive architectures
│   └── custom.yaml             # Custom models
├── 📁 dataset/                 # Dataset configurations
│   ├── omniglot.yaml          # Omniglot dataset
│   ├── mini_imagenet.yaml     # Mini-ImageNet
│   └── split_cifar.yaml       # Split-CIFAR
├── 📁 training/                # Training configurations
│   ├── meta_learning.yaml     # Meta-learning
│   ├── evolution.yaml         # Evolution
│   └── continual.yaml         # Continual learning
├── 📁 evaluation/              # Evaluation configurations
│   └── benchmark.yaml         # Benchmarking
└── 📁 hydra/                   # Hydra configurations
    └── default.yaml           # Hydra settings
```

## 🧠 Model Configuration

### Prototypical Networks

```yaml
# config/model/prototypical.yaml
_target_: self_improving_nn.models.PrototypicalNetwork

input_channels: 1
hidden_channels: [64, 64, 64, 64]
output_dim: 64

# Architecture details
conv_kernel_size: 3
conv_padding: 1
pool_kernel_size: 2
dropout: 0.1

# Initialization
weight_init: "kaiming_normal"
bias_init: "zeros"
```

### Adaptive Networks (for Evolution)

```yaml
# config/model/adaptive.yaml  
_target_: self_improving_nn.models.AdaptivePrototypicalNetwork

# Base architecture
input_channels: 1
hidden_channels: [64, 64, 64, 64]
output_dim: 64

# Evolution parameters
mutation_rate: 0.1
channel_mutation_range: [-32, -16, 16, 32]
layer_mutation_probability: 0.2

# Architecture constraints
min_channels: 16
max_channels: 512
min_layers: 2
max_layers: 8
```

### Custom Model

```yaml
# config/model/custom.yaml
_target_: my_package.models.MyCustomModel

# Model-specific parameters
custom_param1: value1
custom_param2: value2

# Standard parameters
input_shape: [1, 28, 28]
num_classes: 5
```

## Dataset Configuration

### Few-Shot Learning Datasets

```yaml
# config/dataset/omniglot.yaml
_target_: self_improving_nn.datasets.OmniglotDataset

root: "./data"
download: true
transform: "default"

# Few-shot parameters
n_way: 5
k_shot: 1
q_query: 15
episodes: 1000

# Data augmentation
augmentation:
  rotation: 90
  horizontal_flip: true
  random_crop: false

# Preprocessing
image_size: 28
normalize: true
grayscale: true
```

```yaml
# config/dataset/mini_imagenet.yaml
_target_: self_improving_nn.datasets.MiniImageNetDataset

root: "./data"
download: true
split: "train"

# Few-shot parameters  
n_way: 5
k_shot: 1
q_query: 15

# Preprocessing
image_size: 84
normalize: true
mean: [0.485, 0.456, 0.406]
std: [0.229, 0.224, 0.225]

# Augmentation
augmentation:
  random_crop: true
  horizontal_flip: true
  color_jitter: 0.1
  rotation: 15
```

### Continual Learning Datasets

```yaml
# config/dataset/split_cifar.yaml
_target_: self_improving_nn.datasets.SplitCIFAR10Dataset

root: "./data"
download: true

# Task configuration
num_tasks: 5
classes_per_task: 2
shuffle_classes: true

# Data parameters
batch_size: 64
num_workers: 4
pin_memory: true

# Preprocessing
image_size: 32
normalize: true
```

## 🎓 Training Configuration

### Meta-Learning

```yaml
# config/training/meta_learning.yaml
_target_: self_improving_nn.training.MetaLearningTrainer

# Training parameters
episodes: 1000
learning_rate: 0.001
weight_decay: 0.0001
optimizer: "adam"

# Few-shot parameters
n_way: 5
k_shot: 1
q_query: 15

# Learning rate scheduling
scheduler:
  type: "step"
  step_size: 1000
  gamma: 0.5

# Logging and checkpointing
log_interval: 100
checkpoint_interval: 500
save_best_only: true

# Early stopping
early_stopping:
  enabled: true
  patience: 200
  min_delta: 0.001
```

### Evolutionary Training

```yaml
# config/training/evolution.yaml
_target_: self_improving_nn.evolution.EvolutionaryStrategy

# Population parameters
population_size: 6
generations: 10
elite_ratio: 0.1

# Genetic operators
mutation_rate: 0.3
crossover_rate: 0.7
selection_method: "tournament"
tournament_size: 3

# Fitness evaluation
fitness_episodes: 100
fitness_metrics: ["accuracy", "parameter_efficiency"]
multi_objective: true

# Parallelization
parallel_evaluation: true
n_workers: 4
```

### Continual Learning

```yaml
# config/training/continual.yaml
_target_: self_improving_nn.training.ContinualLearningTrainer

# Method selection
method: "ewc"  # Options: ewc, replay, joint, fine_tune

# EWC parameters
ewc_lambda: 5000.0
fisher_estimation_samples: 1000
online_ewc: false

# Replay parameters (if using replay method)
replay_buffer_size: 1000
replay_batch_size: 32
replay_strategy: "random"

# Training per task
epochs_per_task: 50
learning_rate: 0.001
batch_size: 64

# Evaluation
test_after_each_task: true
compute_forgetting: true
```

## Evolution Configuration

```yaml
# config/evolution.yaml
defaults:
  - model: adaptive
  - dataset: omniglot
  - _self_

# Evolution strategy
evolution:
  _target_: self_improving_nn.evolution.EvolutionaryStrategy
  population_size: 6
  generations: 20
  
  # Selection
  selection_method: "nsga2"  # Multi-objective
  tournament_size: 3
  
  # Genetic operators
  mutation_rate: 0.3
  crossover_rate: 0.7
  elite_ratio: 0.1

# Fitness evaluation
fitness:
  episodes: 200
  n_way: 5
  k_shot: 1
  
  # Multi-objective fitness
  objectives:
    - accuracy
    - parameter_count
    - inference_time
  
  # Weights for objectives (if using weighted sum)
  weights: [0.7, 0.2, 0.1]

# Hardware
device: "cuda"
parallel_fitness: true
n_workers: 2
```

## Explainability Configuration

```yaml
# config/explainability.yaml
defaults:
  - _self_

# Model to explain
model:
  checkpoint_path: "./checkpoints/best_model.pth"
  architecture: "prototypical"

# Explanation methods
methods:
  gradcam:
    enabled: true
    target_layer: "encoder.layers.3.conv"
    use_guided: true
    
  integrated_gradients:
    enabled: true
    steps: 50
    baseline: "zeros"
    
  lime:
    enabled: true
    num_samples: 1000
    num_features: 100
    
  shap:
    enabled: false  # Computationally expensive
    explainer_type: "deep"

# Data for explanation
dataset:
  name: "omniglot"
  subset_size: 50
  sample_indices: null  # Random sampling

# Visualization
visualization:
  formats: ["png", "pdf"]
  figure_size: [12, 8]
  dpi: 300
  
# Output
output:
  base_dir: "./explanations"
  create_report: true
  report_format: "html"
```

## Evaluation Configuration

```yaml
# config/evaluation.yaml
defaults:
  - _self_

# Models to evaluate
models:
  baseline:
    checkpoint_path: "./checkpoints/baseline.pth"
    architecture: "prototypical"
    
  evolved:
    checkpoint_path: "./checkpoints/evolved.pth" 
    architecture: "adaptive"

# Benchmarks
benchmarks:
  few_shot:
    datasets: ["omniglot", "mini_imagenet"]
    n_way_values: [5, 10, 20]
    k_shot_values: [1, 5]
    episodes: 600
    
  continual:
    datasets: ["split_cifar10"]
    num_tasks: [5, 10]
    
# Evaluation metrics
metrics:
  - accuracy
  - f1_score
  - precision
  - recall
  - inference_time
  - parameter_count

# Statistical analysis
statistics:
  confidence_level: 0.95
  bootstrap_samples: 1000
  
# Reporting
reporting:
  formats: ["html", "pdf", "json"]
  include_plots: true
  statistical_tests: true
```

## Environment Configuration

### Development Environment

```yaml
# config/env/development.yaml
# Override defaults for development

# Smaller datasets for faster iteration
dataset:
  episodes: 100
  
training:
  episodes: 500
  log_interval: 10
  checkpoint_interval: 50

# More frequent logging
logging:
  level: "DEBUG"
  
# Disable expensive operations
explainability:
  methods:
    shap:
      enabled: false
```

### Production Environment

```yaml
# config/env/production.yaml
# Production settings

# Full datasets
dataset:
  episodes: 10000
  
training:
  episodes: 5000
  
# Optimized logging
logging:
  level: "INFO"
  
# Enable all features
explainability:
  methods:
    shap:
      enabled: true
      
# Resource limits
resources:
  max_memory_gb: 32
  timeout_hours: 24
```

## Using Configurations

### Command Line

```bash
# Use default config
python -m self_improving_nn.scripts.train

# Use specific config
python -m self_improving_nn.scripts.train --config-name=meta_learning

# Override parameters
python -m self_improving_nn.scripts.train \
  model.hidden_channels=[128,256,512] \
  training.learning_rate=0.0001

# Use config groups
python -m self_improving_nn.scripts.train \
  model=adaptive \
  dataset=mini_imagenet \
  training=evolution

# Environment-specific
python -m self_improving_nn.scripts.train \
  --config-name=production \
  hydra.job.chdir=true
```

### Programmatic Access

```python
from hydra import initialize, compose
from omegaconf import OmegaConf

# Load configuration
with initialize(config_path="config"):
    cfg = compose(config_name="meta_learning")

# Access configuration values
print(f"Learning rate: {cfg.training.learning_rate}")
print(f"Model channels: {cfg.model.hidden_channels}")

# Modify configuration
cfg.training.episodes = 2000
cfg.model.output_dim = 128

# Validate configuration
def validate_config(cfg):
    assert cfg.training.episodes > 0
    assert len(cfg.model.hidden_channels) >= 2
    assert cfg.training.learning_rate > 0

# Convert to dictionary if needed
config_dict = OmegaConf.to_container(cfg, resolve=True)
```

### Configuration Templates

```python
# Create configuration from template
from self_improving_nn.utils.config import ConfigTemplate

template = ConfigTemplate("meta_learning")
config = template.create_config(
    model_type="adaptive",
    dataset="mini_imagenet", 
    learning_rate=0.001,
    episodes=1000
)
```

## Advanced Configuration Features

### Interpolation

```yaml
# Variable interpolation
defaults:
  - _self_
  
dataset:
  root: "./data"
  name: "omniglot"
  
model:
  input_channels: 1
  
# Use dataset name in paths
paths:
  checkpoint_dir: "./checkpoints/${dataset.name}"
  log_dir: "./logs/${dataset.name}"
  
# Conditional configuration
training:
  learning_rate: ${oc.select:gpu_available,0.001,0.0001}
```

### Configuration Inheritance

```yaml
# config/training/base.yaml
optimizer: "adam"
weight_decay: 0.0001
log_interval: 100

# config/training/meta_learning.yaml
defaults:
  - base
  
# Inherits from base and adds/overrides
episodes: 1000
learning_rate: 0.001
```

### Runtime Configuration

```python
import hydra
from omegaconf import DictConfig

@hydra.main(version_base=None, config_path="config", config_name="train")
def train_app(cfg: DictConfig) -> None:
    # Hydra automatically manages configuration
    print(OmegaConf.to_yaml(cfg))
    
    # Access nested configuration
    model_cfg = cfg.model
    training_cfg = cfg.training
    
    # Create objects from configuration
    model = hydra.utils.instantiate(model_cfg)
    trainer = hydra.utils.instantiate(training_cfg, model=model)

if __name__ == "__main__":
    train_app()
```

## Configuration Validation

### Schema Validation

```python
from omegaconf import OmegaConf
from self_improving_nn.utils.config import ConfigSchema

# Define schema
schema = OmegaConf.create({
    "model": {
        "input_channels": int,
        "hidden_channels": "[int, ...]",
        "output_dim": int
    },
    "training": {
        "episodes": int,
        "learning_rate": float
    }
})

# Validate configuration
def validate_config(cfg):
    try:
        OmegaConf.merge(schema, cfg)
        return True
    except Exception as e:
        print(f"Configuration validation failed: {e}")
        return False
```

### Custom Validators

```python
from omegaconf import OmegaConf

class ConfigValidator:
    @staticmethod
    def validate_training_config(cfg):
        """Validate training configuration."""
        assert cfg.episodes > 0, "Episodes must be positive"
        assert 0 < cfg.learning_rate < 1, "Learning rate must be in (0, 1)"
        
    @staticmethod  
    def validate_model_config(cfg):
        """Validate model configuration."""
        assert cfg.input_channels > 0, "Input channels must be positive"
        assert len(cfg.hidden_channels) >= 2, "Need at least 2 hidden layers"
```

## Best Practices

### 1. **Use Composition**
```yaml
# Compose from reusable components
defaults:
  - model: prototypical
  - dataset: omniglot
  - training: meta_learning
```

### 2. **Environment-Specific Configs**
```yaml
# Different configs for different environments
defaults:
  - base_config
  - override hydra/launcher: ${oc.env:LAUNCHER,local}
```

### 3. **Meaningful Defaults**
```yaml
# Provide sensible defaults
training:
  learning_rate: 0.001  # Well-tested default
  episodes: ${oc.env:EPISODES,1000}  # Environment override
```

### 4. **Documentation in Configs**
```yaml
model:
  # Number of input channels (1 for grayscale, 3 for RGB)
  input_channels: 1
  
  # Hidden layer channel sizes - controls model capacity
  hidden_channels: [64, 64, 64, 64]  # 4-layer network
```

## 🔗 What's Next?

- **[Training Guide](training.md)** - Learn to train models with your configurations
- **[API Reference](../api/core.md)** - Explore configuration APIs  
- **[Examples](../examples/basic-usage.md)** - See configuration examples in action
- **[Advanced Tutorials](../tutorials/meta-learning.md)** - Deep dive into specific use cases

---

The configuration system makes the framework extremely flexible while maintaining reproducibility. Start with the provided configurations and gradually customize them for your specific needs!
