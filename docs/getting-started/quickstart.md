# Quick Start

This guide will get you up and running with Self-Improving Neural Networks in just a few minutes!

## Your First Model

Let's start by training a simple meta-learning model on the Omniglot dataset:

### Step 1: Import the Framework

```python
from self_improving_nn import PrototypicalNetwork, MetaLearningTrainer
from self_improving_nn.datasets import OmniglotDataset
import torch
```

### Step 2: Load a Dataset

```python
# Download and prepare the Omniglot dataset
dataset = OmniglotDataset(
    root="./data", 
    download=True,
    ways=5,          # 5-way classification
    shots=1,         # 1-shot learning
    queries=15       # 15 query samples per class
)

print(f"Dataset loaded: {len(dataset)} episodes")
```

### Step 3: Create a Model

```python
# Create a Prototypical Network
model = PrototypicalNetwork(
    input_channels=1,           # Grayscale images
    hidden_channels=[64, 64, 64, 64],  # 4 conv layers
    output_dim=64              # Feature dimension
)

print(f"Model created with {sum(p.numel() for p in model.parameters())} parameters")
```

### Step 4: Setup Training

```python
# Create a trainer
trainer = MetaLearningTrainer(
    model=model,
    device="cuda" if torch.cuda.is_available() else "cpu",
    learning_rate=1e-3
)

# Configure training
config = {
    "episodes": 1000,
    "n_way": 5,
    "k_shot": 1,
    "q_query": 15,
    "log_interval": 100
}
```

### Step 5: Train the Model

```python
# Start training
trainer.train(dataset, **config)
```

Expected output:
```
Episode 100/1000 | Loss: 1.234 | Accuracy: 67.8%
Episode 200/1000 | Loss: 0.987 | Accuracy: 72.1%
Episode 300/1000 | Loss: 0.845 | Accuracy: 75.6%
...
Training completed! Final accuracy: 84.2%
```

## Evolution in Action

Now let's see how the architecture can evolve:

```python
from self_improving_nn.evolution import EvolutionaryStrategy
from self_improving_nn.models import AdaptivePrototypicalNetwork

# Create a population of adaptive models
population = [
    AdaptivePrototypicalNetwork(
        input_channels=1,
        hidden_channels=[64, 64, 64, 64]
    ) for _ in range(6)
]

# Setup evolutionary strategy
evolution = EvolutionaryStrategy(
    population_size=6,
    generations=10,
    mutation_rate=0.3
)

# Evolve the population
best_model = evolution.evolve(
    population=population,
    fitness_dataset=dataset,
    eval_episodes=100
)

print(f"Best evolved architecture: {best_model.get_architecture_params()}")
```

## Continual Learning

Add continual learning capabilities:

```python
from self_improving_nn.training import ContinualLearningTrainer
from self_improving_nn.datasets import SplitCIFAR10Dataset

# Load a continual learning dataset
continual_dataset = SplitCIFAR10Dataset(
    root="./data",
    download=True,
    num_tasks=5
)

# Create continual learning trainer
continual_trainer = ContinualLearningTrainer(
    model=model,
    method="ewc",           # Elastic Weight Consolidation
    ewc_lambda=5000.0,     # EWC regularization strength
    device="cuda"
)

# Train on sequential tasks
for task_id in range(5):
    print(f"Training on task {task_id + 1}/5")
    continual_trainer.train_task(
        continual_dataset.get_task(task_id),
        epochs=50
    )
    
    # Evaluate on all seen tasks
    accuracies = continual_trainer.evaluate_all_tasks()
    print(f"Task accuracies: {accuracies}")
```

## Model Explanation

Understand your model's decisions:

```python
from self_improving_nn.explainability import GradCAM, IntegratedGradients
import matplotlib.pyplot as plt

# Load a trained model
model.load_state_dict(torch.load("model_checkpoint.pth"))
model.eval()

# Setup explanation methods
gradcam = GradCAM(model, target_layer="encoder.layers.3.conv")
ig = IntegratedGradients(model)

# Get explanations for a sample
sample_images, sample_labels = next(iter(dataset))
support_images = sample_images[:5]  # Support set
query_image = sample_images[5]      # Query image

# Generate Grad-CAM
cam_map = gradcam.explain(query_image, support_images)

# Generate Integrated Gradients
ig_attribution = ig.explain(query_image, support_images)

# Visualize
fig, axes = plt.subplots(1, 3, figsize=(12, 4))
axes[0].imshow(query_image.squeeze(), cmap='gray')
axes[0].set_title("Original Image")
axes[1].imshow(cam_map, cmap='jet', alpha=0.7)
axes[1].set_title("Grad-CAM")
axes[2].imshow(ig_attribution.squeeze(), cmap='RdBu')
axes[2].set_title("Integrated Gradients")
plt.tight_layout()
plt.show()
```

## Comprehensive Evaluation

Benchmark your models:

```python
from self_improving_nn.evaluation import ModelBenchmark

# Create benchmark suite
benchmark = ModelBenchmark(
    models=[model, best_model],
    datasets=[dataset, continual_dataset],
    metrics=["accuracy", "f1_score", "inference_time"]
)

# Run evaluation
results = benchmark.run(
    episodes=500,
    confidence_level=0.95
)

# Generate report
benchmark.generate_report(
    results,
    output_path="benchmark_report.html",
    include_plots=True
)

print("Benchmark Results:")
for model_name, scores in results.items():
    print(f"{model_name}: {scores['accuracy']:.3f} ± {scores['std']:.3f}")
```

## 🐳 Using Docker

For reproducible environments:

```bash
# Pull and run the framework
docker run -it --gpus all selfimprovingnn/framework:latest

# Mount your data directory
docker run -it --gpus all \
  -v /path/to/your/data:/workspace/data \
  -v /path/to/your/code:/workspace/code \
  selfimprovingnn/framework:latest
```

Inside the container:
```bash
# Your environment is ready!
python -c "import self_improving_nn; print('Ready to go!')"
```

## Using Configuration Files

For reproducible experiments, use YAML configs:

```yaml
# config/my_experiment.yaml
dataset:
  name: "omniglot"
  n_way: 5
  k_shot: 1
  q_query: 15

model:
  input_channels: 1
  hidden_channels: [64, 64, 64, 64]
  output_dim: 64

training:
  episodes: 1000
  learning_rate: 0.001
  log_interval: 100

device: "cuda"
```

Run with configuration:
```bash
python -m self_improving_nn.scripts.train --config-name=my_experiment
```

## Command Line Interface

Use the built-in CLI tools:

```bash
# Train a meta-learning model
self-improving-nn-train --config-name=meta_learning

# Run evolutionary optimization
self-improving-nn-evolve --config-name=evolution

# Train with continual learning
self-improving-nn-continual --config-name=continual_learning

# Generate explanations
self-improving-nn-explain --model-path=model.pth --data-path=test_data/

# Run benchmarks
self-improving-nn-benchmark --config-name=evaluation
```

## Monitoring Training

Monitor your training with TensorBoard:

```bash
# Start TensorBoard (automatic logging)
tensorboard --logdir=logs/

# Or use Weights & Biases
export WANDB_API_KEY=your_api_key
# Training will automatically log to W&B
```

## Development Workflow

For development and customization:

```bash
# Setup development environment
make setup-dev

# Run tests
make test

# Format code
make format

# Run linting
make lint

# Build documentation
make docs-build
```

## What's Next?

Now that you've got the basics down:

1. **[Architecture Guide](architecture.md)** - Understand the framework design
2. **[Configuration](../user-guide/configuration.md)** - Learn advanced configuration
3. **[Tutorials](../tutorials/meta-learning.md)** - Deep dive into specific topics
4. **[API Reference](../api/core.md)** - Explore all available functions
5. **[Examples](../examples/advanced.md)** - See real-world applications

## Tips for Success

!!! tip "Start Small"
    Begin with small datasets and simple models to understand the workflow before scaling up.

!!! warning "GPU Memory"
    Monitor GPU memory usage, especially with large models or batch sizes. Use `torch.cuda.empty_cache()` if needed.

!!! info "Reproducibility" 
    Set random seeds and use configuration files for reproducible experiments.

!!! success "Community"
    Join our [Discord](https://discord.gg/self-improving-nn) for help and discussions!

---

Ready to dive deeper? Check out our [comprehensive tutorials](../tutorials/meta-learning.md) or explore the [API documentation](../api/core.md)!
