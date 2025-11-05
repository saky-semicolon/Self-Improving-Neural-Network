# Framework Architecture

Understanding the architecture of Self-Improving Neural Networks will help you make the most of the framework and customize it for your needs.

## Design Principles

The framework is built on several key principles:

### 1. **Modularity**
Every component is designed to be independent and interchangeable:
```python
# Components can be mixed and matched
model = PrototypicalNetwork(...)
trainer = MetaLearningTrainer(model)
evolution = EvolutionaryStrategy(...)
```

### 2. **Extensibility** 
Abstract base classes enable easy extension:
```python
class MyCustomModel(BaseModel):
    def forward(self, x):
        # Your implementation
        pass
```

### 3. **Configuration-Driven**
Everything is configurable without code changes:
```yaml
model:
  type: "prototypical"
  input_channels: 3
training:
  method: "meta_learning"
  episodes: 1000
```

### 4. **Production-Ready**
Built with real-world deployment in mind:
- Docker containerization
- Comprehensive testing
- Professional logging
- Performance monitoring

## 📦 Package Structure

```
self_improving_nn/
├── core/                    # Foundation components
│   ├── base.py                 # Abstract base classes  
│   └── __init__.py
├── models/                  # Neural network architectures
│   ├── prototypical.py         # Prototypical Networks
│   └── __init__.py
├── training/                # Training algorithms
│   ├── trainer.py              # Meta & continual learning
│   └── __init__.py  
├── evolution/               # Evolutionary strategies
│   ├── strategy.py             # NSGA-II implementation
│   └── __init__.py
├── datasets/                # Dataset handling
│   ├── few_shot.py             # Few-shot datasets
│   ├── continual.py            # Continual learning datasets
│   └── __init__.py
├── evaluation/              # Metrics and benchmarking
│   ├── metrics.py              # Evaluation metrics
│   ├── benchmark.py            # Benchmarking suite
│   └── __init__.py
├── explainability/          # Model interpretation
│   ├── methods.py              # XAI methods (Grad-CAM, LIME, etc.)
│   ├── visualization.py        # Explanation visualization
│   └── __init__.py
├── utils/                   # Utility functions
│   ├── config.py               # Configuration management
│   ├── logging.py              # Logging utilities
│   ├── device.py               # Device management
│   └── __init__.py
└── 📜 scripts/                 # Executable entry points
    ├── train.py                # Meta-learning training
    ├── evolve.py               # Evolutionary optimization
    ├── continual_learning.py   # Continual learning
    ├── cross_domain.py         # Cross-domain adaptation
    ├── explain.py              # Model explanation
    └── benchmark.py            # Benchmarking
```

## Core Architecture

### Base Classes Hierarchy

```mermaid
graph TB
    A[BaseModel] --> B[PrototypicalNetwork]
    A --> C[AdaptivePrototypicalNetwork]
    
    D[BaseTrainer] --> E[MetaLearningTrainer]
    D --> F[ContinualLearningTrainer]
    
    G[BaseDataset] --> H[FewShotDataset]
    G --> I[ContinualDataset]
    
    J[BaseEvolution] --> K[EvolutionaryStrategy]
    
    L[BaseExplainer] --> M[GradCAM]
    L --> N[IntegratedGradients]
    L --> O[LIMEExplainer]
    
    style A fill:#e1f5fe
    style D fill:#f3e5f5  
    style G fill:#e8f5e8
    style J fill:#fff3e0
    style L fill:#fce4ec
```

### Data Flow

```mermaid
graph LR
    A[Raw Data] --> B[Dataset Loader]
    B --> C[Preprocessing]
    C --> D[Model]
    D --> E[Training/Inference]
    E --> F[Evaluation]
    F --> G[Logging/Monitoring]
    
    H[Configuration] --> B
    H --> D
    H --> E
    
    I[Evolution] --> D
    J[Explanation] --> D
    
    style A fill:#ffebee
    style G fill:#e8f5e8
    style H fill:#f3e5f5
```

## 🧠 Model Architecture

### Prototypical Networks

The core model architecture for few-shot learning:

```python
class PrototypicalNetwork(BaseModel):
    def __init__(self, input_channels, hidden_channels, output_dim):
        super().__init__()
        self.encoder = ProtoNetEncoder(input_channels, hidden_channels, output_dim)
    
    def forward(self, support_images, support_labels, query_images):
        # Encode all images
        support_features = self.encoder(support_images.view(-1, *support_images.shape[2:]))
        query_features = self.encoder(query_images.view(-1, *query_images.shape[2:]))
        
        # Compute prototypes
        prototypes = self.compute_prototypes(support_features, support_labels)
        
        # Classify queries
        logits = self.classify_queries(query_features, prototypes)
        
        return logits
```

### Adaptive Architecture

For evolutionary optimization:

```python
class AdaptivePrototypicalNetwork(PrototypicalNetwork):
    def mutate_architecture(self, mutation_rate=0.1):
        """Mutate the architecture parameters."""
        # Mutate channel sizes
        for i, channels in enumerate(self.hidden_channels):
            if random.random() < mutation_rate:
                self.hidden_channels[i] = max(16, channels + random.choice([-16, 16]))
    
    def crossover(self, other):
        """Create offspring through crossover."""
        offspring_channels = []
        for i, (c1, c2) in enumerate(zip(self.hidden_channels, other.hidden_channels)):
            offspring_channels.append(c1 if random.random() < 0.5 else c2)
        
        return AdaptivePrototypicalNetwork(
            input_channels=self.input_channels,
            hidden_channels=offspring_channels,
            output_dim=self.output_dim
        )
```

## 🎓 Training Architecture

### Meta-Learning Training Loop

```python
class MetaLearningTrainer(BaseTrainer):
    def train_episode(self, episode_data):
        """Train on a single episode."""
        support_images, support_labels, query_images, query_labels = episode_data
        
        # Forward pass
        logits = self.model(support_images, support_labels, query_images)
        
        # Compute loss
        loss = F.cross_entropy(logits, query_labels)
        
        # Backward pass
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        # Compute accuracy
        accuracy = (logits.argmax(dim=1) == query_labels).float().mean()
        
        return {"loss": loss.item(), "accuracy": accuracy.item()}
```

### Continual Learning Integration

```python
class ContinualLearningTrainer(BaseTrainer):
    def __init__(self, model, method="ewc", ewc_lambda=5000.0):
        super().__init__(model)
        self.method = method
        self.ewc_lambda = ewc_lambda
        self.fisher_information = {}
        self.optimal_params = {}
    
    def train_task(self, task_data, epochs=50):
        """Train on a single task with continual learning."""
        for epoch in range(epochs):
            for batch in task_data:
                # Standard training loss
                loss = self.compute_task_loss(batch)
                
                # Add EWC regularization
                if self.method == "ewc" and self.fisher_information:
                    ewc_loss = self.compute_ewc_loss()
                    loss += self.ewc_lambda * ewc_loss
                
                # Update model
                self.update_model(loss)
        
        # Update Fisher information after task
        self.update_fisher_information(task_data)
```

## Evolution Architecture

### Population Management

```python
class EvolutionaryStrategy:
    def __init__(self, population_size=6, generations=10):
        self.population_size = population_size
        self.generations = generations
    
    def evolve(self, initial_population, fitness_fn):
        """Evolve the population over multiple generations."""
        population = initial_population
        
        for generation in range(self.generations):
            # Evaluate fitness
            fitnesses = [fitness_fn(individual) for individual in population]
            
            # Selection
            parents = self.tournament_selection(population, fitnesses)
            
            # Reproduction
            offspring = []
            for i in range(0, len(parents), 2):
                child1, child2 = self.crossover(parents[i], parents[i+1])
                offspring.extend([self.mutate(child1), self.mutate(child2)])
            
            # Survival selection
            population = self.select_survivors(population + offspring)
        
        return max(population, key=fitness_fn)
```

## Configuration Architecture

### Hierarchical Configuration

```yaml
# Base configuration
defaults:
  - model: prototypical
  - dataset: omniglot  
  - training: meta_learning
  - _self_

# Override specific components
model:
  hidden_channels: [64, 128, 256, 512]

training:
  episodes: 2000
  learning_rate: 0.0001
```

### Configuration Management

```python
from omegaconf import OmegaConf
from hydra import initialize, compose

class ConfigManager:
    @staticmethod
    def load_config(config_name="default"):
        with initialize(config_path="../config"):
            cfg = compose(config_name=config_name)
        return cfg
    
    @staticmethod
    def validate_config(cfg):
        """Validate configuration parameters."""
        required_keys = ["model", "training", "dataset"]
        for key in required_keys:
            if key not in cfg:
                raise ValueError(f"Missing required config section: {key}")
```

## Explainability Architecture

### Multi-Method Explanation Pipeline

```python
class ExplanationPipeline:
    def __init__(self, model, methods=None):
        self.model = model
        self.methods = methods or ["gradcam", "integrated_gradients", "lime"]
        self.explainers = self._initialize_explainers()
    
    def explain(self, input_data, target_class=None):
        """Generate explanations using multiple methods."""
        explanations = {}
        
        for method_name in self.methods:
            explainer = self.explainers[method_name]
            explanation = explainer.explain(input_data, target_class)
            explanations[method_name] = explanation
        
        return explanations
    
    def visualize(self, explanations, save_path=None):
        """Create comprehensive visualization."""
        # Implementation for multi-method visualization
        pass
```

## Evaluation Architecture

### Comprehensive Benchmarking

```python
class ModelBenchmark:
    def __init__(self, models, datasets, metrics):
        self.models = models
        self.datasets = datasets 
        self.metrics = metrics
    
    def run_benchmark(self, episodes=1000):
        """Run comprehensive benchmark."""
        results = {}
        
        for model_name, model in self.models.items():
            model_results = {}
            
            for dataset_name, dataset in self.datasets.items():
                dataset_results = self.evaluate_model_on_dataset(
                    model, dataset, episodes
                )
                model_results[dataset_name] = dataset_results
            
            results[model_name] = model_results
        
        return results
```

## Deployment Architecture

### Docker Integration

```dockerfile
# Multi-stage build for optimization
FROM python:3.9-slim as base
WORKDIR /app

# Production stage
FROM base as production
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
RUN pip install -e .

# Development stage  
FROM base as development
COPY requirements-dev.txt .
RUN pip install -r requirements-dev.txt
COPY . .
RUN pip install -e ".[dev]"
```

### Service Orchestration

```yaml
# docker-compose.yml
services:
  training:
    build: .
    command: python -m self_improving_nn.scripts.train
    volumes:
      - ./data:/app/data
      - ./checkpoints:/app/checkpoints
    
  tensorboard:
    build: .
    command: tensorboard --logdir=/app/logs
    ports:
      - "6006:6006"
    
  jupyter:
    build: .
    command: jupyter lab --ip=0.0.0.0 --allow-root
    ports:
      - "8888:8888"
```

## Extensibility Points

The framework provides several extension points:

### 1. Custom Models
```python
class MyCustomModel(BaseModel):
    def __init__(self, **kwargs):
        super().__init__()
        # Your initialization
    
    def forward(self, *args, **kwargs):
        # Your forward implementation
        pass
```

### 2. Custom Training Strategies
```python
class MyCustomTrainer(BaseTrainer):
    def train_step(self, batch):
        # Your training logic
        pass
```

### 3. Custom Datasets
```python
class MyCustomDataset(BaseDataset):
    def __getitem__(self, index):
        # Your data loading logic
        pass
```

### 4. Custom Explanation Methods
```python
class MyCustomExplainer(BaseExplainer):
    def explain(self, input_data, target=None):
        # Your explanation logic
        pass
```

## Performance Considerations

### Memory Management
- Automatic gradient accumulation for large batches
- Model checkpointing for long training runs
- Efficient data loading with PyTorch DataLoader

### Computational Efficiency
- GPU acceleration throughout the pipeline
- Mixed precision training support
- Distributed training capabilities

### Scalability
- Modular design enables horizontal scaling
- Configuration-driven experiments
- Docker containerization for cloud deployment

## What's Next?

Now that you understand the architecture:

1. **[Configuration Guide](../user-guide/configuration.md)** - Learn to configure components
2. **[API Reference](../api/core.md)** - Explore detailed API docs
3. **[Custom Models Tutorial](../tutorials/custom-models.md)** - Build your own components
4. **[Deployment Guide](../examples/deployment.md)** - Deploy in production

---

The modular architecture makes Self-Improving Neural Networks both powerful and flexible. Each component can be used independently or combined for complex workflows, enabling everything from quick prototypes to production deployments.
