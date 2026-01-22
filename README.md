# Self-Improving Neural Networks.

<div align="center">
  <h3>A Comprehensive Framework for Self-Improving Neural Networks</h3>
  <p><em>Meta-Learning | Evolutionary Strategies | Continual Learning | Cross-Domain Adaptation | Explainable AI</em></p>
</div>

---

A comprehensive, production-ready framework that combines cutting-edge techniques in artificial intelligence to create systems that can learn, evolve, and adapt continuously. Our framework integrates meta-learning, evolutionary strategies, continual learning, cross-domain generalization, and explainable AI into a unified, modular architecture.

## Project Overview

Self-Improving Neural Networks is built with enterprise-grade architecture and industry-standard practices, providing researchers and practitioners with a robust foundation for developing adaptive AI systems. The framework has evolved from research notebooks into a fully modular Python package with comprehensive documentation, testing, and deployment capabilities.

## Key Features

### Meta-Learning
- **Prototypical Networks** for few-shot learning
- **Episodic training** support
- **Adaptive architectures** for evolution
- **N-way K-shot** learning scenarios

### Evolutionary Strategies  
- **NSGA-II** multi-objective optimization
- **Population-based** architecture search
- **Mutation and crossover** operations
- **Fitness evaluation** framework

### Continual Learning
- **Elastic Weight Consolidation (EWC)** 
- **Experience replay** buffers
- **Catastrophic forgetting** mitigation
- **Sequential task** learning

### Cross-Domain Adaptation
- **Multi-modal** support (Vision/Text/Audio)
- **Domain adaptation** algorithms  
- **Transfer learning** capabilities
- **Cross-domain** benchmarking

### Explainable AI
- **Grad-CAM** visualizations
- **Integrated Gradients**
- **LIME** explanations
- **SHAP** value analysis

### Evaluation & Benchmarking
- **Comprehensive** metric suites
- **Statistical analysis** tools
- **Automated report** generation
- **Performance** visualization

---

## 🚀 Project Overview

This research aims to push the boundary of adaptive intelligence by building a **self-improving neural network** that continuously evolves and generalizes across tasks and domains.  
The system is divided into six progressive stages (Jupyter Notebooks), each representing a core research component:

| Notebook | Title | Objective |
|----------|-------|-----------|
| 📒 1 | **Meta-Learning Pretraining** | Train a base model that rapidly adapts to new tasks with minimal data. |
| 📒 2 | **Evolutionary Strategies Integration** | Evolve the network’s architecture autonomously. |
| 📒 3 | **Continual Learning Experiments** | Enable sequential task learning without catastrophic forgetting. |
| 📒 4 | **Cross-Domain Generalization** | Adapt across vision, text, and speech modalities. |
| 📒 5 | **Evaluation & Benchmarking** | Aggregate results, benchmark against baselines, and generate paper-ready figures. |
| 📒 6 | **Explainability & Visualization (XAI)** | Make model decisions interpretable and explainable across modalities. |

---

## 🧩 Core Features

✅ **Meta-Learning (Few-Shot Learning)** – Quickly adapts to unseen tasks using algorithms like MAML or Prototypical Networks.  
✅ **Evolutionary Architecture Search** – Automatically mutates, crosses over, and selects better-performing architectures.  
✅ **Continual Lifelong Learning** – Preserves past knowledge with EWC, Replay Buffers, and Generative Replay.  
✅ **Cross-Domain Adaptation** – Generalizes across **CIFAR-100 (Vision)**, **AG News (Text)**, and **Google Speech Commands (Audio)**.  
✅ **Explainable AI (XAI)** – Grad-CAM, Integrated Gradients, LIME, SHAP, and Saliency Maps for model interpretability.  
✅ **Benchmark & Evaluation Tools** – Accuracy, F1-score, Forgetting Rate, Adaptation Speed, Computational Cost, and Transferability Heatmaps.  

## Repository Structure

```
self-improving-nn/
├── self_improving_nn/           # Main Python package
│   ├── core/                    # Foundation components
│   ├── models/                  # Neural network architectures
│   ├── training/                # Training strategies
│   ├── evolution/               # Evolutionary algorithms
│   ├── datasets/                # Dataset handling
│   ├── evaluation/              # Metrics and benchmarking
│   ├── explainability/          # Model interpretation
│   └── utils/                   # Utility functions
├── config/                      # YAML configuration files
├── docs/                        # MkDocs documentation
├── tests/                       # Comprehensive test suite
├── scripts/                     # CLI scripts
├── docker/                      # Docker configurations
├── requirements.txt             # Python dependencies
├── setup.py                     # Package installation
├── Makefile                     # Development commands
└── README.md                    # This file
```

---

## Installation

### From PyPI (Recommended)

```bash
pip install self-improving-nn
```

### From Source

```bash
git clone https://github.com/saky-semicolon/Self-Improving-NN.git
cd Self-Improving-NN
pip install -e .
```

### Docker

```bash
docker pull selfimprovingnn/framework:latest
docker run -it --gpus all selfimprovingnn/framework:latest
```

### Development Setup

```bash
git clone https://github.com/saky-semicolon/Self-Improving-NN.git
cd Self-Improving-NN

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # Linux/macOS
# or .venv\Scripts\activate  # Windows

# Install in development mode
pip install -e ".[dev,docs,notebooks]"

# Install pre-commit hooks
pre-commit install

# Run tests
make test
``` |

---

## ⚙️ Installation & Setup

### 1️⃣ Clone the Repository
```bash
git clone https://github.com/your-username/Self-Improving-Neural-Network.git
cd Self-Improving-Neural-Network
```

### 2️⃣ Create a Virtual Environment
```bash
python -m venv venv
source venv/bin/activate   # Linux / macOS
venv\Scriptsctivate      # Windows
```

### 3️⃣ Install Dependencies
```bash
pip install -r requirements.txt
```

Recommended extra packages for full functionality:
```bash
pip install captum lime shap librosa datasets
```

## Quick Start

### Basic Usage

```python
from self_improving_nn import PrototypicalNetwork, MetaLearningTrainer
from self_improving_nn.datasets import OmniglotDataset

# Load dataset
dataset = OmniglotDataset(root="./data", download=True)

# Create model
model = PrototypicalNetwork(
    input_channels=1, 
    hidden_channels=[64, 64, 64, 64]
)

# Setup trainer
trainer = MetaLearningTrainer(model=model, device="cuda")

# Train
trainer.train(dataset, episodes=1000, n_way=5, k_shot=1)
```

### Command Line Interface

The framework provides several CLI commands:

```bash
# Train a meta-learning model
self-improving-nn-train --config config/meta_learning.yaml

# Run evolutionary architecture search
self-improving-nn-evolve --config config/evolution.yaml

# Train with continual learning
self-improving-nn-continual --config config/continual_learning.yaml

# Cross-domain adaptation
self-improving-nn-cross-domain --config config/cross_domain.yaml

# Generate model explanations
self-improving-nn-explain --model-path models/best_model.pth

# Run comprehensive benchmarks
self-improving-nn-benchmark --config config/evaluation.yaml
```

### Configuration-Based Training

```python
import hydra
from omegaconf import DictConfig

@hydra.main(version_base=None, config_path="config", config_name="meta_learning")
def train_model(cfg: DictConfig):
    model = hydra.utils.instantiate(cfg.model)
    dataset = hydra.utils.instantiate(cfg.dataset)
    trainer = hydra.utils.instantiate(cfg.training, model=model)
    
    results = trainer.train(dataset, **cfg.training.params)
    return results

if __name__ == "__main__":
    train_model()
```

## Supported Datasets

| Dataset | Domain | Description | Use Case |
|---------|--------|-------------|----------|
| **Omniglot** | Vision | 1,623 characters from 50 alphabets | Few-shot learning |
| **MiniImageNet** | Vision | 100 classes, 600 examples each | Meta-learning benchmarks |
| **CIFAR-10/100** | Vision | Natural images classification | Cross-domain adaptation |
| **Split-CIFAR** | Vision | CIFAR split into sequential tasks | Continual learning |
| **Permuted MNIST** | Vision | MNIST with pixel permutations | Catastrophic forgetting tests |
| **CORe50** | Vision | Continuous object recognition | Lifelong learning |

## Architecture

The framework follows a modular architecture pattern:

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Core Module   │    │ Training Module │    │ Evolution Module│
│                 │    │                 │    │                 │
│ • Base Classes  │    │ • Meta-Learning │    │ • NSGA-II       │
│ • Interfaces    │    │ • Continual     │    │ • Mutations     │
│ • Factory       │    │ • Cross-Domain  │    │ • Selection     │
└─────────────────┘    └─────────────────┘    └─────────────────┘
         │                       │                       │
         └───────────────────────┼───────────────────────┘
                                 │
         ┌─────────────────────────────────────────────────────────┐
         │                  Unified Framework                      │
         │                                                         │
         │  ┌─────────────────┐  ┌─────────────────┐  ┌────────────┐
         │  │   Datasets      │  │   Evaluation    │  │ Explainable│
         │  │                 │  │                 │  │     AI     │
         │  │ • Few-Shot      │  │ • Metrics       │  │            │
         │  │ • Continual     │  │ • Benchmarking  │  │ • Grad-CAM │
         │  │ • Multi-Modal   │  │ • Statistical   │  │ • LIME     │
         │  └─────────────────┘  └─────────────────┘  │ • SHAP     │
         │                                            └────────────┘
         └─────────────────────────────────────────────────────────┘
```

## Research Applications

- **Continual Learning Systems**: Build AI that learns continuously without forgetting
- **Neural Architecture Search**: Automatically discover optimal network designs
- **Multi-Modal AI**: Create systems that work across vision, text, and audio
- **Explainable AI**: Develop interpretable AI for critical applications
- **Transfer Learning**: Leverage knowledge across domains and tasks
- **Lifelong Learning**: Create systems that adapt and improve over time  

## Documentation

Comprehensive documentation is available at our [documentation site](https://saky-semicolon.github.io/Self-Improving-NN/):

- **[Getting Started](docs/getting-started/installation.md)**: Installation and setup
- **[User Guide](docs/user-guide/configuration.md)**: Detailed usage instructions
- **[API Reference](docs/api/core.md)**: Complete API documentation
- **[Tutorials](docs/tutorials/meta-learning.md)**: Step-by-step tutorials
- **[Examples](docs/examples/basic-usage.md)**: Practical code examples

### Local Documentation

Run the documentation locally:

```bash
cd docs
mkdocs serve
```

## Contributing

We welcome contributions! Please see our [Contributing Guide](docs/development/contributing.md) for details.

### Development Workflow

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/amazing-feature`
3. Make your changes
4. Run tests: `make test`
5. Run linting: `make lint`
6. Commit your changes: `git commit -m 'Add amazing feature'`
7. Push to the branch: `git push origin feature/amazing-feature`
8. Open a Pull Request

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Citation

If you use this framework in your research, please cite:

```bibtex
@software{self_improving_nn2025,
  title={Self-Improving Neural Networks: A Comprehensive Framework},
  author={Self-Improving NN Team},
  year={2025},
  url={https://github.com/saky-semicolon/Self-Improving-NN},
  version={0.1.0}
}
```

## Acknowledgements

This framework builds upon foundational research in:

- **Meta-Learning**: Inspired by work from Chelsea Finn, Sergey Levine, and the MAML family of algorithms
- **Evolutionary Neural Architecture Search**: Building on research from DeepMind and Google Brain
- **Continual Learning**: Based on EWC, PackNet, and other continual learning approaches
- **Explainable AI**: Incorporating methods from the interpretability research community

### Dataset Acknowledgements

- **Omniglot**: Lake et al., "Human-level concept learning through probabilistic program induction"
- **MiniImageNet**: Vinyals et al., "Matching networks for one shot learning"
- **CIFAR-10/100**: Krizhevsky, "Learning multiple layers of features from tiny images"

## Community

- **GitHub Discussions**: [Ask questions and share ideas](https://github.com/saky-semicolon/Self-Improving-NN/discussions)
- **Issues**: [Report bugs and request features](https://github.com/saky-semicolon/Self-Improving-NN/issues)
- **Documentation**: [Read the full documentation](https://saky-semicolon.github.io/Self-Improving-NN/)

---

<div align="center">
  <p><strong>Ready to build self-improving AI?</strong></p>
  <p><a href="docs/getting-started/installation.md">Get Started</a> | <a href="docs/examples/basic-usage.md">Examples</a> | <a href="docs/api/core.md">API Reference</a></p>
</div>
