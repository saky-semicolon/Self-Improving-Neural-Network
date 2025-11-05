# Basic Usage Examples

This page provides practical examples of using the Self-Improving Neural Networks framework for common tasks.

## Quick Start Examples

### Hello World: First Meta-Learning Model

```python
"""
Minimal example: Train a Prototypical Network on Omniglot.
Expected training time: ~5 minutes on GPU
"""

from self_improving_nn import PrototypicalNetwork, MetaLearningTrainer
from self_improving_nn.datasets import OmniglotDataset

# Load dataset
dataset = OmniglotDataset(
    root="./data", 
    download=True,
    ways=5, shots=1, queries=15
)

# Create model
model = PrototypicalNetwork(
    input_channels=1, 
    hidden_channels=[64, 64, 64, 64]
)

# Train
trainer = MetaLearningTrainer(model, device="cuda")
results = trainer.train(dataset, episodes=1000)

print(f"Final accuracy: {results['accuracy']:.3f}")
# Expected output: Final accuracy: 0.847
```

### Configuration-Based Training

```python
"""
Example using YAML configuration files for reproducible experiments.
"""

import hydra
from omegaconf import DictConfig

@hydra.main(version_base=None, config_path="config", config_name="meta_learning")
def train_with_config(cfg: DictConfig):
    # Components are automatically instantiated from config
    model = hydra.utils.instantiate(cfg.model)
    dataset = hydra.utils.instantiate(cfg.dataset)
    trainer = hydra.utils.instantiate(cfg.training, model=model)
    
    # Train model
    results = trainer.train(dataset, **cfg.training.params)
    
    # Save model
    model.save_model(f"model_{cfg.dataset.name}_{cfg.model.name}.pth")
    
    return results

if __name__ == "__main__":
    train_with_config()
```

Run with:
```bash
python train.py --config-name=meta_learning model.hidden_channels=[128,256,128]
```

## Evolution Examples

### Evolve Network Architecture

```python
"""
Use evolutionary algorithms to find optimal architectures.
"""

from self_improving_nn.evolution import EvolutionaryStrategy
from self_improving_nn.models import AdaptivePrototypicalNetwork
from self_improving_nn.datasets import OmniglotDataset

# Create population
population = [
    AdaptivePrototypicalNetwork(
        input_channels=1,
        hidden_channels=[64, 64, 64, 64]
    ) for _ in range(6)
]

# Setup evolution
evolution = EvolutionaryStrategy(
    population_size=6,
    generations=10,
    mutation_rate=0.3
)

# Define fitness function
dataset = OmniglotDataset(root="./data", episodes=100)

def fitness_function(model):
    trainer = MetaLearningTrainer(model, device="cuda")
    results = trainer.evaluate(dataset, episodes=50)
    return results['accuracy']

# Evolve population
best_model = evolution.evolve(population, fitness_function)

print("Best architecture:")
print(best_model.get_architecture_params())
```

### Multi-Objective Evolution

```python
"""
Optimize for multiple objectives: accuracy vs model size.
"""

from self_improving_nn.evolution import NSGAIIEvolution

# Multi-objective fitness function
def multi_objective_fitness(model):
    # Evaluate accuracy
    trainer = MetaLearningTrainer(model, device="cuda")
    results = trainer.evaluate(dataset, episodes=50)
    accuracy = results['accuracy']
    
    # Count parameters (minimize)
    param_count = model.get_num_parameters()
    param_penalty = param_count / 1e6  # Normalize to millions
    
    return {
        'accuracy': accuracy,        # Maximize
        'param_penalty': -param_penalty  # Minimize (negative for maximization)
    }

# NSGA-II evolution
evolution = NSGAIIEvolution(
    population_size=10,
    generations=15,
    objectives=['accuracy', 'param_penalty']
)

pareto_front = evolution.evolve(population, multi_objective_fitness)

print(f"Found {len(pareto_front)} optimal solutions")
for i, model in enumerate(pareto_front):
    arch = model.get_architecture_params()
    params = model.get_num_parameters()
    print(f"Solution {i+1}: {params:,} parameters, channels: {arch['hidden_channels']}")
```

## Continual Learning Examples

### Sequential Task Learning

```python
"""
Train on multiple tasks sequentially without forgetting.
"""

from self_improving_nn.training import ContinualLearningTrainer
from self_improving_nn.datasets import SplitCIFAR10Dataset

# Setup continual learning
dataset = SplitCIFAR10Dataset(
    root="./data",
    download=True,
    num_tasks=5,
    classes_per_task=2
)

model = PrototypicalNetwork(input_channels=3, hidden_channels=[64, 128, 256, 128])

trainer = ContinualLearningTrainer(
    model=model,
    method="ewc",          # Elastic Weight Consolidation
    ewc_lambda=5000.0,
    device="cuda"
)

# Train on each task sequentially
all_accuracies = []

for task_id in range(5):
    print(f"Training on Task {task_id + 1}/5")
    
    # Get task data
    task_data = dataset.get_task(task_id)
    
    # Train on current task
    trainer.train_task(task_data, epochs=50)
    
    # Evaluate on all seen tasks
    task_accuracies = []
    for eval_task_id in range(task_id + 1):
        eval_data = dataset.get_task(eval_task_id)
        results = trainer.evaluate_task(eval_data)
        task_accuracies.append(results['accuracy'])
        print(f"  Task {eval_task_id + 1} accuracy: {results['accuracy']:.3f}")
    
    all_accuracies.append(task_accuracies)
    
    # Compute forgetting measure
    if task_id > 0:
        forgetting = trainer.compute_forgetting_measure(all_accuracies)
        print(f"  Average forgetting: {forgetting:.3f}")

# Final evaluation
avg_accuracy = sum(all_accuracies[-1]) / len(all_accuracies[-1])
print(f"Final average accuracy: {avg_accuracy:.3f}")
```

### Experience Replay

```python
"""
Use experience replay buffer to mitigate catastrophic forgetting.
"""

trainer = ContinualLearningTrainer(
    model=model,
    method="replay",
    replay_buffer_size=1000,
    replay_batch_size=32,
    device="cuda"
)

# Training loop automatically manages replay buffer
for task_id in range(5):
    task_data = dataset.get_task(task_id)
    trainer.train_task(task_data, epochs=50)
    
    # Buffer automatically stores examples from each task
    buffer_stats = trainer.get_buffer_stats()
    print(f"Buffer contains {buffer_stats['total_samples']} samples from {buffer_stats['num_tasks']} tasks")
```

## Cross-Domain Examples

### Multi-Modal Learning

```python
"""
Train on multiple modalities: vision, text, and audio.
"""

from self_improving_nn.models import MultiModalPrototypicalNetwork
from self_improving_nn.datasets import MultiModalDataset

# Create multi-modal model
model = MultiModalPrototypicalNetwork(
    vision_encoder_params={'input_channels': 3, 'hidden_channels': [64, 128, 256]},
    text_encoder_params={'vocab_size': 10000, 'embedding_dim': 300},
    audio_encoder_params={'n_mels': 80, 'hidden_dim': 256},
    fusion_dim=512
)

# Load multi-modal dataset
dataset = MultiModalDataset(
    root="./data",
    modalities=['vision', 'text', 'audio'],
    ways=5, shots=1, queries=15
)

# Train multi-modal model
trainer = MetaLearningTrainer(model, device="cuda")
results = trainer.train(dataset, episodes=2000)

print(f"Multi-modal accuracy: {results['accuracy']:.3f}")
```

### Domain Adaptation

```python
"""
Adapt from source domain (CIFAR-10) to target domain (SVHN).
"""

from self_improving_nn.training import DomainAdaptationTrainer
from self_improving_nn.datasets import CIFAR10Dataset, SVHNDataset

# Source and target datasets
source_dataset = CIFAR10Dataset(root="./data", train=True, download=True)
target_dataset = SVHNDataset(root="./data", train=True, download=True)

# Domain adaptation model
from self_improving_nn.models import DomainAdaptationNetwork

model = DomainAdaptationNetwork(
    backbone="resnet18",
    num_classes=10,
    domain_adaptation_method="dann"  # Domain Adversarial Neural Network
)

# Domain adaptation trainer
trainer = DomainAdaptationTrainer(
    model=model,
    source_dataset=source_dataset,
    target_dataset=target_dataset,
    adaptation_method="dann",
    device="cuda"
)

# Train with domain adaptation
results = trainer.train(epochs=100, adaptation_weight=0.1)

print(f"Source domain accuracy: {results['source_accuracy']:.3f}")
print(f"Target domain accuracy: {results['target_accuracy']:.3f}")
```

## Explainability Examples

### Model Interpretation

```python
"""
Generate explanations for model predictions.
"""

from self_improving_nn.explainability import (
    GradCAM, IntegratedGradients, LIMEExplainer, SHAPExplainer
)
import matplotlib.pyplot as plt

# Load trained model
model = PrototypicalNetwork.load_from_checkpoint("best_model.pth")
model.eval()

# Setup explanation methods
explainers = {
    'gradcam': GradCAM(model, target_layer='encoder.layers.3.conv'),
    'integrated_gradients': IntegratedGradients(model),
    'lime': LIMEExplainer(model),
    'shap': SHAPExplainer(model)
}

# Get sample data
dataset = OmniglotDataset(root="./data", ways=5, shots=1, queries=5)
support_images, support_labels, query_images, query_labels = dataset[0]

# Generate explanations for first query image
query_image = query_images[0:1]  # Single image
explanations = {}

for method_name, explainer in explainers.items():
    print(f"Generating {method_name} explanation...")
    explanation = explainer.explain(
        query_image, 
        support_images, 
        support_labels,
        target_class=query_labels[0]
    )
    explanations[method_name] = explanation

# Visualize explanations
fig, axes = plt.subplots(2, 3, figsize=(15, 10))

# Original image
axes[0, 0].imshow(query_image[0, 0], cmap='gray')
axes[0, 0].set_title('Original Image')
axes[0, 0].axis('off')

# Explanation visualizations
for idx, (method, explanation) in enumerate(explanations.items()):
    row, col = divmod(idx + 1, 3)
    axes[row, col].imshow(explanation, cmap='jet' if 'grad' in method else 'RdBu')
    axes[row, col].set_title(f'{method.replace("_", " ").title()}')
    axes[row, col].axis('off')

plt.tight_layout()
plt.savefig('model_explanations.png', dpi=300, bbox_inches='tight')
plt.show()
```

### Batch Explanation Generation

```python
"""
Generate explanations for multiple samples and save results.
"""

from self_improving_nn.explainability import ExplanationPipeline

# Create explanation pipeline
pipeline = ExplanationPipeline(
    model=model,
    methods=['gradcam', 'integrated_gradients', 'lime'],
    output_dir='./explanations'
)

# Generate explanations for dataset subset
dataset_subset = dataset[:50]  # First 50 episodes

results = pipeline.explain_dataset(
    dataset_subset,
    save_visualizations=True,
    generate_report=True
)

print(f"Generated explanations for {len(results)} episodes")
print(f"Report saved to: {pipeline.output_dir}/explanation_report.html")
```

## Evaluation Examples

### Comprehensive Benchmarking

```python
"""
Benchmark multiple models across different datasets and metrics.
"""

from self_improving_nn.evaluation import ModelBenchmark

# Models to evaluate
models = {
    'baseline': PrototypicalNetwork(input_channels=1, hidden_channels=[64, 64, 64, 64]),
    'evolved': AdaptivePrototypicalNetwork.load_from_checkpoint('evolved_model.pth'),
    'continual': PrototypicalNetwork.load_from_checkpoint('continual_model.pth')
}

# Load trained weights
for name, model in models.items():
    if hasattr(model, 'load_state_dict'):
        checkpoint = torch.load(f'{name}_model.pth')
        model.load_state_dict(checkpoint)

# Datasets for evaluation
datasets = {
    'omniglot': OmniglotDataset(root="./data", ways=5, shots=1, queries=15),
    'mini_imagenet': MiniImageNetDataset(root="./data", ways=5, shots=1, queries=15)
}

# Evaluation metrics
metrics = ['accuracy', 'f1_score', 'inference_time', 'parameter_count']

# Create benchmark
benchmark = ModelBenchmark(
    models=models,
    datasets=datasets,
    metrics=metrics,
    episodes=500  # Episodes per evaluation
)

# Run comprehensive benchmark
results = benchmark.run()

# Generate report
report_path = benchmark.generate_report(
    results,
    output_path='benchmark_results.html',
    include_statistical_tests=True,
    confidence_level=0.95
)

print(f"Benchmark complete! Report saved to: {report_path}")

# Print summary
for model_name in models.keys():
    for dataset_name in datasets.keys():
        acc = results[model_name][dataset_name]['accuracy']
        std = results[model_name][dataset_name]['accuracy_std']
        print(f"{model_name} on {dataset_name}: {acc:.3f} ± {std:.3f}")
```

### Statistical Analysis

```python
"""
Perform statistical analysis of model performance.
"""

from self_improving_nn.evaluation import StatisticalAnalyzer
import numpy as np

# Compare two models statistically
model_a_results = [0.85, 0.87, 0.86, 0.88, 0.84]  # 5 runs
model_b_results = [0.82, 0.83, 0.84, 0.85, 0.81]  # 5 runs

analyzer = StatisticalAnalyzer()

# Perform t-test
t_stat, p_value = analyzer.paired_t_test(model_a_results, model_b_results)
print(f"T-test: t={t_stat:.3f}, p={p_value:.3f}")

# Check for significance
is_significant = analyzer.is_significant(p_value, alpha=0.05)
print(f"Statistically significant difference: {is_significant}")

# Compute confidence intervals
ci_a = analyzer.confidence_interval(model_a_results, confidence=0.95)
ci_b = analyzer.confidence_interval(model_b_results, confidence=0.95)

print(f"Model A: {np.mean(model_a_results):.3f} [{ci_a[0]:.3f}, {ci_a[1]:.3f}]")
print(f"Model B: {np.mean(model_b_results):.3f} [{ci_b[0]:.3f}, {ci_b[1]:.3f}]")

# Effect size (Cohen's d)
effect_size = analyzer.cohens_d(model_a_results, model_b_results)
print(f"Effect size (Cohen's d): {effect_size:.3f}")
```

## Deployment Examples

### Model Serving

```python
"""
Deploy model as a REST API using FastAPI.
"""

from fastapi import FastAPI, File, UploadFile
from PIL import Image
import torch
import io
from self_improving_nn import PrototypicalNetwork

app = FastAPI(title="Few-Shot Learning API")

# Load trained model
model = PrototypicalNetwork.load_from_checkpoint("production_model.pth")
model.eval()

@app.post("/predict")
async def predict(
    support_images: list[UploadFile] = File(...),
    query_image: UploadFile = File(...)
):
    """
    Few-shot classification endpoint.
    
    Args:
        support_images: List of support images (one per class)
        query_image: Query image to classify
    
    Returns:
        Prediction result with class probabilities
    """
    
    # Load and preprocess images
    support_tensors = []
    for img_file in support_images:
        img = Image.open(io.BytesIO(await img_file.read())).convert('L')
        tensor = transforms.ToTensor()(img).unsqueeze(0)
        support_tensors.append(tensor)
    
    support_images_tensor = torch.cat(support_tensors)
    support_labels = torch.arange(len(support_tensors))
    
    query_img = Image.open(io.BytesIO(await query_image.read())).convert('L')
    query_tensor = transforms.ToTensor()(query_img).unsqueeze(0)
    
    # Make prediction
    with torch.no_grad():
        logits = model(support_images_tensor, support_labels, query_tensor)
        probs = torch.softmax(logits, dim=1)[0]
    
    # Format response
    result = {
        "predicted_class": int(torch.argmax(probs)),
        "probabilities": probs.tolist(),
        "confidence": float(torch.max(probs))
    }
    
    return result

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
```

### Batch Processing

```python
"""
Process large batches of data efficiently.
"""

from torch.utils.data import DataLoader
from tqdm import tqdm

def batch_predict(model, dataset, batch_size=32, device="cuda"):
    """
    Process dataset in batches for efficient inference.
    """
    
    model.eval()
    model = model.to(device)
    
    dataloader = DataLoader(
        dataset, 
        batch_size=batch_size, 
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    predictions = []
    confidences = []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Processing batches"):
            support_images, support_labels, query_images, query_labels = batch
            
            # Move to device
            support_images = support_images.to(device)
            support_labels = support_labels.to(device)
            query_images = query_images.to(device)
            
            # Predict
            logits = model(support_images, support_labels, query_images)
            probs = torch.softmax(logits, dim=1)
            
            # Store results
            batch_predictions = torch.argmax(probs, dim=1).cpu().numpy()
            batch_confidences = torch.max(probs, dim=1)[0].cpu().numpy()
            
            predictions.extend(batch_predictions)
            confidences.extend(batch_confidences)
    
    return predictions, confidences

# Use batch processing
predictions, confidences = batch_predict(model, test_dataset, batch_size=64)

print(f"Processed {len(predictions)} samples")
print(f"Average confidence: {np.mean(confidences):.3f}")
```

## Utility Examples

### Custom Data Loading

```python
"""
Create custom dataset loader for your own data.
"""

from self_improving_nn.datasets import BaseFewShotDataset
from torchvision import transforms
import os
from PIL import Image

class CustomFewShotDataset(BaseFewShotDataset):
    """
    Custom few-shot dataset for your own data.
    
    Expected directory structure:
    data_root/
    ├── class_1/
    │   ├── img1.jpg
    │   └── img2.jpg
    └── class_2/
        ├── img1.jpg
        └── img2.jpg
    """
    
    def __init__(self, root, ways=5, shots=1, queries=15, **kwargs):
        self.root = root
        self.ways = ways
        self.shots = shots
        self.queries = queries
        
        # Load class directories
        self.classes = [d for d in os.listdir(root) 
                       if os.path.isdir(os.path.join(root, d))]
        
        # Load all image paths
        self.class_images = {}
        for class_name in self.classes:
            class_dir = os.path.join(root, class_name)
            images = [os.path.join(class_dir, f) 
                     for f in os.listdir(class_dir)
                     if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
            self.class_images[class_name] = images
        
        # Setup transforms
        self.transform = transforms.Compose([
            transforms.Resize((84, 84)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
    
    def __len__(self):
        return 1000  # Number of episodes
    
    def __getitem__(self, index):
        # Sample classes for this episode
        episode_classes = np.random.choice(self.classes, self.ways, replace=False)
        
        support_images = []
        support_labels = []
        query_images = []
        query_labels = []
        
        for label, class_name in enumerate(episode_classes):
            # Sample images for this class
            class_imgs = self.class_images[class_name]
            sampled_imgs = np.random.choice(class_imgs, 
                                          self.shots + self.queries, 
                                          replace=False)
            
            # Load and transform images
            for i, img_path in enumerate(sampled_imgs):
                img = Image.open(img_path).convert('RGB')
                img_tensor = self.transform(img)
                
                if i < self.shots:
                    support_images.append(img_tensor)
                    support_labels.append(label)
                else:
                    query_images.append(img_tensor)
                    query_labels.append(label)
        
        return (
            torch.stack(support_images),
            torch.tensor(support_labels),
            torch.stack(query_images),
            torch.tensor(query_labels)
        )

# Use custom dataset
custom_dataset = CustomFewShotDataset(
    root="./my_data",
    ways=3,
    shots=2,
    queries=10
)

print(f"Custom dataset created with {len(custom_dataset)} episodes")
```

### Model Export

```python
"""
Export models for different deployment scenarios.
"""

# Export to TorchScript for production
def export_to_torchscript(model, example_input, output_path):
    """Export model to TorchScript for production deployment."""
    model.eval()
    
    # Trace the model
    traced_model = torch.jit.trace(model, example_input)
    
    # Save traced model
    traced_model.save(output_path)
    
    print(f"Model exported to TorchScript: {output_path}")
    
    return traced_model

# Export to ONNX for cross-platform deployment
def export_to_onnx(model, example_input, output_path):
    """Export model to ONNX format."""
    model.eval()
    
    torch.onnx.export(
        model,
        example_input,
        output_path,
        export_params=True,
        opset_version=11,
        do_constant_folding=True,
        input_names=['support_images', 'support_labels', 'query_images'],
        output_names=['logits'],
        dynamic_axes={
            'support_images': {0: 'n_way', 1: 'k_shot'},
            'query_images': {0: 'n_queries'},
            'logits': {0: 'n_queries', 1: 'n_way'}
        }
    )
    
    print(f"Model exported to ONNX: {output_path}")

# Example usage
model = PrototypicalNetwork(input_channels=3, hidden_channels=[64, 128, 256])
example_support = torch.randn(5, 1, 3, 84, 84)  # 5-way, 1-shot
example_labels = torch.arange(5)
example_queries = torch.randn(25, 3, 84, 84)    # 5 queries per class

# Export models
export_to_torchscript(
    model, 
    (example_support, example_labels, example_queries),
    "model.pt"
)

export_to_onnx(
    model,
    (example_support, example_labels, example_queries), 
    "model.onnx"
)
```

These examples demonstrate the flexibility and power of the Self-Improving Neural Networks framework. Start with the basic examples and gradually explore more advanced features as you become comfortable with the framework.
