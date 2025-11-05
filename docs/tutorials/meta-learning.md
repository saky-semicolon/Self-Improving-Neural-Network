# Meta-Learning Tutorial

This comprehensive tutorial will guide you through implementing meta-learning with Self-Improving Neural Networks. You'll learn to train models that can rapidly adapt to new tasks with minimal data using Prototypical Networks.

## What You'll Learn

- **Few-shot learning fundamentals** and meta-learning concepts
- **Prototypical Networks** implementation and training
- **Episodic training** for meta-learning scenarios  
- **Evaluation** of few-shot learning performance
- **Advanced techniques** like adaptive architectures

## Background

### Meta-Learning Concepts

**Meta-learning** (learning to learn) enables models to quickly adapt to new tasks using prior experience. In few-shot learning:

- **Support Set**: Few labeled examples of new classes
- **Query Set**: Unlabeled examples to classify
- **Episode**: A training iteration with support and query sets
- **N-way K-shot**: N classes with K examples each in support set

### Prototypical Networks

Prototypical Networks learn a metric space where classification is performed by computing distances to prototype representations of each class.

```mermaid
graph LR
    A[Support Images] --> B[Encoder]
    B --> C[Support Features]
    C --> D[Class Prototypes]
    
    E[Query Images] --> F[Encoder]
    F --> G[Query Features]
    G --> H[Distance to Prototypes]
    H --> I[Classification]
    
    style D fill:#e1f5fe
    style I fill:#e8f5e8
```

## Getting Started

### Step 1: Environment Setup

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Import framework components
from self_improving_nn import PrototypicalNetwork, MetaLearningTrainer
from self_improving_nn.datasets import OmniglotDataset, MiniImageNetDataset
from self_improving_nn.utils import set_seed, get_device

# Set random seed for reproducibility
set_seed(42)
device = get_device()
print(f"Using device: {device}")
```

### Step 2: Load and Explore Data

```python
# Load Omniglot dataset for character recognition
dataset = OmniglotDataset(
    root="./data",
    download=True,
    ways=5,          # 5 classes per episode
    shots=1,         # 1 example per class in support set
    queries=15,      # 15 examples per class in query set
    episodes=1000    # Total episodes for training
)

print(f"Dataset loaded: {len(dataset)} episodes")
print(f"Image shape: {dataset[0][0].shape}")

# Visualize a sample episode
def visualize_episode(dataset, episode_idx=0):
    """Visualize support and query sets from an episode."""
    support_images, support_labels, query_images, query_labels = dataset[episode_idx]
    
    fig, axes = plt.subplots(2, 10, figsize=(15, 6))
    
    # Plot support set (1 image per class)
    for i in range(5):
        axes[0, i].imshow(support_images[i, 0], cmap='gray')
        axes[0, i].set_title(f"Support Class {support_labels[i]}")
        axes[0, i].axis('off')
    
    # Plot first 5 query images
    for i in range(5):
        axes[1, i].imshow(query_images[i, 0], cmap='gray')
        axes[1, i].set_title(f"Query Class {query_labels[i]}")
        axes[1, i].axis('off')
    
    # Hide remaining subplots
    for i in range(5, 10):
        axes[0, i].axis('off')
        axes[1, i].axis('off')
    
    plt.tight_layout()
    plt.show()

visualize_episode(dataset)
```

## 🧠 Building the Model

### Step 3: Create Prototypical Network

```python
# Create the model
model = PrototypicalNetwork(
    input_channels=1,              # Grayscale images
    hidden_channels=[64, 64, 64, 64],  # 4 conv layers with 64 channels each
    output_dim=64                  # Feature dimension
)

print(f"Model created with {model.get_num_parameters():,} parameters")
print(model)

# Move model to device
model = model.to(device)
```

### Step 4: Understanding Model Components

```python
# Examine model architecture
def analyze_model(model, input_shape=(1, 28, 28)):
    """Analyze model architecture and feature progression."""
    model.eval()
    
    # Create dummy input
    x = torch.randn(1, *input_shape).to(device)
    
    print("Model Architecture Analysis:")
    print("=" * 50)
    
    # Forward pass through encoder layers
    current_input = x
    for i, layer in enumerate(model.encoder.layers):
        current_input = layer(current_input)
        print(f"Layer {i+1} output shape: {current_input.shape}")
    
    # Final global average pooling and linear layer
    final_features = model.encoder(x)
    print(f"Final feature shape: {final_features.shape}")
    
    return final_features

# Analyze the model
features = analyze_model(model)
```

## 🎓 Training Setup

### Step 5: Configure Training

```python
# Create trainer
trainer = MetaLearningTrainer(
    model=model,
    device=device,
    learning_rate=1e-3
)

# Setup optimizer and scheduler  
trainer.setup_optimizer("adam")
trainer.setup_scheduler("step", step_size=1000, gamma=0.5)

print("Trainer configured successfully")
```

### Step 6: Custom Training Loop (Advanced)

```python
def train_prototypical_network(
    model, 
    dataset, 
    episodes=1000,
    log_interval=100,
    device="cuda"
):
    """
    Custom training loop for Prototypical Networks.
    
    Args:
        model: Prototypical Network model
        dataset: Few-shot learning dataset
        episodes: Number of training episodes
        log_interval: Logging frequency
        device: Training device
    """
    
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1000, gamma=0.5)
    
    episode_losses = []
    episode_accuracies = []
    
    for episode in range(episodes):
        # Get episode data
        support_images, support_labels, query_images, query_labels = dataset[episode]
        
        # Move to device
        support_images = support_images.to(device)
        support_labels = support_labels.to(device)
        query_images = query_images.to(device)
        query_labels = query_labels.to(device)
        
        # Forward pass
        logits = model(support_images, support_labels, query_images)
        
        # Compute loss
        loss = F.cross_entropy(logits, query_labels)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        
        # Compute accuracy
        predictions = logits.argmax(dim=1)
        accuracy = (predictions == query_labels).float().mean()
        
        # Store metrics
        episode_losses.append(loss.item())
        episode_accuracies.append(accuracy.item())
        
        # Log progress
        if (episode + 1) % log_interval == 0:
            avg_loss = np.mean(episode_losses[-log_interval:])
            avg_accuracy = np.mean(episode_accuracies[-log_interval:])
            
            print(f"Episode {episode+1:4d}/{episodes} | "
                  f"Loss: {avg_loss:.4f} | "
                  f"Accuracy: {avg_accuracy:.4f} | "
                  f"LR: {scheduler.get_last_lr()[0]:.6f}")
    
    return episode_losses, episode_accuracies

# Train the model
print("Starting training...")
losses, accuracies = train_prototypical_network(
    model=model,
    dataset=dataset, 
    episodes=2000,
    log_interval=100,
    device=device
)

print("Training completed!")
```

## Training Analysis

### Step 7: Visualize Training Progress

```python
def plot_training_curves(losses, accuracies, window_size=50):
    """Plot training loss and accuracy curves."""
    
    # Smooth curves using moving average
    def smooth_curve(data, window_size):
        smoothed = []
        for i in range(len(data)):
            start_idx = max(0, i - window_size // 2)
            end_idx = min(len(data), i + window_size // 2 + 1)
            smoothed.append(np.mean(data[start_idx:end_idx]))
        return smoothed
    
    smooth_losses = smooth_curve(losses, window_size)
    smooth_accuracies = smooth_curve(accuracies, window_size)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Plot loss
    ax1.plot(losses, alpha=0.3, color='blue', label='Raw Loss')
    ax1.plot(smooth_losses, color='blue', label='Smoothed Loss')
    ax1.set_xlabel('Episode')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training Loss')
    ax1.legend()
    ax1.grid(True)
    
    # Plot accuracy
    ax2.plot(accuracies, alpha=0.3, color='red', label='Raw Accuracy')
    ax2.plot(smooth_accuracies, color='red', label='Smoothed Accuracy')
    ax2.set_xlabel('Episode')
    ax2.set_ylabel('Accuracy')
    ax2.set_title('Training Accuracy')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    plt.show()
    
    # Print final statistics
    final_loss = np.mean(losses[-100:])
    final_accuracy = np.mean(accuracies[-100:])
    print(f"Final Loss (last 100 episodes): {final_loss:.4f}")
    print(f"Final Accuracy (last 100 episodes): {final_accuracy:.4f}")

plot_training_curves(losses, accuracies)
```

## Model Evaluation

### Step 8: Comprehensive Evaluation

```python
def evaluate_few_shot_performance(
    model, 
    dataset, 
    episodes=600,
    device="cuda"
):
    """
    Evaluate few-shot learning performance.
    
    Args:
        model: Trained model
        dataset: Test dataset  
        episodes: Number of test episodes
        device: Evaluation device
    
    Returns:
        Dictionary with evaluation metrics
    """
    
    model.eval()
    
    episode_accuracies = []
    episode_losses = []
    class_accuracies = {i: [] for i in range(5)}  # For 5-way classification
    
    with torch.no_grad():
        for episode in range(episodes):
            # Get episode data
            support_images, support_labels, query_images, query_labels = dataset[episode]
            
            # Move to device
            support_images = support_images.to(device)
            support_labels = support_labels.to(device) 
            query_images = query_images.to(device)
            query_labels = query_labels.to(device)
            
            # Forward pass
            logits = model(support_images, support_labels, query_images)
            
            # Compute metrics
            loss = F.cross_entropy(logits, query_labels)
            predictions = logits.argmax(dim=1)
            accuracy = (predictions == query_labels).float().mean()
            
            episode_accuracies.append(accuracy.item())
            episode_losses.append(loss.item())
            
            # Per-class accuracy
            for class_id in range(5):
                class_mask = query_labels == class_id
                if class_mask.sum() > 0:
                    class_acc = (predictions[class_mask] == query_labels[class_mask]).float().mean()
                    class_accuracies[class_id].append(class_acc.item())
    
    # Compute statistics
    mean_accuracy = np.mean(episode_accuracies)
    std_accuracy = np.std(episode_accuracies)
    confidence_interval = 1.96 * std_accuracy / np.sqrt(len(episode_accuracies))
    
    results = {
        'mean_accuracy': mean_accuracy,
        'std_accuracy': std_accuracy,
        'confidence_interval': confidence_interval,
        'mean_loss': np.mean(episode_losses),
        'per_class_accuracy': {k: np.mean(v) for k, v in class_accuracies.items()},
        'all_accuracies': episode_accuracies
    }
    
    return results

# Evaluate the model
print("Evaluating model performance...")
results = evaluate_few_shot_performance(model, dataset, episodes=600)

print("Evaluation Results:")
print("=" * 50)
print(f"Mean Accuracy: {results['mean_accuracy']:.4f} ± {results['confidence_interval']:.4f}")
print(f"Standard Deviation: {results['std_accuracy']:.4f}")
print(f"Mean Loss: {results['mean_loss']:.4f}")

print("\nPer-Class Accuracies:")
for class_id, acc in results['per_class_accuracy'].items():
    print(f"Class {class_id}: {acc:.4f}")
```

### Step 9: Visualize Model Predictions

```python
def visualize_model_predictions(model, dataset, episode_idx=0, device="cuda"):
    """Visualize model predictions on a sample episode."""
    
    model.eval()
    
    # Get episode data
    support_images, support_labels, query_images, query_labels = dataset[episode_idx]
    
    # Move to device
    support_images = support_images.to(device)
    support_labels = support_labels.to(device)
    query_images = query_images.to(device)
    query_labels = query_labels.to(device)
    
    # Get predictions
    with torch.no_grad():
        logits = model(support_images, support_labels, query_images)
        predictions = logits.argmax(dim=1)
        confidences = F.softmax(logits, dim=1).max(dim=1)[0]
    
    # Plot results
    fig, axes = plt.subplots(3, 5, figsize=(15, 9))
    
    # Plot support set
    for i in range(5):
        axes[0, i].imshow(support_images[i, 0].cpu(), cmap='gray')
        axes[0, i].set_title(f"Support Class {support_labels[i].item()}")
        axes[0, i].axis('off')
    
    # Plot query images with predictions
    query_idx = 0
    for i in range(2):  # 2 rows of query examples
        for j in range(5):
            if query_idx < len(query_images):
                axes[i+1, j].imshow(query_images[query_idx, 0].cpu(), cmap='gray')
                
                true_label = query_labels[query_idx].item()
                pred_label = predictions[query_idx].item()
                confidence = confidences[query_idx].item()
                
                # Color code: green for correct, red for incorrect
                color = 'green' if pred_label == true_label else 'red'
                
                axes[i+1, j].set_title(
                    f"True: {true_label} | Pred: {pred_label}\n"
                    f"Conf: {confidence:.3f}",
                    color=color
                )
                axes[i+1, j].axis('off')
                query_idx += 1
            else:
                axes[i+1, j].axis('off')
    
    plt.tight_layout()
    plt.show()
    
    # Compute episode accuracy
    accuracy = (predictions == query_labels).float().mean()
    print(f"Episode Accuracy: {accuracy:.4f}")

# Visualize predictions
visualize_model_predictions(model, dataset, episode_idx=0)
```

## Advanced Techniques

### Step 10: Adaptive Prototypical Networks

```python
from self_improving_nn.models import AdaptivePrototypicalNetwork

# Create adaptive model for evolution
adaptive_model = AdaptivePrototypicalNetwork(
    input_channels=1,
    hidden_channels=[64, 64, 64, 64],
    output_dim=64
)

print(f"Adaptive model parameters: {adaptive_model.get_num_parameters():,}")

# Examine architecture parameters
arch_params = adaptive_model.get_architecture_params()
print("Architecture Parameters:")
for key, value in arch_params.items():
    print(f"  {key}: {value}")

# Demonstrate mutation
print("\nMutating architecture...")
adaptive_model.mutate_architecture(mutation_rate=0.3)

new_arch_params = adaptive_model.get_architecture_params()
print("New Architecture Parameters:")
for key, value in new_arch_params.items():
    print(f"  {key}: {value}")
```

### Step 11: Multi-Dataset Evaluation

```python
def evaluate_cross_dataset(model, datasets_config, device="cuda"):
    """Evaluate model on multiple datasets."""
    
    results = {}
    
    for dataset_name, config in datasets_config.items():
        print(f"Evaluating on {dataset_name}...")
        
        # Create dataset
        if dataset_name == "omniglot":
            dataset = OmniglotDataset(**config)
        elif dataset_name == "mini_imagenet":
            dataset = MiniImageNetDataset(**config)
        
        # Evaluate
        eval_results = evaluate_few_shot_performance(
            model, dataset, episodes=200, device=device
        )
        
        results[dataset_name] = eval_results
        
        print(f"{dataset_name} accuracy: "
              f"{eval_results['mean_accuracy']:.4f} ± "
              f"{eval_results['confidence_interval']:.4f}")
    
    return results

# Multi-dataset evaluation configuration
datasets_config = {
    "omniglot": {
        "root": "./data",
        "download": True,
        "ways": 5,
        "shots": 1, 
        "queries": 15,
        "episodes": 200
    }
    # Add more datasets as needed
}

# Evaluate across datasets
cross_results = evaluate_cross_dataset(model, datasets_config)
```

## Performance Analysis

### Step 12: Learning Curves Analysis

```python
def analyze_learning_curves(
    model_class,
    dataset,
    episodes_list=[100, 500, 1000, 2000],
    num_runs=3,
    device="cuda"
):
    """
    Analyze learning curves by training for different episode counts.
    """
    
    results = {}
    
    for episodes in episodes_list:
        print(f"Training for {episodes} episodes...")
        run_accuracies = []
        
        for run in range(num_runs):
            # Create fresh model
            model = model_class(
                input_channels=1,
                hidden_channels=[64, 64, 64, 64],
                output_dim=64
            ).to(device)
            
            # Train
            losses, accuracies = train_prototypical_network(
                model=model,
                dataset=dataset,
                episodes=episodes,
                log_interval=max(episodes//10, 50),
                device=device
            )
            
            # Evaluate
            eval_results = evaluate_few_shot_performance(
                model, dataset, episodes=100, device=device
            )
            
            run_accuracies.append(eval_results['mean_accuracy'])
            print(f"  Run {run+1}: {eval_results['mean_accuracy']:.4f}")
        
        results[episodes] = {
            'mean': np.mean(run_accuracies),
            'std': np.std(run_accuracies),
            'all': run_accuracies
        }
    
    return results

# Analyze learning curves (warning: computationally intensive)
# learning_results = analyze_learning_curves(PrototypicalNetwork, dataset)
```

## Model Persistence

### Step 13: Save and Load Models

```python
# Save the trained model
model_path = "prototypical_network_omniglot.pth"
model.save_model(model_path)
print(f"Model saved to {model_path}")

# Save additional training information
torch.save({
    'model_state_dict': model.state_dict(),
    'training_losses': losses,
    'training_accuracies': accuracies,
    'evaluation_results': results,
    'model_config': {
        'input_channels': 1,
        'hidden_channels': [64, 64, 64, 64],
        'output_dim': 64
    }
}, 'training_checkpoint.pth')

# Load model
def load_trained_model(model_path, device="cuda"):
    """Load a trained Prototypical Network."""
    
    # Create model with same architecture
    model = PrototypicalNetwork(
        input_channels=1,
        hidden_channels=[64, 64, 64, 64],
        output_dim=64
    )
    
    # Load state dict
    model.load_model(model_path, device=device)
    
    return model

# Load the model
loaded_model = load_trained_model(model_path, device=device)
print("Model loaded successfully")

# Verify loaded model performance
loaded_results = evaluate_few_shot_performance(loaded_model, dataset, episodes=100)
print(f"Loaded model accuracy: {loaded_results['mean_accuracy']:.4f}")
```

## Key Takeaways

### What You've Learned

1. **Meta-Learning Fundamentals**: Understanding few-shot learning and episodic training
2. **Prototypical Networks**: Implementation and training of prototype-based classifiers
3. **Evaluation Methodology**: Proper evaluation of few-shot learning models
4. **Advanced Techniques**: Adaptive architectures and cross-dataset evaluation

### Best Practices

1. **Data Preparation**: Ensure balanced episodes and proper data augmentation
2. **Training Monitoring**: Track both loss and accuracy during training
3. **Evaluation Protocol**: Use sufficient episodes for reliable evaluation statistics
4. **Model Selection**: Consider architecture size vs. performance trade-offs

### Next Steps

1. **Experiment with different architectures**: Try ResNet backbones or attention mechanisms
2. **Explore other datasets**: Test on Mini-ImageNet, Tiered-ImageNet, or custom datasets  
3. **Advanced meta-learning**: Implement MAML, Reptile, or other meta-learning algorithms
4. **Cross-domain adaptation**: Combine meta-learning with domain adaptation techniques

## 🔗 Related Tutorials

- **[Neural Architecture Search](nas.md)** - Evolve your meta-learning architectures
- **[Lifelong Learning](lifelong-learning.md)** - Combine meta-learning with continual learning
- **[Multi-Modal Learning](multi-modal.md)** - Extend to text and audio domains
- **[Model Interpretation](interpretation.md)** - Understand what your models learn

---

This tutorial provided a comprehensive introduction to meta-learning with Self-Improving Neural Networks. The framework's modular design makes it easy to experiment with different architectures, datasets, and training strategies while maintaining clean, reproducible code.
