"""
Experience Replay buffer for continual learning.

Maintains a buffer of past experiences to mitigate catastrophic forgetting
by replaying old examples alongside new ones during training.
"""

from typing import Optional, Tuple, List
from collections import deque
import random
import torch

from ..utils.logging import get_logger

logger = get_logger(__name__)


class ReplayBuffer:
    """
    Simple replay buffer that stores experiences and allows sampling.
    
    Uses a circular buffer to maintain a fixed-size memory of past experiences.
    """
    
    def __init__(self, 
                 capacity: int,
                 device: torch.device = torch.device('cpu'),
                 seed: Optional[int] = None):
        """
        Initialize replay buffer.
        
        Args:
            capacity: Maximum number of experiences to store
            device: Device to store tensors on
            seed: Random seed for reproducible sampling
        """
        self.capacity = capacity
        self.device = device
        
        # Use deque with maxlen for automatic circular buffer behavior
        self.images = deque(maxlen=capacity)
        self.labels = deque(maxlen=capacity)
        
        if seed is not None:
            random.seed(seed)
        
        logger.info(f"Replay buffer initialized with capacity {capacity}")
    
    def add_batch(self, images: torch.Tensor, labels: torch.Tensor) -> None:
        """
        Add a batch of experiences to the buffer.
        
        Args:
            images: Batch of images to add
            labels: Corresponding labels
        """
        # Move to CPU for storage efficiency
        images_cpu = images.detach().cpu()
        labels_cpu = labels.detach().cpu()
        
        # Add each sample individually
        for i in range(images_cpu.size(0)):
            self.images.append(images_cpu[i])
            self.labels.append(labels_cpu[i])
    
    def add_sample(self, image: torch.Tensor, label: torch.Tensor) -> None:
        """
        Add a single experience to the buffer.
        
        Args:
            image: Single image to add
            label: Corresponding label
        """
        self.images.append(image.detach().cpu())
        self.labels.append(label.detach().cpu())
    
    def sample(self, batch_size: int) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """
        Sample a batch of experiences from the buffer.
        
        Args:
            batch_size: Number of experiences to sample
            
        Returns:
            Tuple of (images, labels) or (None, None) if buffer is empty
        """
        if len(self.images) == 0:
            return None, None
        
        # Sample indices
        sample_size = min(batch_size, len(self.images))
        indices = random.sample(range(len(self.images)), sample_size)
        
        # Gather samples
        sampled_images = [self.images[i] for i in indices]
        sampled_labels = [self.labels[i] for i in indices]
        
        # Stack into tensors and move to device
        images_tensor = torch.stack(sampled_images).to(self.device)
        labels_tensor = torch.tensor(sampled_labels, dtype=torch.long).to(self.device)
        
        return images_tensor, labels_tensor
    
    def __len__(self) -> int:
        """Return current number of experiences in buffer."""
        return len(self.images)
    
    def is_full(self) -> bool:
        """Check if buffer is at capacity."""
        return len(self.images) >= self.capacity
    
    def clear(self) -> None:
        """Clear all experiences from buffer."""
        self.images.clear()
        self.labels.clear()
        logger.info("Replay buffer cleared")
    
    def get_statistics(self) -> dict:
        """Get buffer statistics."""
        if len(self.images) == 0:
            return {
                'size': 0,
                'capacity': self.capacity,
                'utilization': 0.0,
                'unique_labels': 0
            }
        
        # Count unique labels
        unique_labels = len(set(self.labels))
        
        return {
            'size': len(self.images),
            'capacity': self.capacity,
            'utilization': len(self.images) / self.capacity,
            'unique_labels': unique_labels
        }


class BalancedReplayBuffer(ReplayBuffer):
    """
    Balanced replay buffer that maintains equal representation of all classes.
    
    Useful for preventing bias towards frequently seen classes.
    """
    
    def __init__(self, 
                 capacity: int,
                 device: torch.device = torch.device('cpu'),
                 seed: Optional[int] = None):
        super().__init__(capacity, device, seed)
        
        # Store experiences by class
        self.class_buffers = {}
        self.max_per_class = None
    
    def add_batch(self, images: torch.Tensor, labels: torch.Tensor) -> None:
        """Add batch with class balancing."""
        images_cpu = images.detach().cpu()
        labels_cpu = labels.detach().cpu()
        
        for i in range(images_cpu.size(0)):
            self.add_sample(images_cpu[i], labels_cpu[i])
    
    def add_sample(self, image: torch.Tensor, label: torch.Tensor) -> None:
        """Add sample with class balancing."""
        label_val = label.item()
        
        # Initialize class buffer if needed
        if label_val not in self.class_buffers:
            self.class_buffers[label_val] = {
                'images': deque(),
                'labels': deque()
            }
        
        # Add to class-specific buffer
        self.class_buffers[label_val]['images'].append(image.detach().cpu())
        self.class_buffers[label_val]['labels'].append(label.detach().cpu())
        
        # Update capacity per class
        num_classes = len(self.class_buffers)
        self.max_per_class = self.capacity // num_classes if num_classes > 0 else self.capacity
        
        # Trim if necessary
        for class_id, class_buffer in self.class_buffers.items():
            while len(class_buffer['images']) > self.max_per_class:
                class_buffer['images'].popleft()
                class_buffer['labels'].popleft()
    
    def sample(self, batch_size: int) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Sample with equal representation from each class."""
        if not self.class_buffers:
            return None, None
        
        sampled_images = []
        sampled_labels = []
        
        # Calculate samples per class
        num_classes = len(self.class_buffers)
        samples_per_class = batch_size // num_classes
        remaining_samples = batch_size % num_classes
        
        class_ids = list(self.class_buffers.keys())
        
        for i, class_id in enumerate(class_ids):
            class_buffer = self.class_buffers[class_id]
            
            # Number of samples for this class
            n_samples = samples_per_class
            if i < remaining_samples:
                n_samples += 1
            
            # Sample from this class
            available_samples = len(class_buffer['images'])
            if available_samples == 0:
                continue
            
            n_samples = min(n_samples, available_samples)
            indices = random.sample(range(available_samples), n_samples)
            
            for idx in indices:
                sampled_images.append(class_buffer['images'][idx])
                sampled_labels.append(class_buffer['labels'][idx])
        
        if not sampled_images:
            return None, None
        
        # Stack and move to device
        images_tensor = torch.stack(sampled_images).to(self.device)
        labels_tensor = torch.tensor(sampled_labels, dtype=torch.long).to(self.device)
        
        return images_tensor, labels_tensor
    
    def __len__(self) -> int:
        """Return total number of experiences."""
        return sum(len(buffer['images']) for buffer in self.class_buffers.values())
    
    def get_class_distribution(self) -> dict:
        """Get distribution of samples per class."""
        return {
            class_id: len(buffer['images']) 
            for class_id, buffer in self.class_buffers.items()
        }


class PrioritizedReplayBuffer(ReplayBuffer):
    """
    Prioritized replay buffer that samples experiences based on importance.
    
    Uses TD-error or loss magnitude to prioritize more "important" experiences.
    """
    
    def __init__(self, 
                 capacity: int,
                 alpha: float = 0.6,
                 beta: float = 0.4,
                 device: torch.device = torch.device('cpu'),
                 seed: Optional[int] = None):
        """
        Initialize prioritized replay buffer.
        
        Args:
            capacity: Maximum buffer size
            alpha: Prioritization exponent (0 = uniform, 1 = fully prioritized)
            beta: Importance sampling exponent (0 = no correction, 1 = full correction)
            device: Device to store tensors
            seed: Random seed
        """
        super().__init__(capacity, device, seed)
        
        self.alpha = alpha
        self.beta = beta
        
        # Priority storage
        self.priorities = deque(maxlen=capacity)
        self.max_priority = 1.0
    
    def add_batch(self, 
                 images: torch.Tensor, 
                 labels: torch.Tensor,
                 priorities: Optional[torch.Tensor] = None) -> None:
        """Add batch with priorities."""
        images_cpu = images.detach().cpu()
        labels_cpu = labels.detach().cpu()
        
        if priorities is None:
            priorities = torch.ones(images.size(0)) * self.max_priority
        
        for i in range(images_cpu.size(0)):
            self.add_sample(images_cpu[i], labels_cpu[i], priorities[i])
    
    def add_sample(self, 
                  image: torch.Tensor, 
                  label: torch.Tensor,
                  priority: float = None) -> None:
        """Add sample with priority."""
        if priority is None:
            priority = self.max_priority
        
        self.images.append(image.detach().cpu())
        self.labels.append(label.detach().cpu())
        self.priorities.append(priority)
        
        self.max_priority = max(self.max_priority, priority)
    
    def sample(self, batch_size: int) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], 
                                             Optional[torch.Tensor], Optional[List[int]]]:
        """
        Sample batch with prioritized sampling.
        
        Returns:
            Tuple of (images, labels, importance_weights, indices)
        """
        if len(self.images) == 0:
            return None, None, None, None
        
        # Convert priorities to probabilities
        priorities_array = torch.tensor(list(self.priorities))
        probs = priorities_array ** self.alpha
        probs = probs / probs.sum()
        
        # Sample indices based on probabilities
        indices = torch.multinomial(probs, batch_size, replacement=True).tolist()
        
        # Gather samples
        sampled_images = [self.images[i] for i in indices]
        sampled_labels = [self.labels[i] for i in indices]
        
        # Compute importance sampling weights
        weights = (len(self.images) * probs[indices]) ** (-self.beta)
        weights = weights / weights.max()  # Normalize
        
        # Stack tensors
        images_tensor = torch.stack(sampled_images).to(self.device)
        labels_tensor = torch.tensor(sampled_labels, dtype=torch.long).to(self.device)
        weights_tensor = weights.to(self.device)
        
        return images_tensor, labels_tensor, weights_tensor, indices
    
    def update_priorities(self, indices: List[int], priorities: torch.Tensor) -> None:
        """Update priorities for sampled experiences."""
        priorities_cpu = priorities.detach().cpu()
        
        for i, idx in enumerate(indices):
            if idx < len(self.priorities):
                new_priority = priorities_cpu[i].item()
                self.priorities[idx] = new_priority
                self.max_priority = max(self.max_priority, new_priority)


class GenerativeReplayBuffer:
    """
    Generative replay buffer that uses a generative model to create synthetic experiences.
    
    This approach generates pseudo-experiences from previous tasks rather than
    storing actual samples, which can be more memory efficient.
    """
    
    def __init__(self, 
                 generator_model: torch.nn.Module,
                 device: torch.device = torch.device('cpu')):
        """
        Initialize generative replay buffer.
        
        Args:
            generator_model: Generative model (e.g., VAE, GAN) to create synthetic data
            device: Device for computation
        """
        self.generator = generator_model
        self.device = device
        
        # Store task-specific generation parameters
        self.task_params = {}
        
        logger.info("Generative replay buffer initialized")
    
    def add_task(self, task_id: int, task_data: torch.Tensor) -> None:
        """
        Train generator on task data and store parameters.
        
        Args:
            task_id: ID of the task
            task_data: Training data for this task
        """
        # This would typically involve training a generative model
        # For now, we store summary statistics
        self.task_params[task_id] = {
            'mean': task_data.mean(dim=0),
            'std': task_data.std(dim=0),
            'n_samples': task_data.size(0)
        }
        
        logger.info(f"Task {task_id} added to generative replay buffer")
    
    def generate_samples(self, task_id: int, n_samples: int) -> torch.Tensor:
        """
        Generate synthetic samples for a specific task.
        
        Args:
            task_id: ID of the task to generate samples for
            n_samples: Number of samples to generate
            
        Returns:
            Generated samples
        """
        if task_id not in self.task_params:
            raise ValueError(f"Task {task_id} not found in buffer")
        
        params = self.task_params[task_id]
        
        # Simple Gaussian generation (replace with actual generative model)
        samples = torch.randn(n_samples, *params['mean'].shape).to(self.device)
        samples = samples * params['std'] + params['mean']
        
        return samples
