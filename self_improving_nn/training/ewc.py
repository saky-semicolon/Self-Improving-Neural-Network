"""
Elastic Weight Consolidation (EWC) implementation for continual learning.

EWC helps prevent catastrophic forgetting by adding a regularization term
that penalizes changes to important parameters from previous tasks.
"""

from typing import Dict
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ..utils.logging import get_logger

logger = get_logger(__name__)


class EWC:
    """
    Elastic Weight Consolidation for continual learning.
    
    Computes Fisher Information Matrix to identify important parameters
    and adds a regularization term to preserve them during new task learning.
    """
    
    def __init__(self, 
                 model: nn.Module,
                 dataloader: DataLoader,
                 device: torch.device,
                 fisher_samples: int = 200):
        """
        Initialize EWC.
        
        Args:
            model: The model to apply EWC to
            dataloader: DataLoader for computing Fisher Information
            device: Device to run computations on
            fisher_samples: Number of samples to use for Fisher computation
        """
        self.model = model
        self.device = device
        self.fisher_samples = fisher_samples
        
        # Store current parameter values
        self.params = {}
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.params[name] = param.clone().detach()
        
        # Compute Fisher Information Matrix
        self.fisher = self._compute_fisher(dataloader)
        
        logger.info(f"EWC initialized with {len(self.params)} parameters")
    
    def _compute_fisher(self, dataloader: DataLoader) -> Dict[str, torch.Tensor]:
        """
        Compute Fisher Information Matrix.
        
        Args:
            dataloader: DataLoader to sample from
            
        Returns:
            Dictionary mapping parameter names to Fisher diagonal values
        """
        fisher = {}
        
        # Initialize Fisher matrix
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                fisher[name] = torch.zeros_like(param.data).to(self.device)
        
        self.model.eval()
        
        sample_count = 0
        
        for batch_idx, (data, targets) in enumerate(dataloader):
            if sample_count >= self.fisher_samples:
                break
            
            data = data.to(self.device)
            targets = targets.to(self.device)
            
            # Zero gradients
            self.model.zero_grad()
            
            # Forward pass
            outputs = self.model(data)
            
            # Handle different model types
            if hasattr(self.model, 'compute_loss'):
                loss = self.model.compute_loss(outputs, targets)
            else:
                loss = nn.functional.cross_entropy(outputs, targets)
            
            # Backward pass
            loss.backward()
            
            # Accumulate Fisher information (squared gradients)
            for name, param in self.model.named_parameters():
                if param.requires_grad and param.grad is not None:
                    fisher[name] += param.grad.data ** 2
            
            sample_count += data.size(0)
        
        # Normalize by number of samples
        for name in fisher:
            fisher[name] = fisher[name] / float(sample_count)
        
        logger.info(f"Fisher Information computed using {sample_count} samples")
        
        return fisher
    
    def penalty(self, model: nn.Module) -> torch.Tensor:
        """
        Compute EWC penalty term.
        
        Args:
            model: Current model to compute penalty for
            
        Returns:
            EWC penalty term
        """
        loss = torch.tensor(0.0, device=self.device)
        
        for name, param in model.named_parameters():
            if name in self.fisher and param.requires_grad:
                # EWC penalty: F_i * (theta_i - theta*_i)^2
                penalty_term = self.fisher[name] * (param - self.params[name]).pow(2)
                loss += penalty_term.sum()
        
        return loss
    
    def update_fisher(self, dataloader: DataLoader) -> None:
        """
        Update Fisher Information Matrix with new task data.
        
        Args:
            dataloader: DataLoader for the new task
        """
        logger.info("Updating Fisher Information Matrix...")
        
        # Store current parameters
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.params[name] = param.clone().detach()
        
        # Compute new Fisher matrix
        new_fisher = self._compute_fisher(dataloader)
        
        # Merge with existing Fisher (simple addition)
        for name in self.fisher:
            if name in new_fisher:
                self.fisher[name] = (self.fisher[name] + new_fisher[name]) / 2.0
        
        logger.info("Fisher Information Matrix updated")
    
    def get_importance_scores(self) -> Dict[str, torch.Tensor]:
        """
        Get parameter importance scores based on Fisher Information.
        
        Returns:
            Dictionary mapping parameter names to importance scores
        """
        importance = {}
        
        for name, fisher_values in self.fisher.items():
            # Normalize to [0, 1] range
            max_val = fisher_values.max()
            if max_val > 0:
                importance[name] = fisher_values / max_val
            else:
                importance[name] = torch.zeros_like(fisher_values)
        
        return importance
    
    def save_state(self, path: str) -> None:
        """Save EWC state to file."""
        state = {
            'params': self.params,
            'fisher': self.fisher,
            'fisher_samples': self.fisher_samples
        }
        torch.save(state, path)
        logger.info(f"EWC state saved to {path}")
    
    def load_state(self, path: str) -> None:
        """Load EWC state from file."""
        state = torch.load(path, map_location=self.device)
        self.params = state['params']
        self.fisher = state['fisher']
        self.fisher_samples = state.get('fisher_samples', 200)
        logger.info(f"EWC state loaded from {path}")


class OnlineEWC(EWC):
    """
    Online version of EWC that updates Fisher Information incrementally.
    
    This version is more memory efficient and can handle longer sequences of tasks.
    """
    
    def __init__(self, 
                 model: nn.Module,
                 dataloader: DataLoader,
                 device: torch.device,
                 fisher_samples: int = 200,
                 gamma: float = 0.9):
        """
        Initialize Online EWC.
        
        Args:
            model: The model to apply EWC to
            dataloader: DataLoader for computing Fisher Information
            device: Device to run computations on
            fisher_samples: Number of samples to use for Fisher computation
            gamma: Decay factor for Fisher Information updates
        """
        self.gamma = gamma
        super().__init__(model, dataloader, device, fisher_samples)
    
    def update_fisher(self, dataloader: DataLoader) -> None:
        """
        Update Fisher Information Matrix with exponential moving average.
        
        Args:
            dataloader: DataLoader for the new task
        """
        logger.info("Updating Fisher Information Matrix (Online)...")
        
        # Compute new Fisher matrix
        new_fisher = self._compute_fisher(dataloader)
        
        # Exponential moving average update
        for name in self.fisher:
            if name in new_fisher:
                self.fisher[name] = self.gamma * self.fisher[name] + (1 - self.gamma) * new_fisher[name]
        
        # Update stored parameters
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.params[name] = param.clone().detach()
        
        logger.info("Fisher Information Matrix updated (Online)")


class PackNet:
    """
    PackNet implementation for continual learning.
    
    PackNet uses network pruning and growing to allocate different
    network capacity to different tasks.
    """
    
    def __init__(self, 
                 model: nn.Module,
                 device: torch.device,
                 sparsity_ratio: float = 0.5):
        """
        Initialize PackNet.
        
        Args:
            model: The model to apply PackNet to
            device: Device to run computations on
            sparsity_ratio: Ratio of parameters to prune per task
        """
        self.model = model
        self.device = device
        self.sparsity_ratio = sparsity_ratio
        
        # Track masks for each task
        self.task_masks = {}
        self.current_task = 0
        
        # Initialize with no pruning
        self.current_mask = {}
        for name, param in model.named_parameters():
            if param.requires_grad and 'weight' in name:
                self.current_mask[name] = torch.ones_like(param.data)
    
    def prune_for_task(self, task_id: int) -> None:
        """
        Prune network for a specific task.
        
        Args:
            task_id: ID of the task to prune for
        """
        self.current_task = task_id
        
        # Calculate importance scores (magnitude-based)
        importance_scores = {}
        
        for name, param in self.model.named_parameters():
            if name in self.current_mask:
                # Use magnitude as importance
                importance_scores[name] = param.data.abs() * self.current_mask[name]
        
        # Determine pruning thresholds
        all_scores = []
        for scores in importance_scores.values():
            all_scores.extend(scores.flatten().tolist())
        
        # Sort and find threshold for sparsity ratio
        all_scores.sort()
        threshold_idx = int(len(all_scores) * self.sparsity_ratio)
        threshold = all_scores[threshold_idx] if threshold_idx < len(all_scores) else 0
        
        # Create new mask
        new_mask = {}
        for name, scores in importance_scores.items():
            new_mask[name] = (scores >= threshold).float()
        
        # Store mask for this task
        self.task_masks[task_id] = new_mask
        self.current_mask = new_mask
        
        # Apply mask to model
        self._apply_mask()
        
        logger.info(f"Network pruned for task {task_id} with threshold {threshold:.6f}")
    
    def _apply_mask(self) -> None:
        """Apply current mask to model parameters."""
        for name, param in self.model.named_parameters():
            if name in self.current_mask:
                param.data *= self.current_mask[name]
    
    def switch_to_task(self, task_id: int) -> None:
        """Switch to using mask for a specific task."""
        if task_id in self.task_masks:
            self.current_mask = self.task_masks[task_id]
            self.current_task = task_id
            self._apply_mask()
            logger.info(f"Switched to task {task_id} mask")
        else:
            logger.warning(f"No mask found for task {task_id}")
    
    def get_capacity_usage(self) -> Dict[str, float]:
        """Get current network capacity usage."""
        usage = {}
        
        for name, mask in self.current_mask.items():
            total_params = mask.numel()
            used_params = mask.sum().item()
            usage[name] = used_params / total_params if total_params > 0 else 0.0
        
        return usage
