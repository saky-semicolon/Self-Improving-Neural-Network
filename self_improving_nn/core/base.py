"""
Core base classes and interfaces for the Self-Improving Neural Network framework.

This module provides the foundational abstract base classes that define the common
interface for all models, trainers, and components in the framework.
"""

import abc
from typing import Any, Dict, List, Optional, Tuple, Union
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ..utils.logging import get_logger
from ..utils.config import Config

logger = get_logger(__name__)


class BaseModel(nn.Module, abc.ABC):
    """
    Abstract base class for all models in the framework.
    
    Provides common functionality for model saving/loading, device management,
    and standardized interfaces for training and evaluation.
    """
    
    def __init__(self, config: Config):
        super().__init__()
        self.config = config
        self.device = torch.device(config.device if hasattr(config, 'device') else 'cpu')
        self._training_step = 0
        self._validation_step = 0
    
    @abc.abstractmethod
    def forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        """Forward pass through the model."""
        pass
    
    @abc.abstractmethod
    def compute_loss(self, 
                    inputs: torch.Tensor, 
                    targets: torch.Tensor, 
                    **kwargs) -> torch.Tensor:
        """Compute the loss for given inputs and targets."""
        pass
    
    def save_checkpoint(self, 
                       path: Union[str, Path], 
                       optimizer: Optional[torch.optim.Optimizer] = None,
                       scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
                       **metadata) -> None:
        """Save model checkpoint with optional optimizer state and metadata."""
        checkpoint = {
            'model_state_dict': self.state_dict(),
            'config': self.config.to_dict() if hasattr(self.config, 'to_dict') else dict(self.config),
            'training_step': self._training_step,
            'validation_step': self._validation_step,
            **metadata
        }
        
        if optimizer is not None:
            checkpoint['optimizer_state_dict'] = optimizer.state_dict()
        
        if scheduler is not None:
            checkpoint['scheduler_state_dict'] = scheduler.state_dict()
        
        torch.save(checkpoint, path)
        logger.info(f"Checkpoint saved to {path}")
    
    def load_checkpoint(self, 
                       path: Union[str, Path],
                       optimizer: Optional[torch.optim.Optimizer] = None,
                       scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
                       strict: bool = True) -> Dict[str, Any]:
        """Load model checkpoint and optionally restore optimizer/scheduler state."""
        checkpoint = torch.load(path, map_location=self.device)
        
        self.load_state_dict(checkpoint['model_state_dict'], strict=strict)
        
        if optimizer is not None and 'optimizer_state_dict' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        if scheduler is not None and 'scheduler_state_dict' in checkpoint:
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        self._training_step = checkpoint.get('training_step', 0)
        self._validation_step = checkpoint.get('validation_step', 0)
        
        logger.info(f"Checkpoint loaded from {path}")
        return checkpoint
    
    def to_device(self, device: Optional[torch.device] = None) -> 'BaseModel':
        """Move model to specified device."""
        device = device or self.device
        self.device = device
        return self.to(device)
    
    def freeze_parameters(self, modules: Optional[List[str]] = None) -> None:
        """Freeze parameters of specified modules or entire model."""
        if modules is None:
            for param in self.parameters():
                param.requires_grad = False
        else:
            for module_name in modules:
                module = getattr(self, module_name, None)
                if module is not None:
                    for param in module.parameters():
                        param.requires_grad = False
                else:
                    logger.warning(f"Module {module_name} not found in model")
    
    def unfreeze_parameters(self, modules: Optional[List[str]] = None) -> None:
        """Unfreeze parameters of specified modules or entire model."""
        if modules is None:
            for param in self.parameters():
                param.requires_grad = True
        else:
            for module_name in modules:
                module = getattr(self, module_name, None)
                if module is not None:
                    for param in module.parameters():
                        param.requires_grad = True
                else:
                    logger.warning(f"Module {module_name} not found in model")
    
    def get_model_size(self) -> Tuple[int, int]:
        """Get total and trainable parameter counts."""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total_params, trainable_params
    
    def print_model_info(self) -> None:
        """Print comprehensive model information."""
        total_params, trainable_params = self.get_model_size()
        logger.info(f"Model: {self.__class__.__name__}")
        logger.info(f"Total parameters: {total_params:,}")
        logger.info(f"Trainable parameters: {trainable_params:,}")
        logger.info(f"Device: {self.device}")


class BaseTrainer(abc.ABC):
    """
    Abstract base class for all trainers in the framework.
    
    Provides standardized training loops, validation, and logging interfaces.
    """
    
    def __init__(self, 
                 model: BaseModel,
                 config: Config,
                 train_loader: DataLoader,
                 val_loader: Optional[DataLoader] = None):
        self.model = model
        self.config = config
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = model.device
        
        # Training state
        self.current_epoch = 0
        self.global_step = 0
        self.best_metric = None
        self.history = {
            'train_loss': [],
            'train_accuracy': [],
            'val_loss': [],
            'val_accuracy': []
        }
    
    @abc.abstractmethod
    def train_epoch(self) -> Dict[str, float]:
        """Train for one epoch and return metrics."""
        pass
    
    @abc.abstractmethod
    def validate(self) -> Dict[str, float]:
        """Validate model and return metrics."""
        pass
    
    def fit(self, epochs: int) -> Dict[str, List[float]]:
        """Main training loop."""
        logger.info(f"Starting training for {epochs} epochs")
        
        for epoch in range(epochs):
            self.current_epoch = epoch
            
            # Train
            train_metrics = self.train_epoch()
            self.history['train_loss'].append(train_metrics.get('loss', 0.0))
            self.history['train_accuracy'].append(train_metrics.get('accuracy', 0.0))
            
            # Validate
            if self.val_loader is not None:
                val_metrics = self.validate()
                self.history['val_loss'].append(val_metrics.get('loss', 0.0))
                self.history['val_accuracy'].append(val_metrics.get('accuracy', 0.0))
                
                # Check for best model
                current_metric = val_metrics.get('accuracy', 0.0)
                if self.best_metric is None or current_metric > self.best_metric:
                    self.best_metric = current_metric
                    self._save_best_model()
            
            self._log_metrics(train_metrics, val_metrics if self.val_loader else None)
        
        logger.info("Training completed")
        return self.history
    
    @abc.abstractmethod
    def _save_best_model(self) -> None:
        """Save the current model as the best model."""
        pass
    
    @abc.abstractmethod
    def _log_metrics(self, 
                    train_metrics: Dict[str, float], 
                    val_metrics: Optional[Dict[str, float]]) -> None:
        """Log training and validation metrics."""
        pass


class BaseDataset(abc.ABC):
    """
    Abstract base class for all datasets in the framework.
    
    Provides standardized interface for dataset loading and preprocessing.
    """
    
    def __init__(self, config: Config):
        self.config = config
    
    @abc.abstractmethod
    def prepare_data(self) -> None:
        """Download or prepare the dataset."""
        pass
    
    @abc.abstractmethod
    def setup(self) -> None:
        """Set up train/val/test splits and transforms."""
        pass
    
    @abc.abstractmethod
    def get_train_loader(self) -> DataLoader:
        """Get training data loader."""
        pass
    
    @abc.abstractmethod
    def get_val_loader(self) -> DataLoader:
        """Get validation data loader."""
        pass
    
    @abc.abstractmethod
    def get_test_loader(self) -> DataLoader:
        """Get test data loader."""
        pass
