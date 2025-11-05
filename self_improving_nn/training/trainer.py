"""
Meta-learning trainer for Prototypical Networks.

This module provides trainers for few-shot learning using episodic training,
where each episode consists of a support set and query set sampled from
different classes.
"""

from typing import Dict, List, Optional, Tuple, Any
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from ..core.base import BaseTrainer
from ..models.prototypical import PrototypicalNetwork
from ..datasets.few_shot import FewShotDataset
from ..utils.config import MetaLearningConfig
from ..utils.logging import get_logger

logger = get_logger(__name__)


class MetaLearningTrainer(BaseTrainer):
    """
    Trainer for meta-learning with Prototypical Networks.
    
    Supports episodic training where each training step consists of sampling
    an N-way, K-shot episode and training the model on it.
    """
    
    def __init__(self, 
                 model: PrototypicalNetwork,
                 config: MetaLearningConfig,
                 train_dataset: FewShotDataset,
                 val_dataset: Optional[FewShotDataset] = None,
                 optimizer: Optional[optim.Optimizer] = None,
                 scheduler: Optional[optim.lr_scheduler._LRScheduler] = None):
        
        # Create dummy loaders for base class compatibility
        dummy_loader = DataLoader([], batch_size=1)
        super().__init__(model, config, dummy_loader, dummy_loader)
        
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        
        # Setup optimizer
        if optimizer is None:
            self.optimizer = optim.Adam(
                model.parameters(),
                lr=config.learning_rate,
                weight_decay=config.weight_decay
            )
        else:
            self.optimizer = optimizer
        
        # Setup scheduler
        if scheduler is None and hasattr(config, 'scheduler'):
            if config.scheduler == 'step':
                self.scheduler = optim.lr_scheduler.StepLR(
                    self.optimizer, 
                    step_size=getattr(config, 'step_size', 10),
                    gamma=getattr(config, 'gamma', 0.5)
                )
            elif config.scheduler == 'cosine':
                self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
                    self.optimizer,
                    T_max=config.epochs
                )
            else:
                self.scheduler = None
        else:
            self.scheduler = scheduler
        
        # Episode configuration
        self.n_way = config.n_way
        self.k_shot = config.k_shot
        self.q_query = config.q_query
        self.episodes_per_epoch = config.episodes_per_epoch
        self.val_episodes = config.val_episodes
        
        # Metrics tracking
        self.history: Dict[str, List[float]] = {
            'train_loss': [],
            'train_accuracy': [],
            'val_loss': [],
            'val_accuracy': [],
            'learning_rate': []
        }
    
    def run_episode(self, dataset: FewShotDataset, is_training: bool = True) -> Tuple[float, float]:
        """
        Run a single few-shot episode.
        
        Args:
            dataset: Dataset to sample episode from
            is_training: Whether this is a training episode
            
        Returns:
            Tuple of (loss, accuracy)
        """
        # Sample episode
        support_images, support_labels, query_images, query_labels = dataset.sample_episode(
            self.n_way, self.k_shot, self.q_query
        )
        
        # Move to device
        support_images = support_images.to(self.device)
        support_labels = support_labels.to(self.device)
        query_images = query_images.to(self.device)
        query_labels = query_labels.to(self.device)
        
        # Forward pass
        logits = self.model.forward_episode(
            support_images, support_labels, query_images, 
            self.n_way, self.k_shot
        )
        
        # Compute loss and accuracy
        loss = self.model.compute_loss(logits, query_labels)
        
        # Compute accuracy
        predictions = logits.argmax(dim=1)
        accuracy = (predictions == query_labels).float().mean().item()
        
        # Backward pass if training
        if is_training:
            self.optimizer.zero_grad()
            loss.backward()
            
            # Gradient clipping if configured
            if hasattr(self.config, 'grad_clip') and self.config.grad_clip > 0:
                nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip)
            
            self.optimizer.step()
            
            self.global_step += 1
        
        return loss.item(), accuracy
    
    def train_epoch(self) -> Dict[str, float]:
        """Train for one epoch with episodic sampling."""
        self.model.train()
        
        epoch_loss = 0.0
        epoch_accuracy = 0.0
        
        start_time = time.time()
        
        for episode in range(self.episodes_per_epoch):
            loss, accuracy = self.run_episode(self.train_dataset, is_training=True)
            
            epoch_loss += loss
            epoch_accuracy += accuracy
            
            # Log progress
            if hasattr(self.config, 'log_interval') and (episode + 1) % self.config.log_interval == 0:
                avg_loss = epoch_loss / (episode + 1)
                avg_acc = epoch_accuracy / (episode + 1)
                logger.info(
                    f"Epoch {self.current_epoch + 1}, Episode {episode + 1}/{self.episodes_per_epoch}: "
                    f"Loss = {avg_loss:.4f}, Accuracy = {avg_acc * 100:.2f}%"
                )
        
        # Compute averages
        avg_loss = epoch_loss / self.episodes_per_epoch
        avg_accuracy = epoch_accuracy / self.episodes_per_epoch
        
        # Step scheduler if present
        if self.scheduler is not None:
            self.scheduler.step()
        
        epoch_time = time.time() - start_time
        
        logger.info(
            f"Epoch {self.current_epoch + 1} completed in {epoch_time:.2f}s: "
            f"Train Loss = {avg_loss:.4f}, Train Accuracy = {avg_accuracy * 100:.2f}%"
        )
        
        return {
            'loss': avg_loss,
            'accuracy': avg_accuracy,
            'time': epoch_time
        }
    
    def validate(self) -> Dict[str, float]:
        """Validate the model on validation episodes."""
        if self.val_dataset is None:
            return {'loss': 0.0, 'accuracy': 0.0}
        
        self.model.eval()
        
        val_loss = 0.0
        val_accuracy = 0.0
        
        start_time = time.time()
        
        with torch.no_grad():
            for episode in range(self.val_episodes):
                loss, accuracy = self.run_episode(self.val_dataset, is_training=False)
                
                val_loss += loss
                val_accuracy += accuracy
        
        # Compute averages
        avg_loss = val_loss / self.val_episodes
        avg_accuracy = val_accuracy / self.val_episodes
        
        val_time = time.time() - start_time
        
        logger.info(
            f"Validation completed in {val_time:.2f}s: "
            f"Val Loss = {avg_loss:.4f}, Val Accuracy = {avg_accuracy * 100:.2f}%"
        )
        
        return {
            'loss': avg_loss,
            'accuracy': avg_accuracy,
            'time': val_time
        }
    
    def _save_best_model(self) -> None:
        """Save the current model as the best model."""
        if hasattr(self.config, 'checkpoint_dir'):
            import os
            from pathlib import Path
            
            checkpoint_dir = Path(self.config.checkpoint_dir)
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            
            best_model_path = checkpoint_dir / "best_model.pth"
            
            self.model.save_checkpoint(
                best_model_path,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                epoch=self.current_epoch,
                best_val_accuracy=self.best_metric,
                config=self.config.to_dict() if hasattr(self.config, 'to_dict') else dict(self.config)
            )
            
            logger.info(f"Best model saved to {best_model_path}")
    
    def _log_metrics(self, 
                    train_metrics: Dict[str, float], 
                    val_metrics: Optional[Dict[str, float]]) -> None:
        """Log training and validation metrics."""
        # Update history
        self.history['train_loss'].append(train_metrics['loss'])
        self.history['train_accuracy'].append(train_metrics['accuracy'])
        
        if val_metrics is not None:
            self.history['val_loss'].append(val_metrics['loss'])
            self.history['val_accuracy'].append(val_metrics['accuracy'])
        
        # Log learning rate
        current_lr = self.optimizer.param_groups[0]['lr']
        self.history['learning_rate'].append(current_lr)
        
        # Log to external loggers if available
        if hasattr(self, 'logger') and self.logger is not None:
            log_dict = {
                'train/loss': train_metrics['loss'],
                'train/accuracy': train_metrics['accuracy'],
                'learning_rate': current_lr
            }
            
            if val_metrics is not None:
                log_dict.update({
                    'val/loss': val_metrics['loss'],
                    'val/accuracy': val_metrics['accuracy']
                })
            
            self.logger.log_dict(log_dict, step=self.current_epoch)
    
    def evaluate_few_shot(self, 
                         dataset: FewShotDataset,
                         n_episodes: int = 100,
                         n_way: Optional[int] = None,
                         k_shot: Optional[int] = None) -> Dict[str, float]:
        """
        Evaluate the model on few-shot episodes with potentially different settings.
        
        Args:
            dataset: Dataset to evaluate on
            n_episodes: Number of episodes to evaluate
            n_way: Number of classes (default: use config value)
            k_shot: Number of support examples per class (default: use config value)
            
        Returns:
            Dictionary with evaluation metrics
        """
        self.model.eval()
        
        # Use provided values or fall back to config
        eval_n_way = n_way or self.n_way
        eval_k_shot = k_shot or self.k_shot
        
        total_loss = 0.0
        total_accuracy = 0.0
        accuracies = []
        
        with torch.no_grad():
            for episode in range(n_episodes):
                # Sample episode with specified parameters
                support_images, support_labels, query_images, query_labels = dataset.sample_episode(
                    eval_n_way, eval_k_shot, self.q_query
                )
                
                # Move to device
                support_images = support_images.to(self.device)
                support_labels = support_labels.to(self.device)
                query_images = query_images.to(self.device)
                query_labels = query_labels.to(self.device)
                
                # Forward pass
                logits = self.model.forward_episode(
                    support_images, support_labels, query_images,
                    eval_n_way, eval_k_shot
                )
                
                # Compute metrics
                loss = self.model.compute_loss(logits, query_labels)
                predictions = logits.argmax(dim=1)
                accuracy = (predictions == query_labels).float().mean().item()
                
                total_loss += loss.item()
                total_accuracy += accuracy
                accuracies.append(accuracy)
        
        # Compute statistics
        avg_loss = total_loss / n_episodes
        avg_accuracy = total_accuracy / n_episodes
        
        # Compute confidence interval (95%)
        import numpy as np
        accuracies = np.array(accuracies)
        std_accuracy = np.std(accuracies)
        confidence_interval = 1.96 * std_accuracy / np.sqrt(n_episodes)
        
        return {
            'loss': avg_loss,
            'accuracy': avg_accuracy,
            'accuracy_std': std_accuracy,
            'confidence_interval': confidence_interval,
            'n_episodes': n_episodes,
            'n_way': eval_n_way,
            'k_shot': eval_k_shot
        }
    
    def save_training_history(self, path: str) -> None:
        """Save training history to file."""
        import json
        from pathlib import Path
        
        history_path = Path(path)
        history_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(history_path, 'w') as f:
            json.dump(self.history, f, indent=2)
        
        logger.info(f"Training history saved to {history_path}")


class ContinualLearningTrainer(BaseTrainer):
    """
    Trainer for continual learning scenarios with catastrophic forgetting mitigation.
    
    Supports Elastic Weight Consolidation (EWC) and experience replay.
    """
    
    def __init__(self, 
                 model: PrototypicalNetwork,
                 config,
                 train_loader: DataLoader,
                 val_loader: Optional[DataLoader] = None,
                 optimizer: Optional[optim.Optimizer] = None):
        
        super().__init__(model, config, train_loader, val_loader)
        
        if optimizer is None:
            self.optimizer = optim.Adam(
                model.parameters(),
                lr=config.learning_rate,
                weight_decay=config.weight_decay
            )
        else:
            self.optimizer = optimizer
        
        # Continual learning components
        self.ewc = None
        self.replay_buffer = None
        self.task_id = 0
        
        # EWC settings
        self.ewc_lambda = getattr(config, 'ewc_lambda', 1000.0)
        
        # Replay settings
        if hasattr(config, 'replay_capacity') and config.replay_capacity > 0:
            from ..training.replay import ReplayBuffer
            self.replay_buffer = ReplayBuffer(
                capacity=config.replay_capacity,
                device=self.device
            )
            self.replay_batch_size = getattr(config, 'replay_batch', 64)
            self.replay_ratio = getattr(config, 'replay_ratio', 0.25)
    
    def train_epoch(self) -> Dict[str, float]:
        """Train for one epoch with continual learning regularization."""
        self.model.train()
        
        total_loss = 0.0
        total_accuracy = 0.0
        total_samples = 0
        
        for batch_idx, (data, targets) in enumerate(self.train_loader):
            data, targets = data.to(self.device), targets.to(self.device)
            
            # Add replay data if available
            if self.replay_buffer is not None and len(self.replay_buffer) > 0:
                if torch.rand(1).item() < self.replay_ratio:
                    replay_data, replay_targets = self.replay_buffer.sample(self.replay_batch_size)
                    if replay_data is not None:
                        data = torch.cat([data, replay_data], dim=0)
                        targets = torch.cat([targets, replay_targets], dim=0)
            
            self.optimizer.zero_grad()
            
            # Forward pass
            outputs = self.model(data)
            loss = self.model.compute_loss(outputs, targets)
            
            # Add EWC regularization if available
            if self.ewc is not None:
                ewc_loss = self.ewc.penalty(self.model)
                loss = loss + self.ewc_lambda * ewc_loss
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping if configured
            if hasattr(self.config, 'grad_clip') and self.config.grad_clip > 0:
                nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip)
            
            self.optimizer.step()
            
            # Update replay buffer with current batch
            if self.replay_buffer is not None:
                original_batch_size = data.size(0) - (self.replay_batch_size if torch.rand(1).item() < self.replay_ratio else 0)
                self.replay_buffer.add_batch(data[:original_batch_size], targets[:original_batch_size])
            
            # Compute accuracy
            predictions = outputs.argmax(dim=1)
            accuracy = (predictions == targets).float().mean().item()
            
            total_loss += loss.item() * data.size(0)
            total_accuracy += accuracy * data.size(0)
            total_samples += data.size(0)
            
            self.global_step += 1
        
        avg_loss = total_loss / total_samples
        avg_accuracy = total_accuracy / total_samples
        
        return {'loss': avg_loss, 'accuracy': avg_accuracy}
    
    def validate(self) -> Dict[str, float]:
        """Validate the model."""
        if self.val_loader is None:
            return {'loss': 0.0, 'accuracy': 0.0}
        
        self.model.eval()
        total_loss = 0.0
        total_accuracy = 0.0
        total_samples = 0
        
        with torch.no_grad():
            for data, targets in self.val_loader:
                data, targets = data.to(self.device), targets.to(self.device)
                
                outputs = self.model(data)
                loss = self.model.compute_loss(outputs, targets)
                
                predictions = outputs.argmax(dim=1)
                accuracy = (predictions == targets).float().mean().item()
                
                total_loss += loss.item() * data.size(0)
                total_accuracy += accuracy * data.size(0)
                total_samples += data.size(0)
        
        avg_loss = total_loss / total_samples
        avg_accuracy = total_accuracy / total_samples
        
        return {'loss': avg_loss, 'accuracy': avg_accuracy}
    
    def finish_task(self) -> None:
        """Complete the current task and prepare for the next one."""
        # Compute EWC Fisher information matrix
        if hasattr(self.config, 'use_ewc') and self.config.use_ewc:
            from ..training.ewc import EWC
            
            logger.info("Computing Fisher information matrix for EWC...")
            self.ewc = EWC(self.model, self.train_loader, self.device)
            logger.info("EWC setup completed")
        
        self.task_id += 1
        logger.info(f"Task {self.task_id} completed")
    
    def _save_best_model(self) -> None:
        """Save the current model as the best model."""
        if hasattr(self.config, 'checkpoint_dir'):
            import os
            from pathlib import Path
            
            checkpoint_dir = Path(self.config.checkpoint_dir)
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            
            best_model_path = checkpoint_dir / f"best_model_task_{self.task_id}.pth"
            
            self.model.save_checkpoint(
                best_model_path,
                optimizer=self.optimizer,
                epoch=self.current_epoch,
                task_id=self.task_id,
                best_val_accuracy=self.best_metric
            )
    
    def _log_metrics(self, 
                    train_metrics: Dict[str, float], 
                    val_metrics: Optional[Dict[str, float]]) -> None:
        """Log training and validation metrics."""
        log_dict = {
            f'task_{self.task_id}/train_loss': train_metrics['loss'],
            f'task_{self.task_id}/train_accuracy': train_metrics['accuracy'],
        }
        
        if val_metrics is not None:
            log_dict.update({
                f'task_{self.task_id}/val_loss': val_metrics['loss'],
                f'task_{self.task_id}/val_accuracy': val_metrics['accuracy']
            })
        
        # Log to external loggers if available
        if hasattr(self, 'logger') and self.logger is not None:
            self.logger.log_dict(log_dict, step=self.current_epoch)
